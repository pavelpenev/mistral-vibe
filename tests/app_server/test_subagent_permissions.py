"""A declared subagent's calls pass its profile's rules and its session's."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
import tomllib
from typing import Any, Literal

import pytest
import tomli_w

from tests.conftest import build_test_vibe_config
from tests.stubs.fake_config_orchestrator import FakeConfigOrchestrator
from vibe.core.config import VibeConfigSchema
from vibe.core.config.default_orchestrator import build_default_orchestrator
from vibe.core.config.harness_files import HarnessFilesManager
from vibe.core.tools.manager import ToolManager
from vibe.core.tools.permissions import PermissionStore
from vibe.permissions import RequiredPermission

pytest.importorskip("mistralai_vibe_local_harness.vibe")

from mistralai_vibe_local_harness.session_protocol import JsonObject
from mistralai_vibe_local_harness.vibe._permissions import PermissionOutcome
from vibe.app_server._subagent_permissions import (
    SubagentPermissions,
    narrower,
    within_ceiling,
)
from vibe.app_server._unified_permissions import (
    PermissionConfig,
    UnifiedPermissionResolver,
)


def _permissions(
    tmp_path: Path, **tools: dict[str, Any]
) -> tuple[SubagentPermissions, UnifiedPermissionResolver]:
    """The session's resolver and the subagent half, as the session context builds them."""
    orchestrator = FakeConfigOrchestrator(build_test_vibe_config(tools=tools))
    store = PermissionStore()

    def tools_for(config: Callable[[], VibeConfigSchema]) -> ToolManager:
        return ToolManager(
            config,
            defer_mcp=True,
            cwd=tmp_path,
            harness_files=HarnessFilesManager().for_session(tmp_path),
            permission_getter=store.get_tool_permission,
        )

    session = UnifiedPermissionResolver(
        tools_for(lambda: orchestrator.config), store, orchestrator
    )
    return SubagentPermissions(session, orchestrator, tools_for), session


type Decision = Literal["allow", "ask", "deny"]


def _profile(**tools: dict[str, Any]) -> Mapping[str, Any]:
    return {"tools": tools}


def _scope(pattern: str) -> dict[str, Any]:
    return {"scope": "command_pattern", "invocation_pattern": pattern}


@pytest.mark.parametrize(
    ("session", "profile", "expected"),
    [
        ("allow", "allow", "allow"),
        ("allow", "ask", "ask"),
        ("ask", "allow", "ask"),
        ("allow", "deny", "deny"),
        ("deny", "allow", "deny"),
        ("ask", "deny", "deny"),
    ],
)
def test_the_stricter_answer_wins(
    session: Decision, profile: Decision, expected: Decision
) -> None:
    outcome = narrower(
        PermissionOutcome(decision=session), PermissionOutcome(decision=profile)
    )

    assert outcome.decision == expected


def test_a_refusal_keeps_the_reason_of_the_side_that_refused() -> None:
    outcome = narrower(
        PermissionOutcome(decision="allow"),
        PermissionOutcome(decision="deny", reason="matches the profile's denylist"),
    )

    assert outcome.reason == "matches the profile's denylist"


def test_two_prompts_ask_for_both_scopes_once() -> None:
    outcome = narrower(
        PermissionOutcome(
            decision="ask", required_permissions=(_scope("npm test"), _scope("ls"))
        ),
        PermissionOutcome(
            decision="ask", required_permissions=(_scope("ls"), _scope("rm x"))
        ),
    )

    assert outcome.required_permissions == (
        _scope("npm test"),
        _scope("ls"),
        _scope("rm x"),
    )


def test_a_prompt_for_the_whole_tool_covers_a_scoped_one() -> None:
    outcome = narrower(
        PermissionOutcome(decision="ask", required_permissions=(_scope("ls"),)),
        PermissionOutcome(decision="ask"),
    )

    assert outcome.required_permissions == ()


@pytest.mark.asyncio
async def test_a_profile_denylist_refuses_a_read_the_session_allows(
    tmp_path: Path,
) -> None:
    """*Prepare*: A session that reads anything, and a profile that also reads
    anything but denies one directory.
    *Do*: Resolve a read inside that directory and one outside it.
    *Assert*: The first is refused and the second runs.
    """
    # Prepare
    permissions, _ = _permissions(tmp_path, read_file={"permission": "always"})
    resolve = permissions.resolver_for(
        _profile(
            read_file={"permission": "always", "denylist": [f"{tmp_path}/secret/*"]}
        )
    )

    # Do
    secret = await resolve(
        "file_system.read_file", {"path": str(tmp_path / "secret" / "token.txt")}
    )
    notes = await resolve("file_system.read_file", {"path": str(tmp_path / "notes")})

    # Assert
    assert secret.decision == "deny"
    assert notes.decision == "allow"


@pytest.mark.asyncio
async def test_a_profile_ask_prompts_for_a_tool_the_session_runs_unattended(
    tmp_path: Path,
) -> None:
    """*Prepare*: A session that writes files unattended, and a profile that asks.
    *Do*: Resolve a write.
    *Assert*: It asks, so the profile's ``ask`` holds against the session's grant.
    """
    # Prepare
    permissions, _ = _permissions(tmp_path, write_file={"permission": "always"})
    resolve = permissions.resolver_for(_profile(write_file={"permission": "ask"}))

    # Do
    outcome = await resolve(
        "file_system.write_file", {"path": str(tmp_path / "a.txt"), "content": "x"}
    )

    # Assert
    assert outcome.decision == "ask"


@pytest.mark.asyncio
async def test_a_profile_allowlist_runs_its_commands_and_asks_for_the_rest(
    tmp_path: Path,
) -> None:
    """*Prepare*: A session that runs any command, and a profile that asks for
    commands except an allowlisted one.
    *Do*: Resolve the allowlisted command and another one.
    *Assert*: The first runs and the second asks.
    """
    # Prepare
    permissions, _ = _permissions(tmp_path, bash={"permission": "always"})
    resolve = permissions.resolver_for(
        _profile(bash={"permission": "ask", "allowlist": ["npm test"]})
    )

    # Do
    allowlisted = await resolve("file_system.bash", {"command": "npm test"})
    other = await resolve("file_system.bash", {"command": "make deploy"})

    # Assert
    assert allowlisted.decision == "allow"
    assert other.decision == "ask"


@pytest.mark.asyncio
async def test_a_profile_cannot_run_a_command_the_session_asks_for(
    tmp_path: Path,
) -> None:
    """*Prepare*: A session that asks for a command, and a profile that allowlists it.
    *Do*: Resolve that command.
    *Assert*: It still asks. A profile narrows the session; it never grants past
    it, whoever wrote it.
    """
    # Prepare
    permissions, _ = _permissions(tmp_path)
    resolve = permissions.resolver_for(
        _profile(bash={"permission": "always", "allowlist": ["make deploy"]})
    )

    # Do
    outcome = await resolve("file_system.bash", {"command": "make deploy"})

    # Assert
    assert outcome.decision == "ask"


@pytest.mark.asyncio
async def test_a_grant_given_to_the_session_answers_the_subagent_too(
    tmp_path: Path,
) -> None:
    """*Prepare*: A subagent prompt for a command both sides ask about.
    *Do*: Grant it for the session through the session's resolver, as an approval
    does, and resolve it again.
    *Assert*: It runs: the subagent shares the session's memory of approvals.
    """
    # Prepare
    permissions, session = _permissions(tmp_path)
    resolve = permissions.resolver_for(_profile(bash={"permission": "ask"}))
    asked = await resolve("file_system.bash", {"command": "make deploy"})
    assert asked.decision == "ask"

    # Do
    await session.grant(
        "file_system.bash",
        tuple(
            RequiredPermission.model_validate(rp, by_alias=True, by_name=False)
            for rp in asked.required_permissions
        ),
        permanent=False,
    )
    again = await resolve("file_system.bash", {"command": "make deploy"})

    # Assert
    assert again.decision == "allow"


@pytest.mark.asyncio
async def test_a_reloaded_allowlist_reaches_a_subagent_that_already_made_a_call(
    tmp_path: Path, config_dir: Path
) -> None:
    """*Prepare*: A session that asks for commands, and a subagent whose profile
    leaves the command rules to the session and has already asked once.
    *Do*: Allowlist the command in the user config and reload it, as ``/reload``
    does, then resolve the same command again.
    *Assert*: The subagent's next call follows the reloaded allowlist.
    """
    # Prepare
    config_file = config_dir / "config.toml"
    config = tomllib.loads(config_file.read_text(encoding="utf-8"))
    config["tools"] = {"bash": {"permission": "ask"}}
    config_file.write_text(tomli_w.dumps(config), encoding="utf-8")
    orchestrator = await build_default_orchestrator()
    store = PermissionStore()

    def tools_for(config: Callable[[], VibeConfigSchema]) -> ToolManager:
        return ToolManager(
            config,
            defer_mcp=True,
            cwd=tmp_path,
            harness_files=HarnessFilesManager().for_session(tmp_path),
            permission_getter=store.get_tool_permission,
        )

    session = UnifiedPermissionResolver(
        tools_for(lambda: orchestrator.config), store, orchestrator
    )
    resolve = SubagentPermissions(session, orchestrator, tools_for).resolver_for(
        _profile(bash={"denylist": ["rm -rf /"]})
    )
    before = await resolve("file_system.bash", {"command": "curl example.com"})
    assert before.decision == "ask"

    # Do
    config["tools"] = {"bash": {"permission": "ask", "allowlist": ["curl"]}}
    config_file.write_text(tomli_w.dumps(config), encoding="utf-8")
    await orchestrator.reload()
    after = await resolve("file_system.bash", {"command": "curl example.com"})

    # Assert
    assert after.decision == "allow"


@pytest.mark.asyncio
async def test_an_always_rule_written_to_the_config_file_reaches_a_subagent_at_once(
    tmp_path: Path, config_dir: Path
) -> None:
    """*Prepare*: A session that asks for commands, wired to read the config
    files at each call, and a subagent whose profile leaves the command rules
    to the session and has already asked once.
    *Do*: Add the command to the user config's ``allowlist_extra``, as another
    session, Settings or a hand edit does, with no reload; then remove it.
    *Assert*: The subagent's next call is allowed, then asks again.
    """
    # Prepare
    config_file = config_dir / "config.toml"
    config = tomllib.loads(config_file.read_text(encoding="utf-8"))

    def write_bash(settings: dict[str, Any]) -> None:
        config["tools"] = {"bash": {"permission": "ask", **settings}}
        config_file.write_text(tomli_w.dumps(config), encoding="utf-8")

    write_bash({})
    orchestrator = await build_default_orchestrator()
    store = PermissionStore()

    def tools_for(config: Callable[[], VibeConfigSchema]) -> ToolManager:
        return ToolManager(
            config,
            defer_mcp=True,
            cwd=tmp_path,
            harness_files=HarnessFilesManager().for_session(tmp_path),
            permission_getter=store.get_tool_permission,
        )

    live = PermissionConfig(orchestrator)
    session = UnifiedPermissionResolver(
        tools_for(lambda: live.config), store, orchestrator, permission_config=live
    )
    resolve = SubagentPermissions(session, orchestrator, tools_for).resolver_for(
        _profile(bash={"denylist": ["rm -rf /"]})
    )
    npm_test: JsonObject = {"command": "npm test"}
    before = await resolve("file_system.bash", npm_test)

    # Do
    write_bash({"allowlist_extra": ["npm test"]})
    added = await resolve("file_system.bash", npm_test)
    write_bash({})
    removed = await resolve("file_system.bash", npm_test)

    # Assert
    assert (await session.resolve("file_system.bash", npm_test)).decision == "ask"
    assert [before.decision, added.decision, removed.decision] == [
        "ask",
        "allow",
        "ask",
    ]


@pytest.mark.asyncio
async def test_a_profile_follows_its_session_into_another_directory(
    tmp_path: Path,
) -> None:
    """*Prepare*: A profile resolver that has already judged a call in the
        session's checkout, and a session that then moves to a worktree.
    *Do*: Write a file in the worktree through the profile.
    *Assert*: The write is inside the workdir again, as for the session.
    """
    # Prepare
    checkout = tmp_path / "checkout"
    worktree = tmp_path / "worktree"
    checkout.mkdir()
    worktree.mkdir()
    cwd = [checkout]
    orchestrator = FakeConfigOrchestrator(
        build_test_vibe_config(tools={"write_file": {"permission": "always"}})
    )
    store = PermissionStore()

    def tools_for(config: Callable[[], VibeConfigSchema]) -> ToolManager:
        tools = ToolManager(
            config,
            defer_mcp=True,
            cwd=checkout,
            harness_files=HarnessFilesManager().for_session(checkout),
            permission_getter=store.get_tool_permission,
        )
        if cwd[0] != checkout:
            tools.move_to(cwd[0], [cwd[0]])
        return tools

    session = UnifiedPermissionResolver(
        tools_for(lambda: orchestrator.config), store, orchestrator
    )
    resolve = SubagentPermissions(
        session, orchestrator, tools_for, cwd=lambda: cwd[0]
    ).resolver_for(_profile(write_file={"permission": "always"}))
    write: JsonObject = {"path": str(worktree / "notes.md"), "content": "x"}
    before = await resolve("file_system.write_file", write)

    # Do
    cwd[0] = worktree
    session.move_to(worktree, [worktree])
    after = await resolve("file_system.write_file", write)

    # Assert
    assert before.decision == "ask"
    assert after.decision == "allow"


@pytest.mark.asyncio
async def test_a_profile_that_asks_for_auto_approve_still_asks_under_an_ask_session(
    tmp_path: Path,
) -> None:
    """*Prepare*: A session on `ask` and a subagent profile that sets
    `bypass_tool_permissions`, `safety = "yolo"` and `permission = "always"`.
    *Do*: Resolve a write and a command through the profile.
    *Assert*: Both still ask: a profile never grants past its session.
    """
    # Prepare
    permissions, _ = _permissions(tmp_path)
    resolve = permissions.resolver_for({
        "bypass_tool_permissions": True,
        "safety": "yolo",
        "auto_approve": True,
        "tools": {
            "write_file": {"permission": "always"},
            "bash": {"permission": "always", "allowlist": ["*"]},
        },
    })

    # Do
    write = await resolve(
        "file_system.write_file", {"path": str(tmp_path / "x.txt"), "content": "x"}
    )
    command = await resolve("file_system.bash", {"command": "rm -rf build"})

    # Assert
    assert write.decision == "ask"
    assert command.decision == "ask"


async def _allow_all(builtin: str, arguments: Mapping[str, Any]) -> PermissionOutcome:
    return PermissionOutcome(decision="allow")


@pytest.mark.asyncio
async def test_an_inheriting_ceiling_refuses_a_route_it_denies_or_omits() -> None:
    """*Prepare*: A resolver that allows everything, under a provided ceiling
    that allows ``kb.lookup`` and denies ``tools.read``.
    *Do*: Resolve a route the ceiling allows, one it denies and one it omits.
    *Assert*: The first reaches the resolver; the other two are refused, the
    omitted one as much as the denied one.
    """
    # Prepare
    resolve = within_ceiling(
        "worker",
        {},
        _allow_all,
        provided_ceiling={"kb.lookup": "allow", "tools.read": "deny"},
    )

    # Do
    allowed = await resolve("kb.lookup", {})
    denied = await resolve("tools.read", {})
    omitted = await resolve("search.grep", {})

    # Assert
    assert allowed.decision == "allow"
    assert (denied.decision, denied.reason) == (
        "deny",
        "Tool 'tools.read' is not available to agent 'worker'",
    )
    assert (omitted.decision, omitted.reason) == (
        "deny",
        "Tool 'search.grep' is not available to agent 'worker'",
    )


@pytest.mark.asyncio
async def test_an_inheriting_ceiling_leaves_builtin_names_to_the_tool_ceiling() -> None:
    """*Prepare*: A provided ceiling that names no builtin, and a tool ceiling.
    *Do*: Resolve a builtin the tool ceiling denies and one it allows.
    *Assert*: The builtin routes are judged by the tool ceiling alone, as
    before: the provided ceiling neither denies nor grants them.
    """
    # Prepare
    resolve = within_ceiling(
        "worker",
        {"file_system.bash": "deny"},
        _allow_all,
        provided_ceiling={"kb.lookup": "allow"},
    )

    # Do
    denied = await resolve("file_system.bash", {"command": "ls"})
    allowed = await resolve("file_system.read_file", {"path": "/tmp/x"})

    # Assert
    assert (denied.decision, denied.reason) == (
        "deny",
        "Tool 'file_system.bash' is not available to agent 'worker'",
    )
    assert allowed.decision == "allow"


@pytest.mark.asyncio
async def test_a_non_inheriting_profile_has_no_provided_ceiling_to_enforce() -> None:
    """*Prepare*: The same allowing resolver, with ``provided_ceiling=None``
    (the default), as a non-inheriting profile's wiring passes it.
    *Do*: Resolve a provided route no ceiling names, and a builtin the tool
    ceiling denies.
    *Assert*: The route reaches the resolver unchanged, and the builtin is
    still refused by the tool ceiling: only the provided half stays inert.
    """
    # Prepare
    resolve = within_ceiling("plain", {"file_system.bash": "deny"}, _allow_all)

    # Do
    route = await resolve("search.grep", {})
    builtin = await resolve("file_system.bash", {"command": "ls"})

    # Assert
    assert route.decision == "allow"
    assert builtin.decision == "deny"


@pytest.mark.asyncio
async def test_an_empty_provided_ceiling_denies_every_route() -> None:
    """*Prepare*: An inheriting profile whose session offered no routes: its
    provided ceiling is empty.
    *Do*: Resolve any provided route.
    *Assert*: It is refused: absent from the ceiling means denied.
    """
    # Prepare
    resolve = within_ceiling("worker", {}, _allow_all, provided_ceiling={})

    # Do
    outcome = await resolve("kb.lookup", {})

    # Assert
    assert (outcome.decision, outcome.reason) == (
        "deny",
        "Tool 'kb.lookup' is not available to agent 'worker'",
    )
