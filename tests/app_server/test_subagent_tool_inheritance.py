"""Declared agent types that inherit the root Session's provided tools.

A ``DeclaredAgentTypeProfile`` with ``inherit_session_tools`` takes the parent's
provided tool groups, cut to the routes its ``provided_tool_ceiling`` allows and
the root-only routes it never shares; one without keeps its own tools only.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("mistralai_vibe_local_harness.vibe")

from mistralai_vibe_local_harness.protocol import (
    RustHarnessConfig,
    RustProvidedToolCall,
    RustProvidedToolCallAction,
    RustProvidedToolDefinition,
    RustRuntimeBuiltinToolCall,
    RustRuntimeBuiltinToolCallAction,
    RustToolGroupDefinition,
)
from mistralai_vibe_local_harness.vibe._host import (
    UnifiedHarnessSessionBackendHost,
    _core_config,
)
from mistralai_vibe_local_harness.vibe._runtime_config import LocalRuntimeAdapterConfig
from mistralai_vibe_local_harness.vibe._subagents._configuration import (
    ResolvedSubagentConfiguration,
    _binding_digest,
    resolve_declared_agent_types,
    resolve_subagent_configuration,
)
from mistralai_vibe_local_harness.vibe._subagents._models import (
    DeclaredAgentTypeProfile,
)


def _tool(name: str) -> RustProvidedToolDefinition:
    return RustProvidedToolDefinition(
        name=name,
        description="",
        input_schema={"type": "object"},
        exposure="direct_and_programmatic",
    )


def _group(name: str, *tools: str) -> RustToolGroupDefinition:
    return RustToolGroupDefinition(name=name, tools=[_tool(tool) for tool in tools])


def _root_config() -> RustHarnessConfig:
    config = _core_config("root-session")
    return config.model_copy(
        update={
            "capabilities": config.capabilities.model_copy(
                update={
                    "tool_groups": [
                        _group("tools", "read", "write"),
                        _group("search", "grep", "glob"),
                    ]
                },
                deep=True,
            )
        },
        deep=True,
    )


def _profile(**overrides: Any) -> DeclaredAgentTypeProfile:
    values: dict[str, Any] = {
        "agent_type": "reviewer",
        "description": "Reviews a diff and reports what it found",
        "profile_path": "/project/.vibe/agents/reviewer.md",
        "authority_digest": "a" * 64,
    }
    values.update(overrides)
    return DeclaredAgentTypeProfile(**values)


def _resolve(
    tmp_path: Path,
    profiles: list[DeclaredAgentTypeProfile],
    *,
    root_only_tools: frozenset[str] = frozenset(),
    configuration: ResolvedSubagentConfiguration | None = None,
) -> ResolvedSubagentConfiguration:
    adapter = LocalRuntimeAdapterConfig()
    if configuration is None:
        configuration = resolve_subagent_configuration(
            _root_config(),
            adapter,
            materialization_root=tmp_path,
            root_only_tools=root_only_tools,
        )
    return resolve_declared_agent_types(configuration, adapter, profiles)


def test_inheriting_binding_keeps_only_allowed_routes(tmp_path: Path) -> None:
    profile = _profile(
        inherit_session_tools=True,
        provided_tool_ceiling={"tools.read": "allow", "search.grep": "ask"},
    )
    resolved = _resolve(tmp_path, [profile], root_only_tools=frozenset({"tools.write"}))
    binding = resolved.bindings["reviewer"]
    # Root-only ``tools.write`` and ceiling-absent ``search.glob`` are gone;
    # ``deny`` would be gone too. ``search`` survives on ``grep`` alone.
    assert binding.core_config.capabilities.tool_groups == [
        _group("tools", "read"),
        _group("search", "grep"),
    ]
    assert binding.integrations_enabled is True
    assert binding.inherits_tool_groups is True
    assert binding.core_config.plugins == []


def test_inheriting_binding_with_empty_ceiling_inherits_nothing(tmp_path: Path) -> None:
    # A route absent from the ceiling is denied, so an empty ceiling denies all.
    profile = _profile(inherit_session_tools=True, provided_tool_ceiling={})
    resolved = _resolve(tmp_path, [profile])
    assert resolved.bindings["reviewer"].core_config.capabilities.tool_groups == []


def test_inheriting_binding_drops_denied_routes(tmp_path: Path) -> None:
    profile = _profile(
        inherit_session_tools=True,
        provided_tool_ceiling={
            "tools.read": "allow",
            "tools.write": "deny",
            "search.grep": "allow",
            "search.glob": "allow",
        },
    )
    resolved = _resolve(tmp_path, [profile])
    assert resolved.bindings["reviewer"].core_config.capabilities.tool_groups == [
        _group("tools", "read"),
        _group("search", "grep", "glob"),
    ]


def test_non_inheriting_binding_matches_pre_change_shape(tmp_path: Path) -> None:
    profile = _profile(
        inherit_session_tools=False, provided_tool_ceiling={"tools.read": "allow"}
    )
    resolved = _resolve(tmp_path, [profile], root_only_tools=frozenset({"tools.write"}))
    binding = resolved.bindings["reviewer"]
    assert binding.core_config.capabilities.tool_groups == []
    assert binding.core_config.plugins == []
    assert binding.integrations_enabled is False
    assert binding.inherits_tool_groups is False
    # The digest is exactly what it was before inheritance existed: the plain
    # profile tag and no integration authority.
    assert binding.template_digest == _binding_digest(
        binding.core_config,
        binding.adapter_config,
        profile=f"declared:{profile.authority_digest}:{profile.agent_type}",
        integration_authority=None,
    )


def test_template_digest_moves_only_on_expected_inputs(tmp_path: Path) -> None:
    adapter = LocalRuntimeAdapterConfig()
    ceiling_a = {"tools.read": "allow"}
    ceiling_b = {"tools.read": "ask"}

    def digest_of(profile: DeclaredAgentTypeProfile, authority: dict | None) -> str:
        configuration = resolve_subagent_configuration(
            _root_config(), adapter, materialization_root=tmp_path
        )
        if authority is not None:
            configuration = replace(configuration, integration_authority=authority)
        return (
            resolve_declared_agent_types(configuration, adapter, [profile])
            .bindings["reviewer"]
            .template_digest
        )

    authority = {
        "mcp": [],
        "allowed_connector_ids": [],
        "connector_policy_digest": "digest",
    }
    # The ceiling folds into the digest only for an inheriting profile.
    assert digest_of(
        _profile(inherit_session_tools=True, provided_tool_ceiling=ceiling_a), None
    ) != digest_of(
        _profile(inherit_session_tools=True, provided_tool_ceiling=ceiling_b), None
    )
    assert digest_of(
        _profile(inherit_session_tools=False, provided_tool_ceiling=ceiling_a), None
    ) == digest_of(
        _profile(inherit_session_tools=False, provided_tool_ceiling=ceiling_b), None
    )
    # The real integration authority reaches the digest only for an inheriting
    # profile.
    assert digest_of(
        _profile(inherit_session_tools=True, provided_tool_ceiling=ceiling_a), authority
    ) != digest_of(
        _profile(inherit_session_tools=True, provided_tool_ceiling=ceiling_a), None
    )
    assert digest_of(
        _profile(inherit_session_tools=False, provided_tool_ceiling=ceiling_a),
        authority,
    ) == digest_of(
        _profile(inherit_session_tools=False, provided_tool_ceiling=ceiling_a), None
    )


def test_declared_bindings_do_not_restore_plugins(tmp_path: Path) -> None:
    inheriting = _profile(
        agent_type="inheritor",
        inherit_session_tools=True,
        provided_tool_ceiling={"tools.read": "allow"},
    )
    plain = _profile(agent_type="plain", inherit_session_tools=False)
    resolved = _resolve(tmp_path, [inheriting, plain])
    # The generic child restores the parent's plugins; declared ones never do,
    # inheriting or not, so their ``plugins`` stay empty.
    assert resolved.bindings[None].restores_plugins is True
    for name in ("inheritor", "plain"):
        binding = resolved.bindings[name]
        assert binding.restores_plugins is False
        assert binding.core_config.plugins == []


def test_inherited_client_tools_filter_at_the_choke_point(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = UnifiedHarnessSessionBackendHost(storage_root=tmp_path)
    parent_groups = (
        _group("ui", "ask_user_question"),
        _group("vibe", "todo", "web_fetch"),
        _group("kb", "lookup"),
    )
    monkeypatch.setattr(
        host, "_declared_client_tools", lambda session_id: parent_groups
    )

    # The generic child takes the parent's declared tools whole, as before.
    resolved = _resolve(tmp_path, [])
    assert host._inherited_client_tools("parent", resolved.bindings[None]) == tuple(
        parent_groups
    )

    # A declared child inheriting session tools takes only the routes its
    # binding's ceiling allows: ``ui.ask_user_question`` is root-only and the
    # ``vibe`` routes are absent from the ceiling, so both are never advertised.
    profile = _profile(
        inherit_session_tools=True, provided_tool_ceiling={"kb.lookup": "allow"}
    )
    binding = _resolve(tmp_path, [profile]).bindings["reviewer"]
    assert binding.provided_tool_ceiling == {"kb.lookup": "allow"}
    assert host._inherited_client_tools("parent", binding) == (_group("kb", "lookup"),)

    # A non-inheriting declared binding carries no ceiling.
    plain = _resolve(tmp_path, [_profile(agent_type="plain")]).bindings["plain"]
    assert plain.provided_tool_ceiling is None

    # A root that is not loaded answers None, as before.
    monkeypatch.setattr(host, "_declared_client_tools", lambda session_id: None)
    assert host._inherited_client_tools("parent", binding) is None


def _root_config_with_mcp() -> RustHarnessConfig:
    config = _core_config("root-session")
    return config.model_copy(
        update={
            "capabilities": config.capabilities.model_copy(
                update={
                    "tool_groups": [
                        _group("vibe", "todo"),
                        _group("mcp_fake", "echo", "summarize"),
                    ]
                },
                deep=True,
            )
        },
        deep=True,
    )


def test_inheriting_binding_inherits_an_mcp_group_cut_to_the_ceiling(
    tmp_path: Path,
) -> None:
    """A declared child that inherits takes the root's MCP server group, cut
    to the routes its provided-tool ceiling allows; a route the ceiling omits
    is denied, exactly as a root-only route is.
    """
    profile = _profile(
        inherit_session_tools=True,
        provided_tool_ceiling={"mcp_fake.echo": "allow", "vibe.todo": "deny"},
    )
    configuration = resolve_subagent_configuration(
        _root_config_with_mcp(),
        LocalRuntimeAdapterConfig(),
        materialization_root=tmp_path,
    )
    resolved = resolve_declared_agent_types(
        configuration, LocalRuntimeAdapterConfig(), [profile]
    )
    binding = resolved.bindings["reviewer"]
    assert binding.core_config.capabilities.tool_groups == [_group("mcp_fake", "echo")]


def test_non_inheriting_binding_inherits_no_mcp_group(tmp_path: Path) -> None:
    """The same MCP group stays with the root only when the profile does not
    inherit: the child's tool groups are empty, as before inheritance.
    """
    profile = _profile(
        inherit_session_tools=False, provided_tool_ceiling={"mcp_fake.echo": "allow"}
    )
    configuration = resolve_subagent_configuration(
        _root_config_with_mcp(),
        LocalRuntimeAdapterConfig(),
        materialization_root=tmp_path,
    )
    resolved = resolve_declared_agent_types(
        configuration, LocalRuntimeAdapterConfig(), [profile]
    )
    binding = resolved.bindings["reviewer"]
    assert binding.core_config.capabilities.tool_groups == []


def _provided_action(group: str, tool: str) -> RustProvidedToolCallAction:
    return RustProvidedToolCallAction(
        action_id="action-1",
        turn_id="turn-1",
        call_id="call-1",
        call=RustProvidedToolCall(group_name=group, tool_name=tool, arguments={}),
    )


def _builtin_action(name: str) -> RustRuntimeBuiltinToolCallAction:
    return RustRuntimeBuiltinToolCallAction(
        action_id="action-1",
        turn_id="turn-1",
        call_id="call-1",
        call=RustRuntimeBuiltinToolCall(name=name, arguments={}),  # type: ignore[arg-type]
    )


def _action_state(
    *, bypass: bool, provided_tool_ceiling: dict[str, Any] | None, executor: Any = None
) -> Any:
    from mistralai_vibe_local_harness.vibe._local_actions import (
        HookHandlers,
        _LocalActionState,
    )

    config = LocalRuntimeAdapterConfig(bypass_approval=bypass, provided_tool_mode="ask")
    return _LocalActionState(
        config,
        None,
        executor,
        HookHandlers(),
        "child-session",
        provided_tool_ceiling=provided_tool_ceiling,
    )


@pytest.mark.asyncio
async def test_call_time_ceiling_deny_holds_under_bypass_approval() -> None:
    """An inheriting child's ceiling denies a provided route at call time even
    when the session bypasses approvals: the gate checks the ceiling before
    the mode shortcut, so a denied or absent route never reaches the executor.
    """
    from mistralai_vibe_local_harness.protocol import RustToolFailedEvent

    ceiling = {"mcp_x.echo": "allow"}
    state = _action_state(bypass=True, provided_tool_ceiling=ceiling)

    # ``ask`` under bypass_approval would run unasked without the ceiling.
    denied = await state._gate_tool_call(_provided_action("mcp_x", "secret"), "ask")
    assert isinstance(denied, RustToolFailedEvent)
    assert denied.result.error.code == "tool_denied"
    absent = await state._gate_tool_call(_provided_action("kb", "lookup"), "allow")
    assert isinstance(absent, RustToolFailedEvent)
    assert absent.result.error.code == "tool_denied"
    # A route the ceiling allows is untouched by the gate.
    allowed = await state._gate_tool_call(_provided_action("mcp_x", "echo"), "ask")
    assert allowed is None


@pytest.mark.asyncio
async def test_call_time_ceiling_deny_reaches_the_executor_path() -> None:
    """The refusal is what the model sees: ``execute`` returns the failed tool
    event and the provided-tool executor never runs.
    """
    from mistralai_vibe_local_harness.protocol import (
        RustProtocolError,
        RustToolFailedEvent,
        RustToolFailureResult,
    )

    calls: list[Any] = []

    async def executor(action: Any) -> Any:
        calls.append(action)
        return RustToolFailedEvent(
            action_id=action.action_id,
            call_id=action.call_id,
            result=RustToolFailureResult(
                error=RustProtocolError(
                    code="unreachable", message="", retryable=False, details=None
                )
            ),
        )

    state = _action_state(
        bypass=True, provided_tool_ceiling={"mcp_x.echo": "allow"}, executor=executor
    )
    event = await state.execute(_provided_action("mcp_x", "secret"))
    assert isinstance(event, RustToolFailedEvent)
    assert event.result.error.code == "tool_denied"
    assert calls == []

    await state.execute(_provided_action("mcp_x", "echo"))
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_ceiling_is_inert_for_a_non_inheriting_child_and_for_builtins() -> None:
    """No ceiling means no gate-level deny (the child inherits nothing, so
    there is nothing to narrow), and builtins keep the narrowed-mode path.
    """
    plain = _action_state(bypass=True, provided_tool_ceiling=None)
    assert (
        await plain._gate_tool_call(_provided_action("mcp_x", "secret"), "ask") is None
    )

    inheriting = _action_state(
        bypass=True, provided_tool_ceiling={"mcp_x.echo": "allow"}
    )
    assert (
        await inheriting._gate_tool_call(_builtin_action("file_system.bash"), "allow")
        is None
    )


@pytest.mark.asyncio
async def test_ui_ask_user_question_is_root_only_and_denied_at_the_gate() -> None:
    """An inheriting profile's provided ceiling denies ``ui.ask_user_question``
    (root-only), and the gate's ``within_ceiling`` refuses the call with it.
    """
    from vibe.app_server._provided_tools import USER_QUESTION
    from vibe.app_server._runtime import (
        _ROOT_ONLY_TOOL_ROUTES,
        rust_agent_provided_tool_ceiling,
    )
    from vibe.app_server._subagent_permissions import within_ceiling
    from vibe.core.tools.models import ToolPermission

    assert USER_QUESTION in _ROOT_ONLY_TOOL_ROUTES
    ceiling = rust_agent_provided_tool_ceiling(
        provided_routes={
            USER_QUESTION: ToolPermission.ASK,
            "mcp_x.echo": ToolPermission.ASK,
        },
        root_only=_ROOT_ONLY_TOOL_ROUTES,
        overrides={},
    )
    assert ceiling[USER_QUESTION] == "deny"
    assert ceiling["mcp_x.echo"] == "ask"

    async def allow_all(builtin: str, arguments: Any) -> Any:
        from mistralai_vibe_local_harness.vibe._permissions import PermissionOutcome

        return PermissionOutcome(decision="allow")

    resolve = within_ceiling("reviewer", {}, allow_all, provided_ceiling=ceiling)
    outcome = await resolve(USER_QUESTION, {})
    assert outcome.decision == "deny"
    outcome = await resolve("mcp_x.echo", {})
    assert outcome.decision == "allow"


def _mcp_snapshot(server_name: str, *tool_names: str) -> Any:
    from mistralai_vibe_local_harness.vibe._mcp_models import (
        MCPRemoteToolDescriptor,
        MCPSourceState,
        ResolvedMCPServerConfig,
    )
    from mistralai_vibe_local_harness.vibe._mcp_naming import build_route_snapshot

    server = ResolvedMCPServerConfig(
        name=server_name, transport="http", url="http://localhost"
    )
    descriptors = tuple(
        MCPRemoteToolDescriptor(remote_name=name, input_schema={"type": "object"})
        for name in tool_names
    )
    return build_route_snapshot(
        catalog_revision="rev-1",
        resolved=[(server, descriptors)],
        sources=(
            MCPSourceState(
                name=server_name, status="connected", descriptors=descriptors
            ),
        ),
    )


def test_snapshot_push_cuts_advertised_mcp_groups_to_the_ceiling() -> None:
    """A declared child's MCP snapshot is cut to the ceiling's routes (minus
    root-only) when the push composes it into Core's capabilities, through the
    real route-snapshot path.
    """
    from mistralai_vibe_local_harness.vibe._host import _integration_capability_update

    snapshot = _mcp_snapshot("fake", "echo", "summarize")
    [group] = snapshot.groups
    assert group.name == "mcp_fake"

    base = _core_config("child-session").capabilities
    update = _integration_capability_update(
        base,
        mcp_snapshot=lambda: snapshot,
        connector_snapshot=lambda: None,
        route_ceiling={"mcp_fake.echo": "allow"},
        root_only_routes=frozenset({"ui.ask_user_question"}),
    )
    live = base.model_copy(update={"tool_groups": []}, deep=True)
    result = update(live)
    assert [(g.name, [t.name for t in g.tools]) for g in result.tool_groups] == [
        ("mcp_fake", ["echo"])
    ]

    # Without a ceiling (a root or the generic child) the full snapshot lands.
    plain_update = _integration_capability_update(
        base, mcp_snapshot=lambda: snapshot, connector_snapshot=lambda: None
    )
    plain_result = plain_update(live)
    assert [(g.name, [t.name for t in g.tools]) for g in plain_result.tool_groups] == [
        ("mcp_fake", ["echo", "summarize"])
    ]


def test_colliding_mcp_server_names_resolve_through_harness_naming() -> None:
    """Two servers whose normalized names collide land under the digest-
    suffixed group name the Runtime assigns, so a ceiling keyed by that name
    matches the route the child actually sees.
    """
    from mistralai_vibe_local_harness.vibe._mcp_naming import resolve_mcp_group_names

    names = resolve_mcp_group_names(["my server", "my_server"], set())
    # Both collide on the normalized name, so both take a digest suffix.
    assert names["my server"] != "mcp_my_server"
    assert names["my server"].startswith("mcp_my_server_")
    assert names["my_server"] != names["my server"]

    # The snapshot builder resolves the same names for a colliding pair.
    from mistralai_vibe_local_harness.vibe._mcp_models import (
        MCPRemoteToolDescriptor,
        MCPSourceState,
        ResolvedMCPServerConfig,
    )
    from mistralai_vibe_local_harness.vibe._mcp_naming import build_route_snapshot

    entries = [
        (
            ResolvedMCPServerConfig(
                name=name, transport="http", url="http://localhost"
            ),
            (MCPRemoteToolDescriptor(remote_name="echo"),),
        )
        for name in ("my server", "my_server")
    ]
    snapshot = build_route_snapshot(
        catalog_revision="rev-1",
        resolved=entries,
        sources=tuple(
            MCPSourceState(name=server.name, status="connected", descriptors=tools)
            for server, tools in entries
        ),
    )
    by_server = {group.name for group in snapshot.groups}
    assert by_server == {names["my server"], names["my_server"]}


def test_bare_tool_names_match_dotted_provided_routes_in_the_ceiling() -> None:
    """A profile's bare ``enabled_tools``/``disabled_tools`` names match the
    tool in any group: ``web_search`` reaches ``vibe.web_search`` and
    ``mcp_x.web_search`` alike — the live gap where a bare name matched no
    ``group.tool`` route and the ceiling denied everything.
    """
    from vibe.app_server._runtime import (
        _ROOT_ONLY_TOOL_ROUTES,
        rust_agent_provided_tool_ceiling,
    )
    from vibe.core.tools.models import ToolPermission

    routes = {
        "vibe.web_search": ToolPermission.ASK,
        "vibe.web_fetch": ToolPermission.ASK,
        "mcp_x.web_search": ToolPermission.ALWAYS,
        "mcp_x.other": ToolPermission.ASK,
        "ui.ask_user_question": ToolPermission.ASK,
    }
    ceiling = rust_agent_provided_tool_ceiling(
        routes, _ROOT_ONLY_TOOL_ROUTES, {"enabled_tools": ["web_search", "web_fetch"]}
    )
    assert ceiling["vibe.web_search"] == "ask"
    assert ceiling["mcp_x.web_search"] == "allow"
    assert ceiling["vibe.web_fetch"] == "ask"
    assert ceiling["mcp_x.other"] == "deny"
    # Root-only stays denied whatever the bare name declares.
    assert ceiling["ui.ask_user_question"] == "deny"

    # A dotted glob still names the route whole, and a bare disabled name
    # denies the tool in every group.
    ceiling = rust_agent_provided_tool_ceiling(
        routes,
        _ROOT_ONLY_TOOL_ROUTES,
        {"enabled_tools": ["mcp_x.*"], "disabled_tools": ["web_fetch"]},
    )
    assert ceiling["mcp_x.web_search"] == "allow"
    assert ceiling["mcp_x.other"] == "ask"
    assert ceiling["vibe.web_fetch"] == "deny"
    assert ceiling["vibe.web_search"] == "deny"


def test_a_bare_tools_stanza_narrows_the_dotted_route() -> None:
    """``[tools.web_search] permission = "never"`` denies ``*.web_search`` in
    any group; a whole-route stanza beats the bare one.
    """
    from vibe.app_server._runtime import rust_agent_provided_tool_ceiling
    from vibe.core.tools.models import ToolPermission

    routes = {
        "vibe.web_search": ToolPermission.ALWAYS,
        "mcp_x.web_search": ToolPermission.ALWAYS,
    }
    ceiling = rust_agent_provided_tool_ceiling(
        routes,
        frozenset(),
        {
            "enabled_tools": ["web_search"],
            "tools": {"web_search": {"permission": "never"}},
        },
    )
    assert ceiling["vibe.web_search"] == "deny"
    assert ceiling["mcp_x.web_search"] == "deny"

    ceiling = rust_agent_provided_tool_ceiling(
        {"vibe.web_search": ToolPermission.ALWAYS},
        frozenset(),
        {
            "enabled_tools": ["web_search"],
            "tools": {
                "web_search": {"permission": "never"},
                "vibe.web_search": {"permission": "ask"},
            },
        },
    )
    assert ceiling["vibe.web_search"] == "ask"


def test_session_api_root_with_empty_tool_groups_still_offers_provided_routes(
    tmp_path: Path,
) -> None:
    """On the Session API path the root's ``capabilities.tool_groups`` is empty,
    so the inheriting child's own base groups are empty too; the provided
    routes reach it through the parent's declared client tools cut by the
    binding's ceiling. Pin both halves: the ceiling allows the bare-named
    route, and the declared-tools channel keeps it.
    """
    from mistralai_vibe_local_harness.vibe._host import _within_inherited_routes
    from vibe.app_server._runtime import (
        _ROOT_ONLY_TOOL_ROUTES,
        rust_agent_provided_tool_ceiling,
    )
    from vibe.core.tools.models import ToolPermission

    root = _core_config("root-session")
    root = root.model_copy(
        update={
            "capabilities": root.capabilities.model_copy(
                update={"tool_groups": []}, deep=True
            )
        },
        deep=True,
    )
    ceiling = rust_agent_provided_tool_ceiling(
        {"vibe.web_search": ToolPermission.ASK, "vibe.todo": ToolPermission.ASK},
        _ROOT_ONLY_TOOL_ROUTES,
        {"enabled_tools": ["web_search"]},
    )
    profile = _profile(inherit_session_tools=True, provided_tool_ceiling=ceiling)
    resolved = _resolve(
        tmp_path,
        [profile],
        configuration=resolve_subagent_configuration(
            root, LocalRuntimeAdapterConfig(), materialization_root=tmp_path
        ),
    )
    binding = resolved.bindings["reviewer"]
    assert binding.core_config.capabilities.tool_groups == []
    assert binding.inherits_tool_groups is True
    assert binding.provided_tool_ceiling == {
        "vibe.web_search": "ask",
        "vibe.todo": "deny",
    }
    # The channel that delivers on the Session API path: the parent's declared
    # groups, cut by the ceiling, still carry the allowed route.
    ceiling = binding.provided_tool_ceiling
    assert ceiling is not None
    declared = [_group("vibe", "web_search", "todo")]
    assert _within_inherited_routes(declared, ceiling, frozenset()) == (
        _group("vibe", "web_search"),
    )


def test_session_mcp_servers_join_the_route_universe() -> None:
    """A configured MCP server's cached tools are enumerated under the same
    harness naming the Runtime's snapshot uses, so a ceiling can key them.
    """
    from vibe.app_server._runtime import _provided_route_universe

    routes = _provided_route_universe(session_mcp={"lific": ["create_issue", "search"]})
    assert "mcp_lific.create_issue" in routes
    assert "mcp_lific.search" in routes
    assert "mcp_lific.missing" not in routes


def test_cached_mcp_tool_names_read_descriptor_records(tmp_path: Path) -> None:
    """The descriptor cache reader maps server name to tool names, skips
    unparseable records, and ``_session_mcp_tool_names`` honors ``enable_mcp``,
    disabled servers and disabled tools.
    """
    import json

    from vibe.app_server._runtime import _cached_mcp_tool_names, _session_mcp_tool_names
    from vibe.core.config.models import MCPStdio, SessionLoggingConfig
    from vibe.core.config.vibe_schema import VibeConfigSchema

    cache = tmp_path / "logs" / "mcp-descriptors" / "unified" / "v2"
    cache.mkdir(parents=True)
    (cache / "a.json").write_text(
        json.dumps({
            "sourceName": "lific",
            "descriptors": [{"remoteName": "search"}, {"remoteName": "create_issue"}],
        }),
        encoding="utf-8",
    )
    (cache / "broken.json").write_text("{not json", encoding="utf-8")
    (cache / "other.json").write_text(
        json.dumps({"sourceName": "gone", "descriptors": [{"remoteName": "x"}]}),
        encoding="utf-8",
    )
    names = _cached_mcp_tool_names(cache.parent)
    assert names == {"gone": ["x"], "lific": ["create_issue", "search"]}

    config = VibeConfigSchema(
        mcp_servers=[
            MCPStdio(
                name="lific",
                transport="stdio",
                command="fake",
                disabled_tools=["search"],
            ),
            MCPStdio(name="off", transport="stdio", command="fake", disabled=True),
        ],
        session_logging=SessionLoggingConfig(
            save_dir=str(tmp_path / "logs" / "session")
        ),
    )
    assert _session_mcp_tool_names(config) == {"lific": ["create_issue"]}
    assert (
        _session_mcp_tool_names(config.model_copy(update={"enable_mcp": False})) == {}
    )
