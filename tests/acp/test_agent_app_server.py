from __future__ import annotations

import asyncio
import base64
from contextlib import suppress
import json
from pathlib import Path
import socket
from typing import Any
from unittest.mock import AsyncMock, call, patch

from acp import RequestError
from acp.agent.connection import AgentSideConnection
from acp.schema import ClientCapabilities, ListSessionsResponse, TextContentBlock
import pytest

from tests.acp.conftest import _create_acp_agent
from tests.stubs.fake_client import FakeClient
from vibe.acp.agent import RETRYING_EXT_METHOD, VibeAcpAgent
from vibe.acp.exceptions import (
    ConfigurationError,
    InvalidRequestError,
    NotImplementedMethodError,
    SessionNotFoundError,
    UnauthenticatedError,
)
from vibe.app_server.events import (
    SessionSnapshot,
    TurnCompleted,
    TurnQueueUpdated,
    TurnStarted,
)
from vibe.app_server.local import (
    LocalHarnessHost,
    LocalHarnessOptions,
    NewSessionIntent,
)
from vibe.app_server.models import (
    PublicTurn,
    PublicTurnQueue,
    PublicTurnStatus,
    PublicTurnStopReason,
)
from vibe.app_server.protocol import (
    AppServerResponseError,
    BackgroundProcessOutputParams,
    BackgroundProcessStopParams,
    InvalidParamsData,
    InvalidParamsIssue,
    ProtocolError,
    ProtocolErrorCode,
    SessionListParams,
    SessionReadParams,
    TurnQueueEditSaveParams,
    TurnQueueSteerParams,
)
from vibe.app_server.session import AppServerSession


@pytest.mark.asyncio
async def test_new_session_without_a_key_is_unauthenticated(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """*Prepare*: An ACP agent over a real backend, for a user with no key.
    *Do*: Open a session.
    *Assert*: ``UnauthenticatedError`` naming the provider.

    The code is what an editor reads to offer a sign-in; the
    ``ConfigurationError`` this used to be sends the user to edit
    ``config.toml`` instead. The Unified backend must answer
    ``UNAUTHORIZED`` with a provider.
    """
    # Prepare
    monkeypatch.delenv("MISTRAL_API_KEY")
    harness_host = LocalHarnessHost()

    async def start_session(options: LocalHarnessOptions) -> AppServerSession:
        return await harness_host.start(options)

    agent = VibeAcpAgent(session_starter=start_session)
    client = FakeClient()
    agent.on_connect(client)
    client.on_connect(agent)

    try:
        # Do
        with pytest.raises(UnauthenticatedError) as exc_info:
            await agent.new_session(cwd=str(tmp_path), mcp_servers=[])
    finally:
        await agent.close()
        await harness_host.close()

    # Assert
    assert str(exc_info.value) == "Sign in to Mistral to continue."


@pytest.mark.asyncio
async def test_new_session_succeeds_with_editor_api_key_when_oidc_is_persisted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """*Prepare*: Persisted ``auth_mechanism.json = oidc`` on disk, and an
    editor-configured ``MISTRAL_API_KEY`` in the ACP process environment
    (VIBE-6326).
    *Do*: Start an ACP session over a real backend.
    *Assert*: Session start succeeds using the explicit key, and
    ``auth_mechanism.json`` remains ``oidc``.
    """
    from vibe.setup.auth._auth_mechanism import (
        AuthMechanism,
        read_persisted_auth_mechanism,
        write_persisted_auth_mechanism,
    )

    write_persisted_auth_mechanism(AuthMechanism.OIDC)
    monkeypatch.setenv("VIBE_CLI_OIDC_ENABLED", "true")
    monkeypatch.setenv("MISTRAL_API_KEY", "editor-provided-api-key")
    harness_host = LocalHarnessHost()

    async def start_session(options: LocalHarnessOptions) -> AppServerSession:
        return await harness_host.start(options)

    agent = VibeAcpAgent(session_starter=start_session)
    client = FakeClient()
    agent.on_connect(client)
    client.on_connect(agent)

    try:
        response = await agent.new_session(cwd=str(tmp_path), mcp_servers=[])
    finally:
        await agent.close()
        await harness_host.close()

    assert response.session_id
    assert read_persisted_auth_mechanism() is AuthMechanism.OIDC


@pytest.mark.asyncio
async def test_new_session_error_surfaces_invalid_params_detail(tmp_path: Path) -> None:
    """*Prepare*: An ACP agent whose app server rejects the session with a
    field-level ``INVALID_PARAMS`` issue. *Do*: Open a session. *Assert*: The
    ``ConfigurationError`` carries the rendered detail, not just the protocol
    code name, so an editor shows what actually failed.
    """
    issue = InvalidParamsIssue(
        path=["message", "content", 1, "resource", "resource"],
        message="Unable to extract tag using discriminator 'kind'",
    )

    async def start_session(options: LocalHarnessOptions) -> AppServerSession:
        raise AppServerResponseError(
            ProtocolError(
                code=ProtocolErrorCode.INVALID_PARAMS,
                message="Invalid request parameters",
                data=InvalidParamsData(error_count=1, issues=[issue]).model_dump(
                    mode="json"
                ),
            )
        )

    agent = VibeAcpAgent(session_starter=start_session)
    client = FakeClient()
    agent.on_connect(client)
    client.on_connect(agent)

    try:
        # Do
        with pytest.raises(ConfigurationError) as exc_info:
            await agent.new_session(cwd=str(tmp_path), mcp_servers=[])
    finally:
        await agent.close()

    # Assert
    assert "Invalid request parameters" in str(exc_info.value)
    assert "Unable to extract tag using discriminator 'kind'" in str(exc_info.value)


@pytest.mark.asyncio
async def test_list_sessions_pages_native_results_and_maps_invalid_params(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    agent = _create_acp_agent()
    cwd = str(tmp_path)
    row = {"cwd": cwd, "status": {"type": "idle"}, "createdAt": 1, "updatedAt": 2}
    first = {
        "items": [{**row, "id": "z"}, {**row, "id": "a"}],
        "nextCursor": "opaque-next",
    }
    terminal = {"items": [{**row, "id": "last"}]}
    unfiltered = {"items": []}
    invalid = AppServerResponseError(
        ProtocolError(
            code=ProtocolErrorCode.INVALID_PARAMS,
            message="Invalid request parameters",
            data={
                "issues": [{"path": ["cwd"], "message": "must be absolute"}],
                "errorCount": 1,
            },
        )
    )
    conflict = AppServerResponseError(
        ProtocolError(code=ProtocolErrorCode.CONFLICT, message="catalog unavailable")
    )

    try:
        host = await agent._host_resources()
        request = AsyncMock(
            side_effect=[first, terminal, unfiltered, invalid, conflict]
        )
        monkeypatch.setattr(host._client, "request", request)

        def wire(page: ListSessionsResponse) -> dict[str, Any]:
            return page.model_dump(
                mode="json", by_alias=True, exclude_none=True, exclude_unset=True
            )

        first_wire = wire(await agent.list_sessions(cwd=cwd))
        assert [item["sessionId"] for item in first_wire["sessions"]] == ["z", "a"]
        assert first_wire["nextCursor"] == "opaque-next"
        request.assert_awaited_once_with(
            "session/list", SessionListParams(cwd=cwd, cursor=None)
        )

        second_wire = wire(
            await agent.list_sessions(cwd=cwd, cursor=first_wire["nextCursor"])
        )
        request.assert_awaited_with(
            "session/list", SessionListParams(cwd=cwd, cursor="opaque-next")
        )
        assert request.await_count == 2
        assert [item["sessionId"] for item in second_wire["sessions"]] == ["last"]
        assert "nextCursor" not in second_wire

        assert wire(await agent.list_sessions()) == {"sessions": []}
        request.assert_awaited_with("session/list", SessionListParams())

        with pytest.raises(
            InvalidRequestError, match="cwd: must be absolute"
        ) as exc_info:
            await agent.list_sessions(cwd=cwd)
        assert exc_info.value.code == -32602

        with pytest.raises(AppServerResponseError) as native_error:
            await agent.list_sessions(cwd=cwd)
        assert native_error.value is conflict
    finally:
        await agent.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["cursor_invalid", "cursor_mismatch"])
async def test_list_sessions_preserves_cursor_refusal_reason(
    monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    agent = _create_acp_agent()
    try:
        host = await agent._host_resources()
        error = AppServerResponseError(
            ProtocolError(
                code=ProtocolErrorCode.INVALID_PARAMS,
                message="Invalid session list cursor",
                data={"reason": reason},
            )
        )
        monkeypatch.setattr(host._client, "request", AsyncMock(side_effect=error))

        with pytest.raises(RequestError) as exc_info:
            await agent.list_sessions(cursor="opaque-cursor")

        assert exc_info.value.code == -32602
        assert exc_info.value.data == {"reason": reason}
    finally:
        await agent.close()


@pytest.mark.asyncio
async def test_background_bridge_scopes_alias_and_preserves_native_results(
    tmp_path: Path,
) -> None:
    """Background controls address a live ACP alias, while the resource keeps
    the resolved native session ID and returns native bytes/cursors unchanged.
    """
    agent = _create_acp_agent()
    try:
        session = await agent._create_session(
            tmp_path, NewSessionIntent(), acp_session_id="acp-alias"
        )
        native = await session.app_server._ensure_attached()
        native_id = session.app_server.session_id
        assert native_id != session.id

        with patch.object(native, "request", new_callable=AsyncMock) as native_request:
            common_params = {"sessionId": session.id, "processId": "process-7"}
            output_params = {
                **common_params,
                "fromEnd": True,
                "cursor": 4,
                "waitMs": 125,
                "maxBytes": 5_000,
                "_meta": {"request": "panel-refresh"},
            }
            output = {
                "availability": "available",
                "processId": "process-7",
                "outputBase64": "AP8=",
                "outputStartCursor": 4,
                "nextCursor": 6,
                "bytesAvailable": 6,
                "hasMore": False,
                "truncatedBefore": True,
                "isFinal": True,
            }
            stopped = {"processId": "process-7", "status": "stopped", "exitCode": 143}
            with pytest.raises(NotImplementedMethodError) as unknown:
                await agent.ext_method("background/unknown", {})
            assert unknown.value.code == -32601
            with pytest.raises(InvalidRequestError) as invalid:
                await agent.ext_method(
                    "background/output", {**output_params, "maxBytes": 64_001}
                )
            assert invalid.value.code == -32602
            native_request.side_effect = AppServerResponseError(
                ProtocolError(code=ProtocolErrorCode.NOT_FOUND, message="gone")
            )
            with pytest.raises(SessionNotFoundError) as missing_list:
                await agent.ext_method("background/list", {"sessionId": session.id})
            assert missing_list.value.data == {"session_id": session.id}
            native_request.reset_mock()
            with pytest.raises(SessionNotFoundError):
                await agent.ext_method(
                    "background/output", {**output_params, "sessionId": "missing"}
                )
            native_request.assert_not_awaited()

            native_request.side_effect = [output, stopped]
            assert await agent.ext_method("background/output", output_params) == output
            assert await agent.ext_method("background/stop", common_params) == stopped
            assert native_request.await_args_list == [
                call(
                    "session/backgroundProcess/output",
                    BackgroundProcessOutputParams(
                        session_id=native_id,
                        process_id="process-7",
                        from_end=True,
                        cursor=4,
                        wait_ms=125,
                        max_bytes=5_000,
                    ),
                ),
                call(
                    "session/backgroundProcess/stop",
                    BackgroundProcessStopParams(
                        session_id=native_id, process_id="process-7"
                    ),
                ),
            ]

            for error_code, expected in (
                (ProtocolErrorCode.NOT_FOUND, InvalidRequestError),
                (ProtocolErrorCode.NOT_IMPLEMENTED, NotImplementedMethodError),
            ):
                native_request.side_effect = AppServerResponseError(
                    ProtocolError(code=error_code, message="native failure")
                )
                with pytest.raises(expected):
                    await agent.ext_method("background/stop", common_params)
    finally:
        await agent.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error_code",
    [ProtocolErrorCode.NOT_IMPLEMENTED, ProtocolErrorCode.METHOD_NOT_FOUND],
)
async def test_context_read_maps_unsupported_native_methods(
    error_code: ProtocolErrorCode, tmp_path: Path
) -> None:
    agent = _create_acp_agent()
    try:
        session = await agent._create_session(
            tmp_path, NewSessionIntent(), acp_session_id="acp-alias"
        )
        error = AppServerResponseError(
            ProtocolError(code=error_code, message="context unavailable")
        )
        with patch.object(
            session.app_server.resources.sessions,
            "read_context",
            new=AsyncMock(side_effect=error),
        ):
            with pytest.raises(NotImplementedMethodError) as exc_info:
                await agent.ext_method("context/read", {"sessionId": session.id})
        assert exc_info.value.code == -32601
    finally:
        await agent.close()


@pytest.mark.asyncio
async def test_queue_replace_distinguishes_missing_session_and_item(
    tmp_path: Path,
) -> None:
    agent = _create_acp_agent()
    try:
        session = await agent._create_session(
            tmp_path, NewSessionIntent(), acp_session_id="acp-alias"
        )
        native = await session.app_server._ensure_attached()
        params = {
            "sessionId": session.id,
            "queueItemId": "missing-item",
            "entries": [
                {
                    "role": "user",
                    "entryId": "entry-1",
                    "content": [{"type": "text", "text": "replacement"}],
                }
            ],
            "idempotencyKey": "replace-1",
        }
        with patch.object(native, "request", new_callable=AsyncMock) as request:
            request.side_effect = AppServerResponseError(
                ProtocolError(code=ProtocolErrorCode.NOT_FOUND, message="gone")
            )
            with pytest.raises(SessionNotFoundError) as missing_replace:
                await agent.ext_method("queue/replace", params)
            assert missing_replace.value.data == {"session_id": session.id}

            with pytest.raises(SessionNotFoundError) as missing_enqueue:
                await agent.ext_method(
                    "queue/enqueue",
                    {
                        key: value
                        for key, value in params.items()
                        if key != "queueItemId"
                    },
                )
            assert missing_enqueue.value.data == {"session_id": session.id}

            request.side_effect = AppServerResponseError(
                ProtocolError(
                    code=ProtocolErrorCode.NOT_FOUND,
                    message="item gone",
                    data={"queueItemId": None},
                )
            )
            assert await agent.ext_method("queue/replace", params) == {"item": None}
    finally:
        await agent.close()


@pytest.mark.asyncio
async def test_queue_read_scopes_alias_and_returns_native_state(tmp_path: Path) -> None:
    agent = _create_acp_agent()
    try:
        session = await agent._create_session(
            tmp_path, NewSessionIntent(), acp_session_id="acp-alias"
        )
        native = await session.app_server._ensure_attached()
        native_id = session.app_server.session_id
        native_state = session.app_server.state.model_dump(mode="json", by_alias=True)
        native_state["eventId"] = 17
        native_state["session"]["status"] = {
            "type": "blocked",
            "activeTurnId": "turn-blocked",
            "callbackId": "callback-1",
            "reason": "needs approval",
        }
        entry = {
            "role": "user",
            "entryId": "entry-1",
            "content": [{"type": "text", "text": "queued"}],
            "annotations": {},
        }
        native_state["turnQueue"] = {
            "items": [{"id": "queue-1", "createdAt": 10, "entries": [entry]}],
            "paused": False,
            "maxItems": 32,
        }

        with patch.object(native, "request", new_callable=AsyncMock) as native_request:
            native_request.return_value = {"state": native_state}
            result = await agent.ext_method("queue/read", {"sessionId": session.id})

        assert result == {
            "queue": native_state["turnQueue"],
            "activeTurnId": "turn-blocked",
            "eventId": 17,
        }
        native_request.assert_awaited_once_with(
            "session/read",
            SessionReadParams(session_id=native_id, history=None, turns=None),
        )
    finally:
        await agent.close()


@pytest.mark.asyncio
async def test_queue_remove_returns_authoritative_queue_view(tmp_path: Path) -> None:
    agent = _create_acp_agent()
    try:
        session = await agent._create_session(tmp_path, NewSessionIntent())
        native = await session.app_server._ensure_attached()
        native_id = session.app_server.session_id
        native_state = session.app_server.state.model_dump(mode="json", by_alias=True)
        native_state["eventId"] = 19
        native_state["session"]["status"] = {
            "type": "running",
            "activeTurnId": "promoted-turn",
        }
        native_state["turnQueue"] = {"items": [], "paused": False, "maxItems": 32}

        with patch.object(native, "request", new_callable=AsyncMock) as request:
            request.side_effect = [{}, {"state": native_state}]
            result = await agent.ext_method(
                "queue/remove", {"sessionId": session.id, "queueItemId": "queue-1"}
            )

        assert result == {
            "queue": native_state["turnQueue"],
            "activeTurnId": "promoted-turn",
            "eventId": 19,
        }
        assert [call_args.args[0] for call_args in request.await_args_list] == [
            "session/turn/queue/remove",
            "session/read",
        ]
        assert request.await_args_list[0].args[1].session_id == native_id
    finally:
        await agent.close()


@pytest.mark.asyncio
async def test_queue_rejects_sender_metadata_and_surfaces_stale_steer(
    tmp_path: Path,
) -> None:
    agent = _create_acp_agent()
    try:
        session = await agent._create_session(tmp_path, NewSessionIntent())
        native = await session.app_server._ensure_attached()
        with patch.object(native, "request", new_callable=AsyncMock) as native_request:
            with pytest.raises(InvalidRequestError):
                await agent.ext_method(
                    "queue/enqueue",
                    {
                        "sessionId": session.id,
                        "entries": [
                            {
                                "role": "user",
                                "entryId": "user-1",
                                "content": [{"type": "text", "text": "hello"}],
                            }
                        ],
                        "idempotencyKey": "queue-validation-test",
                        "sender": {"sessionId": "peer-session"},
                    },
                )
            native_request.assert_not_awaited()
            native_request.side_effect = AppServerResponseError(
                ProtocolError(
                    code=ProtocolErrorCode.STALE_TURN, message="No matching active turn"
                )
            )
            with pytest.raises(RequestError) as exc_info:
                await agent.ext_method(
                    "queue/steer",
                    {
                        "sessionId": session.id,
                        "queueItemId": "queue-1",
                        "expectedTurnId": "turn-old",
                    },
                )

        assert exc_info.value.code == -32602
        assert exc_info.value.data == {"code": "stale_turn"}
        native_request.assert_awaited_once()
        assert native_request.await_args is not None
        method, params = native_request.await_args.args[:2]
        assert method == "session/turn/queue/steer"
        assert params == TurnQueueSteerParams(
            session_id=session.app_server.session_id,
            queue_item_id="queue-1",
            expected_turn_id="turn-old",
        )
    finally:
        await agent.close()


@pytest.mark.asyncio
async def test_queue_prepare_and_edit_save_retry_preserve_prepared_entries(
    tmp_path: Path,
) -> None:
    agent = _create_acp_agent()
    try:
        session = await agent._create_session(
            tmp_path, NewSessionIntent(), acp_session_id="acp-alias"
        )
        native = await session.app_server._ensure_attached()
        display = {
            "version": "1",
            "host": "test",
            "content": [{"type": "text", "text": "display"}],
        }
        context = await agent.ext_method(
            "queue/prepare",
            {
                "sessionId": session.id,
                "role": "context",
                "entryId": "context-1",
                "prompt": [{"type": "text", "text": "context"}],
                "annotations": {"vibe.userDisplayContent": display},
            },
        )
        user = await agent.ext_method(
            "queue/prepare",
            {
                "sessionId": session.id,
                "entryId": "user-1",
                "prompt": [
                    {"type": "text", "text": "describe this"},
                    {
                        "type": "image",
                        "data": base64.b64encode(b"png-bytes").decode("ascii"),
                        "mimeType": "image/png",
                    },
                ],
            },
        )
        entries = [context["entry"], user["entry"]]
        assert context["entry"]["annotations"] == {"vibe.userDisplayContent": display}
        image = user["entry"]["content"][1]
        assert image["type"] == "image"
        assert image["uri"].startswith("data:image/png;base64,")
        params = {
            "sessionId": session.id,
            "queueItemId": "queue-1",
            "editId": "12345678-1234-5678-1234-567812345678",
            "entries": entries,
            "idempotencyKey": "save-1",
        }
        expected = TurnQueueEditSaveParams.model_validate(
            {**params, "sessionId": session.app_server.session_id}, by_alias=True
        )
        with patch.object(native, "request", new_callable=AsyncMock) as native_request:
            native_request.return_value = {"queueItemId": "queue-1"}
            for _ in range(2):
                assert (await agent.ext_method("queue/edit/save", params))["item"][
                    "entries"
                ] == entries
        assert (
            native_request.await_args_list
            == [call("session/turn/queue/edit/save", expected)] * 2
        )
    finally:
        await agent.close()


@pytest.mark.asyncio
async def test_queue_events_require_opt_in_and_include_queued_completion(
    tmp_path: Path,
) -> None:
    agent = _create_acp_agent()
    try:
        session = await agent._create_session(tmp_path, NewSessionIntent())
        turn = PublicTurn(
            id="turn-1",
            session_id=session.app_server.session_id,
            status=PublicTurnStatus.IN_PROGRESS,
            input_entry_id="entry-1",
            started_at=1,
            queue_item_id="queue-1",
        )
        completed = turn.model_copy(
            update={"status": PublicTurnStatus.COMPLETED, "completed_at": 2}
        )
        client = agent.client
        assert isinstance(client, FakeClient)
        await agent._forward_event(session, TurnStarted(turn))
        await agent._forward_event(session, TurnCompleted(completed))
        assert client.ext_notifications == []

        agent.client_capabilities = ClientCapabilities(
            field_meta={"queueUpdates": True}
        )
        await agent._forward_event(session, TurnQueueUpdated(PublicTurnQueue()))
        await agent._forward_event(session, TurnCompleted(completed))
        assert client.ext_notifications == [
            ("queue/updated", {"sessionId": session.id}),
            (
                "queue/updated",
                {
                    "sessionId": session.id,
                    "queueItemId": "queue-1",
                    "turnId": "turn-1",
                    "status": "completed",
                    "entryId": "entry-1",
                },
            ),
        ]
    finally:
        await agent.close()


@pytest.mark.asyncio
async def test_prompt_uses_the_foreground_turn_after_refresh_with_a_newer_turn(
    tmp_path: Path,
) -> None:
    """Use the streamed foreground completion after refresh adds a newer turn."""
    agent = _create_acp_agent()
    try:
        with patch.object(agent, "_warm_up", new_callable=AsyncMock):
            session = await agent._create_session(tmp_path, NewSessionIntent())
        app = session.app_server
        native = await app._ensure_attached()
        foreground = PublicTurn(
            id="foreground",
            session_id=app.session_id,
            status=PublicTurnStatus.IN_PROGRESS,
            started_at=1,
        )
        completed = foreground.model_copy(
            update={
                "status": PublicTurnStatus.COMPLETED,
                "completed_at": 2,
                "stop_reason": PublicTurnStopReason.LENGTH,
            }
        )
        newer = PublicTurn(
            id="newer-queued",
            session_id=app.session_id,
            status=PublicTurnStatus.COMPLETED,
            started_at=3,
            completed_at=4,
            queue_item_id="queue-1",
        )

        native_request = native.request

        async def request(method: str, params: Any, **kwargs: Any) -> dict[str, Any]:
            if method == "turn/start":
                await app._publish_event(TurnCompleted(completed))
                return {"turn": foreground.model_dump(mode="json", by_alias=True)}
            return await native_request(method, params, **kwargs)

        async def refresh() -> None:
            app.state.turns = [completed, newer]

        with (
            patch.object(native, "request", side_effect=request),
            patch.object(app.resources.runtime, "refresh", side_effect=refresh),
        ):
            response = await agent.prompt(
                session.id, [TextContentBlock(type="text", text="hello")]
            )

        assert response.stop_reason == "max_tokens"
    finally:
        await agent.close()


def _foreground_promotion_turns(
    session_id: str,
) -> tuple[PublicTurn, PublicTurn, PublicTurn]:
    foreground = PublicTurn(
        id="foreground",
        session_id=session_id,
        status=PublicTurnStatus.IN_PROGRESS,
        started_at=1,
    )
    completed = foreground.model_copy(
        update={"status": PublicTurnStatus.COMPLETED, "completed_at": 2}
    )
    promoted = PublicTurn(
        id="promoted",
        session_id=session_id,
        status=PublicTurnStatus.IN_PROGRESS,
        started_at=3,
        queue_item_id="queue-1",
    )
    return foreground, completed, promoted


@pytest.mark.asyncio
async def test_cancel_during_foreground_refresh_does_not_interrupt_promotion(
    tmp_path: Path,
) -> None:
    """Cancellation while a prompt settles never targets its promoted successor."""
    agent = _create_acp_agent()
    try:
        with patch.object(agent, "_warm_up", new_callable=AsyncMock):
            session = await agent._create_session(tmp_path, NewSessionIntent())
        app = session.app_server
        native = await app._ensure_attached()
        foreground, completed, promoted = _foreground_promotion_turns(app.session_id)
        native_request = native.request
        interrupt_requests: list[Any] = []

        async def request(method: str, params: Any, **kwargs: Any) -> dict[str, Any]:
            if method == "turn/start":
                await app._publish_event(TurnCompleted(completed))
                return {"turn": foreground.model_dump(mode="json", by_alias=True)}
            if method == "turn/interrupt":
                interrupt_requests.append(params)
                return {"accepted": True, "lastEventId": 1}
            return await native_request(method, params, **kwargs)

        async def refresh() -> None:
            app.state.turns = [completed, promoted]
            await agent.cancel(session.id)
            assert interrupt_requests == []

        async def should_show(*, pending_user_messages: int = 0) -> bool:
            del pending_user_messages
            await agent.cancel(session.id)
            assert interrupt_requests == []
            return False

        with (
            patch.object(native, "request", side_effect=request),
            patch.object(app.resources.runtime, "refresh", side_effect=refresh),
            patch.object(
                app.resources.feedback, "should_show", side_effect=should_show
            ),
        ):
            async with asyncio.timeout(2):
                response = await agent.prompt(
                    session.id, [TextContentBlock(type="text", text="hello")]
                )
            assert response.stop_reason == "end_turn"

            await agent.cancel(session.id)
            assert [request.expected_turn_id for request in interrupt_requests] == [
                "promoted"
            ]
    finally:
        await agent.close()


@pytest.mark.asyncio
async def test_foreground_snapshot_precedes_promoted_queue_notification(
    tmp_path: Path,
) -> None:
    """A promoted queue update cannot overtake a foreground snapshot reset."""
    agent = _create_acp_agent()
    prompt_task: asyncio.Task[Any] | None = None
    release_old_send = asyncio.Event()
    release_refresh = asyncio.Event()
    try:
        with patch.object(agent, "_warm_up", new_callable=AsyncMock):
            session = await agent._create_session(tmp_path, NewSessionIntent())
        agent.client_capabilities = ClientCapabilities(
            field_meta={"queueUpdates": True}
        )
        app = session.app_server
        native = await app._ensure_attached()
        client = agent.client
        assert isinstance(client, FakeClient)

        foreground, completed, promoted = _foreground_promotion_turns(app.session_id)
        old_send_entered = asyncio.Event()
        refresh_entered = asyncio.Event()
        promoted_sent = asyncio.Event()
        notifications: list[tuple[str, dict[str, Any]]] = []

        async def ext_notification(method: str, params: dict[str, Any]) -> None:
            notifications.append((method, params))
            if method == "queue/updated" and "queueItemId" not in params:
                old_send_entered.set()
                await release_old_send.wait()
            if method == "queue/updated" and params.get("queueItemId") == "queue-1":
                promoted_sent.set()

        native_request = native.request

        async def request(method: str, params: Any, **kwargs: Any) -> dict[str, Any]:
            if method == "turn/start":
                return {"turn": foreground.model_dump(mode="json", by_alias=True)}
            return await native_request(method, params, **kwargs)

        async def refresh() -> None:
            refresh_entered.set()
            await release_refresh.wait()

        with (
            patch.object(client, "ext_notification", side_effect=ext_notification),
            patch.object(native, "request", side_effect=request),
            patch.object(app.resources.runtime, "refresh", side_effect=refresh),
        ):
            prompt_task = asyncio.create_task(
                agent.prompt(session.id, [TextContentBlock(type="text", text="hello")])
            )
            async with asyncio.timeout(2):
                while app._consumed_turn_id != foreground.id:
                    await asyncio.sleep(0)

            await app._publish_event(TurnQueueUpdated(app.turn_queue))
            await asyncio.wait_for(old_send_entered.wait(), timeout=2)
            await app._publish_event(SessionSnapshot(app.state))
            await app._publish_event(TurnCompleted(completed))
            await app._publish_event(TurnStarted(promoted))
            await asyncio.sleep(0)
            release_old_send.set()

            await asyncio.wait_for(refresh_entered.wait(), timeout=2)
            await asyncio.wait_for(promoted_sent.wait(), timeout=2)
            queue_notifications = [
                params for method, params in notifications if method == "queue/updated"
            ]
            assert queue_notifications[:3] == [
                {"sessionId": session.id},
                {"sessionId": session.id, "reset": True},
                {
                    "sessionId": session.id,
                    "queueItemId": "queue-1",
                    "turnId": "promoted",
                    "status": "in_progress",
                },
            ]

            release_refresh.set()
            response = await asyncio.wait_for(prompt_task, timeout=2)
            assert response.stop_reason == "end_turn"
    finally:
        release_old_send.set()
        release_refresh.set()
        if prompt_task is not None and not prompt_task.done():
            prompt_task.cancel()
            with suppress(asyncio.CancelledError):
                await prompt_task
        await agent.close()


@pytest.mark.asyncio
async def test_early_completed_turn_does_not_strand_promoted_events(
    tmp_path: Path,
) -> None:
    """A turn can finish before the app-server start response is consumed."""
    agent = _create_acp_agent()
    prompt_task: asyncio.Task[Any] | None = None
    release_promoted = asyncio.Event()
    try:
        session = await agent._create_session(tmp_path, NewSessionIntent())
        agent.client_capabilities = ClientCapabilities(
            field_meta={"queueUpdates": True}
        )
        app = session.app_server
        native = await app._ensure_attached()
        client = agent.client
        assert isinstance(client, FakeClient)
        foreground, completed, promoted = _foreground_promotion_turns(app.session_id)
        promoted_seen = asyncio.Event()
        native_request = native.request

        async def ext_notification(method: str, params: dict[str, Any]) -> None:
            if (
                method == "queue/updated"
                and params.get("queueItemId") == promoted.queue_item_id
            ):
                promoted_seen.set()
                await release_promoted.wait()

        async def request(method: str, params: Any, **kwargs: Any) -> dict[str, Any]:
            if method != "turn/start":
                return await native_request(method, params, **kwargs)
            response = {"turn": foreground.model_dump(mode="json", by_alias=True)}
            await app._publish_event(TurnCompleted(completed))
            await app._publish_event(TurnStarted(promoted))
            return response

        with (
            patch.object(client, "ext_notification", side_effect=ext_notification),
            patch.object(native, "request", side_effect=request),
            patch.object(app.resources.runtime, "refresh", new=AsyncMock()),
        ):
            prompt_task = asyncio.create_task(
                agent.prompt(session.id, [TextContentBlock(type="text", text="hello")])
            )
            await asyncio.wait_for(promoted_seen.wait(), timeout=2)
            response = await asyncio.wait_for(prompt_task, timeout=2)
            assert response.stop_reason == "end_turn"
    finally:
        release_promoted.set()
        if prompt_task is not None and not prompt_task.done():
            prompt_task.cancel()
            with suppress(asyncio.CancelledError):
                await prompt_task
        await agent.close()


@pytest.mark.asyncio
async def test_retry_notification_reaches_the_wire_underscore_prefixed() -> None:
    """`ext_notification` prefixes extension methods, so callers pass the bare name.

    The VS Code client subscribes to the prefixed `_session/retrying`; passing the
    prefix here too would emit `__session/retrying` and the retry would never
    reach the extension. FakeClient records the call argument, not the wire, so
    only this test covers the gap.
    """
    peer_socket, agent_socket = socket.socketpair()
    peer_reader, peer_writer = await asyncio.open_connection(sock=peer_socket)
    agent_reader, agent_writer = await asyncio.open_connection(sock=agent_socket)
    connection = AgentSideConnection(
        lambda _client: VibeAcpAgent(), agent_writer, agent_reader, listening=False
    )
    try:
        await connection.ext_notification(
            RETRYING_EXT_METHOD,
            {
                "sessionId": "session-1",
                "category": "rate_limited",
                "detail": "HTTP 429",
            },
        )
        line = await asyncio.wait_for(peer_reader.readline(), timeout=5)

        assert json.loads(line)["method"] == "_session/retrying"
    finally:
        agent_writer.close()
        peer_writer.close()


def test_acp_runtime_adapter_has_no_direct_core_dependency() -> None:
    root = Path(__file__).parents[2] / "vibe" / "acp"
    runtime_files = [
        root / "agent.py",
        root / "session.py",
        root / "session_updates.py",
    ]
    contents = "\n".join(path.read_text(encoding="utf-8") for path in runtime_files)

    assert "AgentLoop" not in contents
    assert ".agent_loop" not in contents
    assert "vibe.acp.tools" not in contents
