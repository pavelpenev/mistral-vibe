from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, patch

from acp.schema import ClientCapabilities
import pytest

from tests.acp.conftest import _create_acp_agent
from tests.stubs.fake_client import FakeClient
from vibe.acp.exceptions import InvalidRequestError
from vibe.app_server.events import ChildSessionUpdated, SessionSnapshot
from vibe.app_server.local import NewSessionIntent
from vibe.app_server.models import (
    CommittedGenerationOutcome,
    IdleSessionStatus,
    PublicChildSession,
    PublicEntryGenerationStatus,
    PublicHistoryEntry,
    PublicMessageEntry,
    RunningSessionStatus,
    TextContentBlock,
)
from vibe.app_server.protocol import SessionHistoryListResponse


def _child(session_id: str, name: str) -> PublicChildSession:
    return PublicChildSession(
        id=session_id,
        name=name,
        agent_type="worker",
        status=IdleSessionStatus(),
        created_at=1,
        updated_at=2,
    )


def _entry(session_id: str, entry_id: str, text: str) -> PublicMessageEntry:
    return PublicMessageEntry(
        id=entry_id,
        session_id=session_id,
        created_at=1,
        updated_at=2,
        generation_status=PublicEntryGenerationStatus.COMPLETED,
        role="assistant",
        content=[TextContentBlock(text=text)],
        outcome=CommittedGenerationOutcome(),
    )


@pytest.mark.asyncio
async def test_subagent_list_and_history_are_scoped_and_paginated(
    tmp_path: Path,
) -> None:
    agent = _create_acp_agent()
    try:
        session = await agent._create_session(
            tmp_path, NewSessionIntent(), acp_session_id="acp-parent"
        )
        children = [_child("child-a", "research"), _child("child-b", "review")]
        session.app_server.state.child_sessions = children
        history: list[PublicHistoryEntry] = [
            _entry("child-a", "old", "oldest"),
            _entry("child-a", "new", "newest"),
        ]
        newer_history = [_entry("child-a", "newer", "newest now")]
        tail_state = session.app_server.state.model_copy(
            update={"history": history, "history_before_cursor": " opaque-next "}
        )
        reread_state = session.app_server.state.model_copy(
            update={"history": newer_history, "history_before_cursor": None}
        )
        with (
            patch.object(
                session.app_server,
                "read_state_snapshot",
                new_callable=AsyncMock,
                side_effect=[tail_state, reread_state],
            ) as read_session,
            patch.object(
                session.app_server.resources.sessions,
                "list_history",
                new_callable=AsyncMock,
                return_value=SessionHistoryListResponse(
                    items=[history[0]], next_cursor=None
                ),
            ) as list_history,
        ):
            assert await agent.ext_method(
                "subagents/list", {"sessionId": session.id}
            ) == {
                "children": [
                    child.model_dump(mode="json", by_alias=True) for child in children
                ]
            }

            result = await agent.ext_method(
                "subagents/history",
                {"sessionId": session.id, "childSessionId": "child-a", "limit": 2},
            )
            assert [item["entryId"] for item in result["items"]] == ["old", "new"]
            assert (
                result["items"][0]["updates"][0]["sessionUpdate"]
                == "agent_message_chunk"
            )
            assert result["items"][0]["updates"][0]["content"]["text"] == "oldest"
            assert result["nextCursor"] == " opaque-next "
            read_session.assert_awaited_once_with(session_id="child-a", history_limit=2)
            list_history.assert_not_awaited()

            older = await agent.ext_method(
                "subagents/history",
                {
                    "sessionId": session.id,
                    "childSessionId": "child-a",
                    "before": result["nextCursor"],
                    "limit": 1,
                },
            )
            assert older["nextCursor"] is None
            list_history.assert_awaited_once_with(
                session_id="child-a", before=" opaque-next ", limit=1
            )

            # A later default read is a fresh bounded tail, not a cached page.
            reread = await agent.ext_method(
                "subagents/history",
                {"sessionId": session.id, "childSessionId": "child-a"},
            )
            assert [item["entryId"] for item in reread["items"]] == ["newer"]
            read_session.assert_awaited_with(session_id="child-a", history_limit=20)

            with pytest.raises(InvalidRequestError):
                await agent.ext_method(
                    "subagents/history",
                    {"sessionId": session.id, "childSessionId": "foreign"},
                )
            assert read_session.await_count == 2
            assert list_history.await_count == 1

            session.app_server.state.child_sessions = children[:1]

            async def remove_child_then_return(
                **_kwargs: object,
            ) -> SessionHistoryListResponse:
                session.app_server.state.child_sessions = []
                return SessionHistoryListResponse(items=[history[0]])

            list_history.side_effect = remove_child_then_return
            with pytest.raises(InvalidRequestError):
                await agent.ext_method(
                    "subagents/history",
                    {
                        "sessionId": session.id,
                        "childSessionId": "child-a",
                        "before": result["nextCursor"],
                    },
                )
            assert list_history.await_count == 2
    finally:
        await agent.close()


@pytest.mark.asyncio
async def test_subagent_history_bounded_read_projects_overflow_cursor(
    tmp_path: Path,
) -> None:
    agent = _create_acp_agent()
    try:
        session = await agent._create_session(tmp_path, NewSessionIntent())
        session.app_server.state.child_sessions = [_child("child-a", "research")]
        history = [
            _entry("child-a", "old", "oldest"),
            _entry("child-a", "middle", "middle"),
            _entry("child-a", "new", "newest"),
        ]
        state = session.app_server.state.model_copy(
            update={"history": history, "history_before_cursor": None}
        )
        with patch.object(
            session.app_server,
            "read_state_snapshot",
            new_callable=AsyncMock,
            return_value=state,
        ) as read_session:
            result = await agent.ext_method(
                "subagents/history",
                {"sessionId": session.id, "childSessionId": "child-a", "limit": 2},
            )

        assert [item["entryId"] for item in result["items"]] == ["middle", "new"]
        assert result["nextCursor"] == "middle"
        read_session.assert_awaited_once_with(session_id="child-a", history_limit=2)
    finally:
        await agent.close()


@pytest.mark.asyncio
async def test_subagent_notifications_require_opt_in_and_reset_on_snapshot(
    tmp_path: Path,
) -> None:
    agent = _create_acp_agent()
    try:
        session = await agent._create_session(tmp_path, NewSessionIntent())
        client = agent.client
        assert isinstance(client, FakeClient)
        child = _child("child-a", "research")
        session.app_server.state.child_sessions = [child]
        await agent._forward_event(session, ChildSessionUpdated(child))
        assert client.ext_notifications == []

        agent.client_capabilities = ClientCapabilities(
            field_meta={"subagentUpdates": True}
        )
        await agent._forward_event(session, ChildSessionUpdated(child))
        assert client.ext_notifications == [
            (
                "subagents/updated",
                {
                    "sessionId": session.id,
                    "child": child.model_dump(mode="json", by_alias=True),
                },
            )
        ]
        delayed_running = child.model_copy(
            update={"status": RunningSessionStatus(active_turn_id="turn-1")}
        )
        await agent._forward_event(session, ChildSessionUpdated(delayed_running))
        assert len(client.ext_notifications) == 1
        await agent._forward_event(session, SessionSnapshot(session.app_server.state))
        assert client.ext_notifications[-1] == (
            "subagents/updated",
            {"sessionId": session.id, "reset": True},
        )
    finally:
        await agent.close()
