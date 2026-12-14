from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from vibe.acp.exceptions import InvalidRequestError, NotImplementedMethodError
from vibe.acp.session_updates import replay_history_entry
from vibe.app_server.events import (
    AppServerEvent,
    ChildSessionUpdated,
    SessionCompacted,
    SessionContextCleared,
    SessionSnapshot,
)
from vibe.app_server.models import PublicHistoryEntry
from vibe.app_server.protocol import AppServerResponseError, ProtocolErrorCode
from vibe.app_server.session import AppServerSession

if TYPE_CHECKING:
    from vibe.acp.session import AcpSession


class SubagentsHistoryRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    session_id: str = Field(alias="sessionId", min_length=1)
    child_session_id: str = Field(alias="childSessionId", min_length=1)
    before: str | None = Field(default=None, min_length=1)
    limit: int = Field(default=20, ge=1, le=500, strict=True)


def project_history_page(
    entries: list[PublicHistoryEntry], next_cursor: str | None
) -> dict[str, object]:
    return {
        "items": [
            {
                "entryId": entry.id,
                "updates": [
                    update.model_dump(mode="json", by_alias=True, exclude_none=True)
                    for update in replay_history_entry(entry)
                ],
            }
            for entry in entries
        ],
        "nextCursor": next_cursor,
    }


def _require_child(app: AppServerSession, child_session_id: str) -> None:
    if not any(child.id == child_session_id for child in app.state.child_sessions):
        raise InvalidRequestError(
            f"Child session is not attached to parent: {child_session_id}"
        )


async def read_child_history(
    app: AppServerSession, request: SubagentsHistoryRequest
) -> dict[str, object]:
    _require_child(app, request.child_session_id)
    try:
        if request.before is None:
            state = await app.read_state_snapshot(
                session_id=request.child_session_id, history_limit=request.limit
            )
            entries = state.history or []
            next_cursor = state.history_before_cursor
            if len(entries) > request.limit:
                # A native entry can expand into multiple public entries.
                entries = entries[-request.limit :]
                next_cursor = entries[0].id
        else:
            page = await app.resources.sessions.list_history(
                session_id=request.child_session_id,
                before=request.before,
                limit=request.limit,
            )
            entries = page.items
            next_cursor = page.next_cursor
    except AppServerResponseError as exc:
        if exc.error.code in {
            ProtocolErrorCode.NOT_FOUND,
            ProtocolErrorCode.INVALID_PARAMS,
        }:
            raise InvalidRequestError(exc.error.message) from exc
        if exc.error.code in {
            ProtocolErrorCode.NOT_IMPLEMENTED,
            ProtocolErrorCode.METHOD_NOT_FOUND,
        }:
            raise NotImplementedMethodError("subagents/history") from exc
        raise
    _require_child(app, request.child_session_id)
    return project_history_page(entries, next_cursor)


def update_notification_payload(
    session: AcpSession, event: AppServerEvent
) -> dict[str, object] | None:
    if isinstance(event, ChildSessionUpdated):
        # Prompt and unsolicited event queues are independent, so stale child
        # updates can arrive after the state projection has moved on.
        if event.child_session not in session.app_server.state.child_sessions:
            return None
        return {
            "sessionId": session.id,
            "child": event.child_session.model_dump(mode="json", by_alias=True),
        }
    if isinstance(event, SessionSnapshot | SessionContextCleared | SessionCompacted):
        return {"sessionId": session.id, "reset": True}
    return None
