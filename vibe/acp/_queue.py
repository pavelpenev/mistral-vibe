from __future__ import annotations

from typing import Any, Literal, Self
from uuid import UUID

from acp import RequestError
from acp.helpers import ContentBlock as AcpContentBlock
from pydantic import BaseModel, Field, ValidationError, model_validator

from vibe.acp.content import project_prompt
from vibe.acp.exceptions import (
    INVALID_PARAMS,
    InvalidRequestError,
    NotImplementedMethodError,
)
from vibe.app_server._model import ProtocolModel
from vibe.app_server._turn_input import session_content_blocks
from vibe.app_server.models import (
    BlockedSessionStatus,
    MessageAnnotations,
    PublicSessionState,
    RunningSessionStatus,
    TurnContextInputEntry,
    TurnInputEntry,
    TurnUserInputEntry,
    validate_turn_input_entries,
)
from vibe.app_server.protocol import (
    AppServerResponseError,
    ProtocolErrorCode,
    TurnQueueEditAbandonParams,
    TurnQueueEditCancelParams,
    TurnQueueEditStartParams,
    TurnQueueRemoveParams,
    TurnQueueSteerParams,
)
from vibe.app_server.session import AppServerSession

QUEUE_METHODS: tuple[str, ...] = (
    "read",
    "prepare",
    "enqueue",
    "replace",
    "remove",
    "edit/start",
    "edit/save",
    "edit/cancel",
    "edit/abandon",
    "steer",
    "resume",
)


class _Request(ProtocolModel):
    session_id: str = Field(min_length=1)


class _PrepareRequest(_Request):
    prompt: list[AcpContentBlock]
    role: Literal["context", "user"] = "user"
    entry_id: str | None = None
    annotations: MessageAnnotations = Field(default_factory=MessageAnnotations)


class _WriteParams(_Request):
    entries: list[TurnInputEntry] = Field(min_length=1)
    idempotency_key: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_entries(self) -> Self:
        validate_turn_input_entries(self.entries)
        return self


class _ReplaceParams(_WriteParams):
    queue_item_id: str = Field(min_length=1)


class _SaveParams(_ReplaceParams):
    edit_id: UUID


def _request[RequestT: BaseModel](model: type[RequestT], params: dict) -> RequestT:
    try:
        payload = {key: value for key, value in params.items() if key != "_meta"}
        return model.model_validate(payload, by_alias=True, by_name=False)
    except ValidationError as exc:
        detail = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors(include_input=False)
        )
        raise InvalidRequestError(f"Invalid ACP queue request: {detail}") from exc


def _dump(value: BaseModel) -> dict[str, Any]:
    return value.model_dump(mode="json", by_alias=True)


async def _prepare(app: AppServerSession, params: dict) -> dict[str, Any]:
    request = _request(_PrepareRequest, params)
    projected = project_prompt(request.prompt)
    prepared = await app.resources.workspace.prepare_prompt(
        projected.text, title_content=projected.title_content
    )
    content = session_content_blocks(
        prepared.prompt_text, [*prepared.images, *projected.images], projected.resources
    )
    entry_type = (
        TurnContextInputEntry if request.role == "context" else TurnUserInputEntry
    )
    entry = entry_type(
        entry_id=request.entry_id, content=content, annotations=request.annotations
    )
    return {"entry": _dump(entry)}


async def _read(app: AppServerSession) -> dict[str, Any]:
    state: PublicSessionState = await app.read_state_snapshot()
    status = state.session.status
    active = (
        status.active_turn_id
        if isinstance(status, RunningSessionStatus | BlockedSessionStatus)
        else None
    )
    return {
        "queue": _dump(state.turn_queue),
        "activeTurnId": active,
        "eventId": state.event_id,
    }


async def _mutation(method: str, app: AppServerSession, params: dict) -> dict[str, Any]:
    if method == "enqueue":
        model = _WriteParams
    elif method == "replace":
        model = _ReplaceParams
    else:
        model = _SaveParams
    request = _request(model, params)
    item = await app.write_queued_entries(
        request.entries,
        idempotency_key=request.idempotency_key,
        queue_item_id=(
            request.queue_item_id if isinstance(request, _ReplaceParams) else None
        ),
        edit_id=request.edit_id if isinstance(request, _SaveParams) else None,
    )
    return {"item": _dump(item)}


async def _edit(method: str, app: AppServerSession, params: dict) -> dict[str, Any]:
    model = TurnQueueEditStartParams
    if method == "edit/cancel":
        model = TurnQueueEditCancelParams
    elif method == "edit/abandon":
        model = TurnQueueEditAbandonParams
    request = _request(model, params)
    if method == "edit/start":
        response = await app.start_queued_turn_edit(
            request.queue_item_id, request.edit_id
        )
        return {"queueItemId": response.queue_item_id}
    if method == "edit/cancel":
        await app.cancel_queued_turn_edit(request.queue_item_id, request.edit_id)
    else:
        await app.abandon_queued_turn_edit(request.queue_item_id, request.edit_id)
    return {}


async def _steer(app: AppServerSession, params: dict) -> dict[str, Any]:
    request = _request(TurnQueueSteerParams, params)
    response = await app.steer_queued_turn(
        request.queue_item_id, request.expected_turn_id
    )
    return {"queueItemId": response.queue_item_id, "turnId": response.turn_id}


def _has_queue_item_error_data(error: AppServerResponseError) -> bool:
    return isinstance(error.error.data, dict) and "queueItemId" in error.error.data


async def handle_queue_request(
    method: str, app: AppServerSession, params: dict
) -> dict[str, Any]:
    if method not in QUEUE_METHODS:
        raise NotImplementedMethodError(f"queue/{method}")
    try:
        if method == "read":
            _request(_Request, params)
            result = await _read(app)
        elif method == "prepare":
            result = await _prepare(app, params)
        elif method == "resume":
            _request(_Request, params)
            await app.resume_turn_queue()
            result = await _read(app)
        elif method in {"enqueue", "replace", "edit/save"}:
            result = await _mutation(method, app, params)
        elif method == "remove":
            request = _request(TurnQueueRemoveParams, params)
            await app.discard_queued_turn(request.queue_item_id)
            result = await _read(app)
        elif method in {"edit/start", "edit/cancel", "edit/abandon"}:
            result = await _edit(method, app, params)
        else:
            result = await _steer(app, params)
    except AppServerResponseError as exc:
        if exc.error.code is ProtocolErrorCode.NOT_FOUND and (
            method in {"read", "prepare", "resume"}
            or not _has_queue_item_error_data(exc)
        ):
            raise
        if exc.error.code is ProtocolErrorCode.NOT_FOUND and method == "replace":
            result = {"item": None}
        elif exc.error.code in {
            ProtocolErrorCode.METHOD_NOT_FOUND,
            ProtocolErrorCode.NOT_IMPLEMENTED,
        }:
            raise NotImplementedMethodError(f"queue/{method}") from exc
        elif exc.error.code in {
            ProtocolErrorCode.NOT_FOUND,
            ProtocolErrorCode.CONFLICT,
            ProtocolErrorCode.NOT_STEERABLE,
            ProtocolErrorCode.STALE_TURN,
            ProtocolErrorCode.INVALID_PARAMS,
        }:
            raise RequestError(
                INVALID_PARAMS, exc.error.message, {"code": exc.error.code.value}
            ) from exc
        else:
            raise

    return result


__all__ = ["QUEUE_METHODS", "handle_queue_request"]
