from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

from acp.schema import TextContentBlock, Usage
import pytest

from tests.stubs.fake_client import FakeClient
from vibe.acp.agent import VibeAcpAgent
from vibe.acp.session import AcpSession
from vibe.app_server.events import AppServerEvent
from vibe.app_server.models import AgentStatsSnapshot
from vibe.app_server.session import AppServerSession


def _stats(prompt: int, completion: int, cached: int) -> AgentStatsSnapshot:
    return AgentStatsSnapshot(
        session_prompt_tokens=prompt,
        session_completion_tokens=completion,
        session_cached_tokens=cached,
    )


def _agent_with_session(
    before: AgentStatsSnapshot, after: AgentStatsSnapshot
) -> tuple[VibeAcpAgent, AcpSession]:
    app_server = MagicMock(spec=AppServerSession)
    app_server.resources = MagicMock()
    app_server.resources.runtime.stats = before
    app_server.resources.feedback.should_show = AsyncMock(return_value=False)
    app_server.state.turns = []

    async def act(*_args: Any, **_kwargs: Any) -> AsyncIterator[AppServerEvent]:
        app_server.resources.runtime.stats = after
        return
        yield

    app_server.act = act
    session = AcpSession(
        session_id="session",
        app_server=cast(AppServerSession, app_server),
        cwd=Path.cwd(),
        commands=MagicMock(),
    )
    agent = VibeAcpAgent()
    agent.client = FakeClient()
    agent.sessions[session.id] = session
    cast(Any, agent)._command_controller.execute = AsyncMock(return_value=None)
    cast(Any, agent)._record_skill_command = MagicMock()
    cast(Any, agent)._prepare_turn_input = AsyncMock(return_value=MagicMock())
    return agent, session


@pytest.mark.asyncio
async def test_prompt_response_reports_this_turns_usage_not_session_totals() -> None:
    agent, session = _agent_with_session(
        before=_stats(prompt=1000, completion=200, cached=400),
        after=_stats(prompt=1300, completion=250, cached=500),
    )
    app_server = cast(Any, session.app_server)

    async def update_stats_during_feedback(*_args: Any, **_kwargs: Any) -> bool:
        app_server.resources.runtime.stats = _stats(
            prompt=5000, completion=900, cached=1200
        )
        return False

    app_server.resources.feedback.should_show.side_effect = update_stats_during_feedback

    response = await agent.prompt(
        session.id, [TextContentBlock(type="text", text="hello")]
    )

    assert response.stop_reason == "end_turn"
    assert response.usage == Usage(
        input_tokens=300, output_tokens=50, total_tokens=350, cached_read_tokens=100
    )
