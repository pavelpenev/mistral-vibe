from __future__ import annotations

from collections.abc import Awaitable, Callable
import json
from pathlib import Path
from typing import Any, Literal

import pytest

from vibe.app_server._goal_cost import GoalSpend, ModelSpend
from vibe.app_server._goal_engine import TurnEnd, TurnOrigin, TurnOutcome
from vibe.app_server._goal_notices import GoalNotice
from vibe.app_server._goal_store import GoalStoreError
from vibe.app_server._unified_goal import (
    GoalTurnClock,
    UnifiedSessionGoal,
    goal_turn_outcome,
    turn_wrote_text,
)
from vibe.app_server.models import (
    DiscardedGenerationOutcome,
    GenerationOutcome,
    GoalBudget,
    GoalNoticeDetail,
    GoalStatus,
    GoalStatusReason,
    JsonPatchOperation,
    PublicEntryGenerationStatus,
    PublicError,
    PublicMessageEntry,
    PublicTurn,
    PublicTurnStatus,
    TextContentBlock,
)


class _FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def test_the_clock_counts_tokens_from_the_turn_start() -> None:
    # Prepare
    clock = GoalTurnClock(_FakeClock())
    clock.start("t-1", tokens=1_000)

    # Do
    tokens, _time_ms = clock.progress("t-1", tokens=1_250)

    # Assert
    assert tokens == 250


def test_the_clock_excludes_time_waiting_for_the_user() -> None:
    # Prepare
    now = _FakeClock()
    clock = GoalTurnClock(now)
    clock.start("t-1", tokens=0)

    # Do: 2 s of work, 30 s waiting on an approval, 3 s of work.
    now.now += 2
    clock.observe_callbacks(waiting=True)
    now.now += 30
    clock.observe_callbacks(waiting=False)
    now.now += 3
    _tokens, time_ms = clock.progress("t-1", tokens=0)

    # Assert
    assert time_ms == 5_000


def _turn(status: PublicTurnStatus, *, error_code: str | None = None) -> PublicTurn:
    return PublicTurn(
        id="t-1",
        session_id="s-1",
        status=status,
        started_at=0,
        error=PublicError(message="x", code=error_code) if error_code else None,
    )


@pytest.mark.parametrize(
    ("reason", "outcome"),
    [
        ("client interrupt", TurnOutcome.INTERRUPTED_BY_USER),
        ("approval cancel_turn", TurnOutcome.INTERRUPTED_BY_USER),
        ("Interrupted by process restart", TurnOutcome.INTERRUPTED),
        (None, TurnOutcome.INTERRUPTED),
    ],
)
def test_only_a_user_interrupt_counts_as_one(
    reason: str | None, outcome: TurnOutcome
) -> None:
    # Do / Assert
    assert goal_turn_outcome(_turn(PublicTurnStatus.INTERRUPTED), reason) is outcome


def test_a_failed_turn_is_failed() -> None:
    # Do / Assert
    assert (
        goal_turn_outcome(
            _turn(PublicTurnStatus.FAILED, error_code="usage_limit"), None
        )
        is TurnOutcome.FAILED
    )


class _FakeGoalHooks:
    def __init__(self) -> None:
        self.notices: list[GoalNotice] = []
        # The turn each notice was recorded under, in order.
        self.notice_turns: list[str | None] = []
        self.events: list[tuple[str, dict[str, Any]]] = []
        self.on_notice: Callable[[GoalNotice], Awaitable[None]] | None = None
        # Notes sent into the running turn, and how such a send goes.
        self.steered: list[str] = []
        self.running_turn: str | None = None
        self.steer_missed = False
        # Misses the test reports itself, later, as a background send does.
        self.deferred_misses: list[Callable[[], None]] | None = None

    def publish_goal_patch(self, patch: tuple[JsonPatchOperation, ...]) -> None:
        pass

    def publish_notice(self, message: str) -> None:
        pass

    async def tell_model(self, note: str) -> None:
        pass

    def steer_model(
        self, note: str, *, turn_id: str, on_missed: Callable[[], None] | None = None
    ) -> bool:
        if turn_id != self.running_turn:
            return False
        if self.steer_missed:
            if on_missed is not None:
                if self.deferred_misses is not None:
                    self.deferred_misses.append(on_missed)
                else:
                    on_missed()
            return True
        self.steered.append(note)
        return True

    def record_goal_event(self, name: str, properties: dict[str, Any]) -> None:
        self.events.append((name, properties))

    def goal_notice_recorded(self, goal_id: str, event: str) -> bool:
        return any(
            notice.detail.goal_id == goal_id and notice.detail.event == event
            for notice in self.notices
        )

    async def record_goal_notice(self, notice: GoalNotice, turn_id: str | None) -> None:
        self.notices.append(notice)
        self.notice_turns.append(turn_id)
        if self.on_notice is not None:
            await self.on_notice(notice)


_SESSION_ID = "session-1"


def _session_goal(
    session_dir: Path, hooks: _FakeGoalHooks, *, max_agent_resumes: int = 3
) -> UnifiedSessionGoal:
    return UnifiedSessionGoal(
        session_dir,
        hooks=hooks,
        require_session=lambda _session_id: None,
        available=lambda: True,
        max_token_budget=lambda: None,
        max_agent_resumes=lambda: max_agent_resumes,
        cost_budget_available=lambda: True,
        persistent=lambda: True,
    )


async def _set_goal(goal: UnifiedSessionGoal, **params: Any) -> None:
    await goal.controller.dispatch("goal/set", {"sessionId": _SESSION_ID, **params})


def _turn_end(turn_id: str) -> TurnEnd:
    return TurnEnd(
        turn_id=turn_id,
        origin=TurnOrigin.CONTINUATION,
        outcome=TurnOutcome.COMPLETED,
        error_code=None,
        tool_calls=1,
        succeeded_tool_calls=1,
        failed_tool_calls=0,
    )


@pytest.mark.asyncio
async def test_a_goal_set_while_the_complete_notice_is_recorded_is_kept(
    tmp_path: Path,
) -> None:
    """*Prepare*: A goal the model completed in a running turn, and a user who
    sets a new goal while the completion notice is being recorded.
    *Do*: End the turn.
    *Assert*: Only the complete goal is cleared; the new goal stays.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="First")
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    await goal.controller.run_tool(
        "update_goal", {"status": "complete"}, call_id="call-1"
    )

    async def set_next(notice: GoalNotice) -> None:
        if notice.detail.event == "completed":
            await _set_goal(goal, objective="Next", replace=True)

    hooks.on_notice = set_next

    # Do
    await goal.turn_ended(_turn_end("t-1"))

    # Assert
    assert goal.goal is not None
    assert goal.goal.objective == "Next"
    assert goal.goal.status is GoalStatus.ACTIVE


@pytest.mark.asyncio
async def test_a_goal_the_model_pauses_shows_a_paused_notice_after_its_turn(
    tmp_path: Path,
) -> None:
    """*Prepare*: A goal the model pauses in a running turn, as the user asked.
    *Do*: End the turn.
    *Assert*: One "Goal paused" notice is recorded, for that turn, once the
    turn ends.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="First")
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    await goal.controller.run_tool("update_goal", {"status": "paused"}, call_id="c-1")
    before = [notice.detail.event for notice in hooks.notices]

    # Do
    await goal.turn_ended(_turn_end("t-1"))

    # Assert
    assert "paused" not in before
    paused = [notice for notice in hooks.notices if notice.detail.event == "paused"]
    assert [notice.message for notice in paused] == ["Goal paused"]
    assert paused[0].detail.status_reason is GoalStatusReason.MODEL
    assert goal.goal is not None
    assert goal.goal.status is GoalStatus.PAUSED


@pytest.mark.asyncio
async def test_a_turn_left_running_at_close_is_not_counted_again_on_reopen(
    tmp_path: Path,
) -> None:
    """*Prepare*: A session closed while a goal turn that spent 500 tokens ran.
    *Do*: Reopen it twice.
    *Assert*: The goal is paused, charged those tokens once, and keeps no
    running turn.
    """
    # Prepare
    closed = _session_goal(tmp_path, _FakeGoalHooks())
    await closed.restore()
    await _set_goal(closed, objective="Keep going")
    await closed.turn_started("t-1", TurnOrigin.CONTINUATION)
    await closed.turn_progressed("t-1", tokens=500, time_ms=3_000)
    await closed.suspend()

    # Do
    reopened = _session_goal(tmp_path, _FakeGoalHooks())
    await reopened.restore()
    again = _session_goal(tmp_path, _FakeGoalHooks())
    await again.restore()

    # Assert
    live = again.live_goal
    assert live is not None
    assert live.status is GoalStatus.PAUSED
    assert live.tokens_used == 500
    assert live.time_used_seconds == 3
    assert again.store.accounting.turns == {}


@pytest.mark.asyncio
async def test_a_turn_the_reopen_carries_on_is_charged_once_when_it_ends(
    tmp_path: Path,
) -> None:
    """*Prepare*: A session whose process died while a goal turn that spent 500
    tokens ran, reopened with that turn still running.
    *Do*: Let the carried-on turn spend 300 more tokens, then end it.
    *Assert*: The goal comes back paused and is charged the whole turn once,
    800 tokens, when it ends.
    """
    # Prepare
    closed = _session_goal(tmp_path, _FakeGoalHooks())
    await closed.restore()
    await _set_goal(closed, objective="Keep going")
    await closed.turn_started("t-1", TurnOrigin.CONTINUATION)
    await closed.turn_progressed("t-1", tokens=500, time_ms=3_000)
    await closed.suspend()
    reopened = _session_goal(tmp_path, _FakeGoalHooks())
    await reopened.restore(running_turn_id="t-1")

    # Do
    await reopened.turn_progressed("t-1", tokens=800, time_ms=5_000)
    await reopened.turn_ended(_turn_end("t-1"))

    # Assert
    live = reopened.live_goal
    assert live is not None
    assert live.status is GoalStatus.PAUSED
    assert live.tokens_used == 800
    assert live.time_used_seconds == 5
    assert reopened.store.accounting.turns == {}


@pytest.mark.asyncio
async def test_a_goal_completed_then_replaced_in_one_turn_still_shows_complete(
    tmp_path: Path,
) -> None:
    """*Prepare*: A model that completes its goal, then creates a new one, in
    the same turn.
    *Do*: End the turn.
    *Assert*: The transcript records the original goal, its completion, then
    the new goal; the new goal stays.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="First")
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    await goal.controller.run_tool(
        "update_goal", {"status": "complete"}, call_id="call-1"
    )
    await goal.controller.run_tool(
        "create_goal", {"objective": "Second"}, call_id="call-2"
    )

    # Do
    await goal.turn_ended(_turn_end("t-1"))

    # Assert
    assert [notice.detail.event for notice in hooks.notices] == [
        "set",
        "completed",
        "set",
    ]
    assert [notice.detail.objective for notice in hooks.notices] == [
        "First",
        "First",
        "Second",
    ]
    assert goal.goal is not None
    assert goal.goal.objective == "Second"


@pytest.mark.asyncio
async def test_a_goal_the_model_sets_names_its_turn_in_the_notice_detail(
    tmp_path: Path,
) -> None:
    """*Prepare*: No goal, and a running turn.
    *Do*: The model creates a goal from that turn.
    *Assert*: The "Goal set" notice names the turn in its detail, and is still
    recorded without a turn, so the history places it by its time.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()

    # Do
    await goal.controller.run_tool(
        "create_goal", {"objective": "Ship it"}, call_id="call-1", turn_id="t-1"
    )
    await goal.flush_notices()

    # Assert
    assert [notice.detail.event for notice in hooks.notices] == ["set"]
    assert hooks.notices[0].detail.turn_id == "t-1"
    assert hooks.notices[0].detail.model_dump(by_alias=True)["turnId"] == "t-1"
    assert hooks.notice_turns == [None]


@pytest.mark.asyncio
async def test_a_goal_the_user_sets_names_no_turn(tmp_path: Path) -> None:
    """*Prepare*: A session with a running turn.
    *Do*: The user sets a goal.
    *Assert*: Its notice names no turn, in its detail or as its own.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await goal.turn_started("t-1", TurnOrigin.USER)

    # Do
    await _set_goal(goal, objective="Ship it")
    await goal.flush_notices()

    # Assert
    assert [notice.detail.turn_id for notice in hooks.notices] == [None]
    assert hooks.notice_turns == [None]


@pytest.mark.asyncio
async def test_a_replaced_completion_counts_its_turn_before_the_new_goal(
    tmp_path: Path,
) -> None:
    """*Prepare*: A turn that already spent tokens. The model completes the
    goal, spends more, then creates a new goal, and the turn spends still more.
    *Do*: Flush notices before the turn ends, then end the turn.
    *Assert*: Nothing is recorded early. The completion carries the turn's
    final tokens and time and precedes the new goal, which stays.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="First")
    await goal.flush_notices()
    hooks.notices.clear()
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    await goal.turn_progressed("t-1", tokens=100, time_ms=1_000)
    await goal.controller.run_tool(
        "update_goal", {"status": "complete"}, call_id="call-1"
    )
    await goal.turn_progressed("t-1", tokens=250, time_ms=2_000)
    await goal.controller.run_tool(
        "create_goal", {"objective": "Second"}, call_id="call-2"
    )
    await goal.turn_progressed("t-1", tokens=800, time_ms=5_000)
    await goal.flush_notices()

    # Do
    assert hooks.notices == []
    await goal.turn_ended(_turn_end("t-1"))

    # Assert
    assert [notice.detail.event for notice in hooks.notices] == ["completed", "set"]
    completed = hooks.notices[0].detail
    assert completed.tokens_used == 800
    assert completed.time_used_seconds == 5
    assert completed.objective == "First"
    assert hooks.notices[1].detail.objective == "Second"
    assert goal.goal is not None
    assert goal.goal.objective == "Second"


@pytest.mark.asyncio
async def test_a_turn_split_by_a_replacement_charges_each_goal_its_share(
    tmp_path: Path,
) -> None:
    """*Prepare*: A turn that completes its goal after 250 tokens over 2s, then
    creates a new goal the running turn joins, and ends at 800 tokens over 5s.
    *Do*: End the turn.
    *Assert*: The completion counts the 250 tokens and 2s spent before the new
    goal took over; the new goal is charged only the remaining 550 tokens and 3s.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="First")
    await goal.flush_notices()
    hooks.notices.clear()
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    await goal.controller.run_tool(
        "update_goal", {"status": "complete"}, call_id="call-1"
    )
    await goal.turn_progressed("t-1", tokens=250, time_ms=2_000)
    await goal.controller.run_tool(
        "create_goal", {"objective": "Second"}, call_id="call-2"
    )
    await goal.track_turn("t-1", TurnOrigin.CONTINUATION, started=False)
    await goal.turn_progressed("t-1", tokens=800, time_ms=5_000)

    # Do
    await goal.turn_ended(_turn_end("t-1"))

    # Assert
    [completed] = [n.detail for n in hooks.notices if n.detail.event == "completed"]
    assert (completed.tokens_used, completed.time_used_seconds) == (250, 2)
    assert goal.goal is not None
    assert goal.goal.objective == "Second"
    assert (goal.goal.tokens_used, goal.goal.time_used_seconds) == (550, 3)


def _opus(amount: float, tokens: int) -> GoalSpend:
    return GoalSpend(
        models={"Opus": ModelSpend(amount_usd=amount, priced_tokens=tokens)}
    )


@pytest.mark.asyncio
async def test_a_turn_split_by_a_replacement_charges_each_goal_its_cost(
    tmp_path: Path,
) -> None:
    """*Prepare*: A goal already charged $1 by an earlier turn. A turn
    completes it after spending $0.25, then creates a new goal the running
    turn joins, and ends at $0.80.
    *Do*: End the turn.
    *Assert*: The completion notice costs $1.25; the new goal only $0.55.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="First")
    await goal.turn_started("t-0", TurnOrigin.CONTINUATION)
    await goal.turn_progressed("t-0", tokens=100, time_ms=0, spend=_opus(1.0, 100))
    await goal.turn_ended(_turn_end("t-0"))
    await goal.flush_notices()
    hooks.notices.clear()
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    await goal.controller.run_tool(
        "update_goal", {"status": "complete"}, call_id="call-1"
    )
    await goal.turn_progressed("t-1", tokens=25, time_ms=0, spend=_opus(0.25, 25))
    await goal.controller.run_tool(
        "create_goal", {"objective": "Second"}, call_id="call-2"
    )
    await goal.track_turn("t-1", TurnOrigin.CONTINUATION, started=False)
    await goal.turn_progressed("t-1", tokens=80, time_ms=0, spend=_opus(0.8, 80))

    # Do
    await goal.turn_ended(_turn_end("t-1"))

    # Assert
    [completed] = [n.detail for n in hooks.notices if n.detail.event == "completed"]
    assert completed.cost is not None
    assert completed.cost.amount_usd == pytest.approx(1.25)
    assert goal.goal is not None and goal.goal.cost is not None
    assert goal.goal.cost.amount_usd == pytest.approx(0.55)


@pytest.mark.asyncio
async def test_the_cost_budget_stops_the_goal_mid_turn(tmp_path: Path) -> None:
    """*Prepare*: A goal with a $0.50 cost budget and a turn bound to it.
    *Do*: Report the turn at $0.30, then at $0.60, then end it.
    *Assert*: The goal stops at $0.60, not at the turn end, and the notice
    carries the cost and names the budget it reached.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="First", costBudgetUsd=0.5)
    await goal.flush_notices()
    hooks.notices.clear()
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)

    # Do
    await goal.turn_progressed("t-1", tokens=30, time_ms=0, spend=_opus(0.3, 30))
    early = goal.goal
    await goal.turn_progressed("t-1", tokens=60, time_ms=0, spend=_opus(0.6, 60))
    stopped = goal.goal
    await goal.turn_ended(_turn_end("t-1"))

    # Assert
    assert early is not None and early.status is GoalStatus.ACTIVE
    assert stopped is not None and stopped.status is GoalStatus.BUDGET_LIMITED
    [stop] = [n for n in hooks.notices if n.detail.event == "budget_limited"]
    assert stop.message == "Goal stopped: cost budget reached"
    notice = stop.detail
    assert notice.cost_budget_usd == 0.5
    assert notice.cost is not None
    assert notice.cost.amount_usd == pytest.approx(0.6)


@pytest.mark.asyncio
async def test_a_goal_keeps_the_budget_that_stopped_it_mid_turn(tmp_path: Path) -> None:
    """*Prepare*: A goal with a $0.50 cost budget and a 50-token budget.
    *Do*: Report a turn at 30 tokens and $0.60, which stops the goal on its
    cost, then at 60 tokens, past the token budget too, then end it.
    *Assert*: The goal and its stop notice name the cost budget, the one that
    stopped it, not the token budget the turn's end also passed.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="First", costBudgetUsd=0.5, tokenBudget=50)
    await goal.flush_notices()
    hooks.notices.clear()
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)

    # Do
    await goal.turn_progressed("t-1", tokens=30, time_ms=0, spend=_opus(0.6, 30))
    await goal.turn_progressed("t-1", tokens=60, time_ms=0, spend=_opus(0.6, 60))
    await goal.turn_ended(_turn_end("t-1"))

    # Assert
    assert goal.goal is not None
    assert goal.goal.tokens_used == 60
    assert goal.goal.reached_budget is GoalBudget.COST
    [stop] = [n for n in hooks.notices if n.detail.event == "budget_limited"]
    assert stop.message == "Goal stopped: cost budget reached"
    assert stop.detail.reached_budget is GoalBudget.COST


@pytest.mark.asyncio
async def test_a_goal_without_priced_usage_has_no_cost_anywhere(tmp_path: Path) -> None:
    """*Prepare*: A goal turn that only used an unpriced model.
    *Do*: Read the live goal mid-turn, then complete the goal and end the turn.
    *Assert*: Neither the goal nor its notice carries a cost.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="First")
    await goal.flush_notices()
    hooks.notices.clear()
    unpriced = GoalSpend(models={"GLM": ModelSpend(unpriced_tokens=500)})
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    await goal.turn_progressed("t-1", tokens=500, time_ms=0, spend=unpriced)

    # Do
    live = goal.live_goal
    await goal.controller.run_tool(
        "update_goal", {"status": "complete"}, call_id="call-1"
    )
    await goal.turn_ended(_turn_end("t-1"))

    # Assert
    assert live is not None and live.cost is None
    assert "cost" not in live.model_dump(mode="json", by_alias=True)
    assert [notice.detail.cost for notice in hooks.notices] == [None]


@pytest.mark.asyncio
async def test_a_completion_notice_counts_the_turn_once(tmp_path: Path) -> None:
    """*Prepare*: A goal completed in a turn that spent 800 tokens over 5s.
    *Do*: End the turn.
    *Assert*: The completion notice charges that turn once, then the goal
    leaves the session.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="First")
    await goal.flush_notices()
    hooks.notices.clear()
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    await goal.turn_progressed("t-1", tokens=100, time_ms=1_000)
    await goal.controller.run_tool(
        "update_goal", {"status": "complete"}, call_id="call-1"
    )
    await goal.turn_progressed("t-1", tokens=800, time_ms=5_000)

    # Do
    await goal.turn_ended(_turn_end("t-1"))

    # Assert
    assert [notice.detail.event for notice in hooks.notices] == ["completed"]
    completed = hooks.notices[0].detail
    assert completed.tokens_used == 800
    assert completed.time_used_seconds == 5
    assert goal.goal is None


@pytest.mark.asyncio
async def test_a_completed_goal_cleared_at_turn_end_reports_its_deletion(
    tmp_path: Path,
) -> None:
    """*Prepare*: A goal the model completed in a turn.
    *Do*: End the turn.
    *Assert*: The goal's clear is reported once, as an engine deletion of a
    complete goal.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="First")
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    await goal.controller.run_tool(
        "update_goal", {"status": "complete"}, call_id="call-1"
    )
    hooks.events.clear()

    # Do
    await goal.turn_ended(_turn_end("t-1"))

    # Assert
    deleted = [props for name, props in hooks.events if name == "vibe.goal.deleted"]
    assert len(deleted) == 1
    assert deleted[0]["source"] == "engine"
    assert deleted[0]["status"] == "complete"
    assert goal.goal is None


@pytest.mark.asyncio
async def test_a_rewind_past_the_goal_clears_it_as_a_rewind(tmp_path: Path) -> None:
    """*Prepare*: A goal, and a rewind point before it and one after it.
    *Do*: Forget the goal set since the later point, then since the earlier one.
    *Assert*: The later point keeps the goal; the earlier one clears it, reported
    as a deletion made by a rewind, not by the user.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="First")
    created = goal.goal
    assert created is not None
    hooks.events.clear()

    # Do
    await goal.forget_set_since(created.created_at + 1)
    kept = goal.goal
    await goal.forget_set_since(created.created_at)

    # Assert
    assert kept == created
    assert goal.goal is None
    deleted = [props for name, props in hooks.events if name == "vibe.goal.deleted"]
    assert [props["source"] for props in deleted] == ["rewind"]


@pytest.mark.asyncio
async def test_a_note_the_model_could_not_receive_waits_for_the_next_try(
    tmp_path: Path,
) -> None:
    """*Prepare*: A user pause the model must hear about, and a first delivery
    that fails (a turn started meanwhile).
    *Do*: Flush the notes twice.
    *Assert*: Nothing is delivered by the failed try; the retry delivers the
    note, once.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    told: list[str] = []
    fail = True

    async def tell_model(note: str) -> None:
        if fail:
            raise RuntimeError("a turn is running")
        told.append(note)

    hooks.tell_model = tell_model  # type: ignore[method-assign]
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Keep going")

    # Do
    await goal.flush_notes()
    failed_try = list(told)
    fail = False
    await goal.flush_notes()
    await goal.flush_notes()

    # Assert
    assert failed_try == []
    assert len(told) == 1
    assert "Keep going" in told[0]


@pytest.mark.asyncio
async def test_a_resumed_model_created_goal_does_not_take_over_a_running_turn(
    tmp_path: Path,
) -> None:
    """*Prepare*: A goal the model created in a turn that then ended, paused by
    the user, and a new turn already running when the user resumes it.
    *Do*: Observe the running turn again after the resume.
    *Assert*: The running turn stays unbound: only the creating turn joins.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await goal.controller.run_tool(
        "create_goal", {"objective": "Write a.txt"}, call_id="call-1"
    )
    await goal.track_turn("t-1", TurnOrigin.USER, started=False)
    await goal.turn_ended(_turn_end("t-1"))
    await _set_goal(goal, status="paused")
    await goal.track_turn("t-2", TurnOrigin.USER, started=True)
    await _set_goal(goal, status="active")

    # Do
    await goal.track_turn("t-2", TurnOrigin.USER, started=False)

    # Assert
    assert not goal.bound("t-2")


@pytest.mark.asyncio
async def test_a_replaced_completion_keeps_its_own_leftover_time(
    tmp_path: Path,
) -> None:
    """*Prepare*: A goal with 200 ms carried from an earlier turn, completed
    after 500 ms of a turn that then creates a new goal; the new goal's share
    of that turn leaves it 900 ms over a whole second.
    *Do*: End the turn.
    *Assert*: The completion counts the old goal's own 200 + 500 ms (no whole
    second), not the new goal's 900 ms leftover.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="First")
    await goal.turn_started("t-0", TurnOrigin.CONTINUATION)
    await goal.turn_progressed("t-0", tokens=10, time_ms=200)
    await goal.turn_ended(_turn_end("t-0"))
    await goal.flush_notices()
    hooks.notices.clear()
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    await goal.turn_progressed("t-1", tokens=20, time_ms=500)
    await goal.controller.run_tool(
        "update_goal", {"status": "complete"}, call_id="call-1"
    )
    await goal.controller.run_tool(
        "create_goal", {"objective": "Second"}, call_id="call-2"
    )
    await goal.track_turn("t-1", TurnOrigin.CONTINUATION, started=False)
    await goal.turn_progressed("t-1", tokens=40, time_ms=1_400)

    # Do
    await goal.turn_ended(_turn_end("t-1"))

    # Assert
    [completed] = [n.detail for n in hooks.notices if n.detail.event == "completed"]
    assert completed.time_used_seconds == 0
    assert goal.store.accounting.time_remainder_ms == 900


@pytest.mark.asyncio
async def test_a_goal_completed_in_a_turn_the_session_never_ended_is_finished_on_reopen(
    tmp_path: Path,
) -> None:
    """*Prepare*: A goal the model completed in a turn, then the session closed
    before that turn ended.
    *Do*: Reopen the session.
    *Assert*: The completion is recorded and the goal is cleared.
    """
    # Prepare
    closed = _session_goal(tmp_path, _FakeGoalHooks())
    await closed.restore()
    await _set_goal(closed, objective="Ship it")
    await closed.turn_started("t-1", TurnOrigin.CONTINUATION)
    await closed.controller.run_tool(
        "update_goal", {"status": "complete"}, call_id="call-1"
    )

    # Do
    hooks = _FakeGoalHooks()
    reopened = _session_goal(tmp_path, hooks)
    await reopened.restore()

    # Assert
    assert [n.detail.event for n in hooks.notices] == ["completed"]
    assert hooks.notices[0].detail.objective == "Ship it"
    assert reopened.goal is None
    assert [
        (name, props["source"], props["status"]) for name, props in hooks.events
    ] == [("vibe.goal.deleted", "engine", "complete")]


@pytest.mark.asyncio
async def test_a_notice_that_failed_to_record_is_kept_for_the_next_flush(
    tmp_path: Path,
) -> None:
    """*Prepare*: A goal set while recording notices fails.
    *Do*: Flush, then flush again once recording works.
    *Assert*: The "Goal set" notice is recorded once, on the second flush.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    fail = True
    recorded: list[str] = []

    async def record_goal_notice(notice: GoalNotice, turn_id: str | None) -> None:
        if fail:
            raise OSError("disk full")
        recorded.append(notice.detail.event)

    hooks.record_goal_notice = record_goal_notice  # type: ignore[method-assign]
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Keep going")

    # Do
    await goal.flush_notices()
    failed_flush = list(recorded)
    fail = False
    await goal.flush_notices()
    await goal.flush_notices()

    # Assert
    assert failed_flush == []
    assert recorded == ["set"]


@pytest.mark.asyncio
async def test_a_completion_already_recorded_is_not_repeated_on_reopen(
    tmp_path: Path,
) -> None:
    """*Prepare*: A goal completed in a turn the session never ended, whose
    completion notice was already recorded before the clear could land.
    *Do*: Reopen the session.
    *Assert*: The goal is cleared without a second completion notice.
    """
    # Prepare
    closed = _session_goal(tmp_path, _FakeGoalHooks())
    await closed.restore()
    await _set_goal(closed, objective="Ship it")
    await closed.turn_started("t-1", TurnOrigin.CONTINUATION)
    await closed.controller.run_tool(
        "update_goal", {"status": "complete"}, call_id="call-1"
    )
    hooks = _FakeGoalHooks()
    reopened = _session_goal(tmp_path, hooks)
    await reopened.store.restore()
    stored = reopened.store.goal
    assert stored is not None
    hooks.notices.append(
        GoalNotice(
            message="Goal complete: Ship it",
            detail=GoalNoticeDetail(
                event="completed", goal_id=stored.goal_id, status=stored.status
            ),
        )
    )

    # Do
    await reopened.restore()

    # Assert
    assert [n.detail.event for n in hooks.notices] == ["completed"]
    assert reopened.goal is None


@pytest.mark.asyncio
async def test_running_turn_counts_are_written_only_when_the_turn_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """*Prepare*: An active goal with a bound continuation turn.
    *Do*: Report the turn's usage many times, as streamed chunks do, then end it.
    *Assert*: ``goal.json`` is not rewritten while the turn runs, the live goal
    still shows the running counts, and the end of the turn writes them.
    """
    # Prepare
    import vibe.app_server._goal_store as goal_store_module

    writes: list[str] = []
    original = goal_store_module.atomic_replace

    async def counting_replace(path: Path, content: str, **kwargs: Any) -> None:
        writes.append(content)
        await original(path, content, **kwargs)

    monkeypatch.setattr(goal_store_module, "atomic_replace", counting_replace)
    goal = _session_goal(tmp_path, _FakeGoalHooks())
    await goal.restore()
    await _set_goal(goal, objective="Keep going")
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    writes.clear()

    # Do
    for chunk in range(1, 21):
        await goal.turn_progressed("t-1", tokens=chunk * 10, time_ms=chunk * 75)
    live = goal.live_goal
    writes_while_running = len(writes)
    await goal.turn_ended(_turn_end("t-1"))

    # Assert
    assert writes_while_running == 0
    assert live is not None
    assert live.tokens_used == 200
    assert len(writes) == 1
    reopened = _session_goal(tmp_path, _FakeGoalHooks())
    await reopened.restore()
    assert reopened.goal is not None
    assert reopened.goal.tokens_used == 200


@pytest.mark.asyncio
async def test_closing_mid_turn_writes_the_running_counts(tmp_path: Path) -> None:
    """*Prepare*: A goal turn whose usage is only in memory.
    *Do*: Close the session (suspend), then reopen it.
    *Assert*: The reopened goal is charged what the turn had spent.
    """
    # Prepare
    goal = _session_goal(tmp_path, _FakeGoalHooks())
    await goal.restore()
    await _set_goal(goal, objective="Keep going")
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    await goal.turn_progressed("t-1", tokens=300, time_ms=2_000)

    # Do
    await goal.suspend()
    reopened = _session_goal(tmp_path, _FakeGoalHooks())
    await reopened.restore()

    # Assert
    assert reopened.goal is not None
    assert reopened.goal.tokens_used == 300


@pytest.mark.asyncio
async def test_two_concurrent_flushes_record_each_notice_once(tmp_path: Path) -> None:
    """*Prepare*: Pending notices whose recording yields, as a file write does.
    *Do*: Flush from two callers at once, as a turn end (event stream) and a
    continuation (loop task) do.
    *Assert*: Nothing raises, and each notice is recorded once, in order.
    """
    import asyncio

    # Prepare
    hooks = _FakeGoalHooks()

    async def slow(_notice: GoalNotice) -> None:
        await asyncio.sleep(0.01)

    hooks.on_notice = slow
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Keep going")

    # Do: one notice pending, then two.
    await asyncio.gather(goal.flush_notices(), goal.flush_notices())
    await _set_goal(goal, status="paused")
    await _set_goal(goal, status="active")
    await asyncio.gather(goal.flush_notices(), goal.flush_notices())

    # Assert
    assert [notice.detail.event for notice in hooks.notices] == [
        "set",
        "paused",
        "resumed",
    ]


@pytest.mark.asyncio
async def test_a_continuation_started_after_a_stop_records_no_notice(
    tmp_path: Path,
) -> None:
    """*Prepare*: A goal blocked by a failed turn.
    *Do*: Report a continuation that started anyway.
    *Assert*: It is not bound, and no "Working on the goal" notice is recorded.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Keep going")
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    await goal.turn_ended(
        TurnEnd(
            turn_id="t-1",
            origin=TurnOrigin.CONTINUATION,
            outcome=TurnOutcome.FAILED,
            error_code="backend_error",
            tool_calls=0,
            succeeded_tool_calls=0,
            failed_tool_calls=0,
        )
    )
    assert goal.goal is not None
    assert goal.goal.status is GoalStatus.BLOCKED
    hooks.notices.clear()

    # Do
    await goal.continuation_started("t-2", notice_id="goal-continuation-2")

    # Assert
    assert not goal.bound("t-2")
    assert hooks.notices == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("retryable", "advice"), [(True, "/goal resume"), (False, "/rewind")]
)
async def test_a_goal_blocked_by_a_failed_turn_says_why_and_what_to_do(
    tmp_path: Path, retryable: bool, advice: str
) -> None:
    """*Prepare*: A goal turn that fails with a long provider error.
    *Do*: End the turn.
    *Assert*: The blocked notice quotes the error, bounded, and suggests what
    to do: resume when the error may pass, rewind otherwise.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Keep going")
    await goal.flush_notices()
    hooks.notices.clear()
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    error = "image dimensions exceed max allowed size: 3000 pixels " + "x" * 2_000

    # Do
    await goal.turn_ended(
        TurnEnd(
            turn_id="t-1",
            origin=TurnOrigin.CONTINUATION,
            outcome=TurnOutcome.FAILED,
            error_code="backend_error",
            tool_calls=0,
            succeeded_tool_calls=0,
            failed_tool_calls=0,
            error_message=error,
            error_retryable=retryable,
        )
    )

    # Assert
    [notice] = hooks.notices
    assert notice.detail.event == "blocked"
    assert notice.message.startswith("Goal blocked: the turn failed: image dimensions")
    assert advice in notice.message
    assert notice.detail.error is not None
    assert len(notice.detail.error) <= 300
    assert "Keep going" not in notice.message


def _empty_turn_end(turn_id: str) -> TurnEnd:
    return TurnEnd(
        turn_id=turn_id,
        origin=TurnOrigin.CONTINUATION,
        outcome=TurnOutcome.COMPLETED,
        error_code=None,
        tool_calls=0,
        succeeded_tool_calls=0,
        failed_tool_calls=0,
    )


@pytest.mark.asyncio
async def test_a_goal_blocked_by_empty_continuations_says_why_and_how_to_resume(
    tmp_path: Path,
) -> None:
    """*Prepare*: An active goal.
    *Do*: End three continuations in a row that neither answer nor call a tool.
    *Assert*: One "Goal blocked" notice names the empty turns and the resume
    command, and carries that reason as its error, which clients show.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Keep going")
    await goal.flush_notices()
    hooks.notices.clear()

    # Do
    for index in range(3):
        await goal.turn_started(f"t-{index}", TurnOrigin.CONTINUATION)
        await goal.turn_ended(_empty_turn_end(f"t-{index}"))

    # Assert
    [notice] = [notice for notice in hooks.notices if notice.detail.event == "blocked"]
    assert notice.message == (
        "Goal blocked: the last 3 automatic turns ended without an answer or a "
        "tool call. Run /goal resume to continue, or let the goal resume itself "
        "within its self-resume allowance."
    )
    assert notice.detail.status_reason is GoalStatusReason.NO_PROGRESS
    assert notice.detail.error == (
        "the last 3 automatic turns ended without an answer or a tool call. "
        "Run /goal resume to continue, or let the goal resume itself within its "
        "self-resume allowance."
    )


@pytest.mark.asyncio
async def test_a_goal_the_model_blocks_says_so_and_how_to_resume(
    tmp_path: Path,
) -> None:
    """*Prepare*: A goal the model marks blocked in a running turn.
    *Do*: End the turn.
    *Assert*: The "Goal blocked" notice says the agent blocked it, and how to
    resume.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Keep going")
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    await goal.controller.run_tool("update_goal", {"status": "blocked"}, call_id="c-1")

    # Do
    await goal.turn_ended(_turn_end("t-1"))

    # Assert
    [notice] = [notice for notice in hooks.notices if notice.detail.event == "blocked"]
    assert notice.message == (
        "Goal blocked: the agent marked it blocked. Run /goal resume to continue, "
        "or let the goal resume itself within its self-resume allowance."
    )
    assert notice.detail.status_reason is GoalStatusReason.MODEL
    assert notice.detail.error is not None


@pytest.mark.asyncio
async def test_a_goal_the_model_resumes_names_its_turn_in_the_notice_detail(
    tmp_path: Path,
) -> None:
    """*Prepare*: A goal the model blocked in a turn that has since ended.
    *Do*: The model resumes it from a later turn.
    *Assert*: Exactly one "Goal resumed" notice is recorded, naming that turn
    in its detail, and still recorded without a turn of its own.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Keep going")
    await goal.flush_notices()
    hooks.notices.clear()
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    await goal.controller.run_tool(
        "update_goal", {"status": "blocked"}, call_id="c-1", turn_id="t-1"
    )
    await goal.turn_ended(_turn_end("t-1"))
    hooks.notices.clear()
    hooks.notice_turns.clear()

    # Do
    await goal.controller.run_tool(
        "update_goal", {"status": "active"}, call_id="c-2", turn_id="t-2"
    )
    await goal.flush_notices()

    # Assert
    assert [notice.detail.event for notice in hooks.notices] == ["resumed"]
    [notice] = hooks.notices
    assert notice.message == "Goal resumed"
    assert notice.detail.turn_id == "t-2"
    assert hooks.notice_turns == [None]
    assert goal.goal is not None
    assert goal.goal.status is GoalStatus.ACTIVE


@pytest.mark.asyncio
async def test_a_goal_the_model_blocks_then_resumes_in_one_turn(tmp_path: Path) -> None:
    """*Prepare*: A running turn whose model marks its goal blocked and then
    resumes it itself before the turn ends.
    *Do*: End the turn.
    *Assert*: The transcript records the block and the resume in order: one
    "Goal blocked" notice, then one "Goal resumed" notice naming the turn.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Keep going")
    await goal.flush_notices()
    hooks.notices.clear()
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    await goal.controller.run_tool(
        "update_goal", {"status": "blocked"}, call_id="c-1", turn_id="t-1"
    )

    # Do
    await goal.controller.run_tool(
        "update_goal", {"status": "active"}, call_id="c-2", turn_id="t-1"
    )
    await goal.turn_ended(_turn_end("t-1"))

    # Assert
    assert [notice.detail.event for notice in hooks.notices] == ["blocked", "resumed"]
    blocked, resumed = hooks.notices
    assert blocked.message == (
        "Goal blocked: the agent marked it blocked. Run /goal resume to continue, "
        "or let the goal resume itself within its self-resume allowance."
    )
    assert resumed.message == "Goal resumed"
    assert resumed.detail.turn_id == "t-1"
    assert goal.goal is not None
    assert goal.goal.status is GoalStatus.ACTIVE


@pytest.mark.asyncio
async def test_a_user_resume_notice_names_no_turn(tmp_path: Path) -> None:
    """*Prepare*: A goal the user pauses, outside any turn.
    *Do*: The user resumes it.
    *Assert*: The "Goal resumed" notice is unchanged: no turn named, in its
    detail or as its own.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Keep going")
    await goal.flush_notices()
    hooks.notices.clear()
    hooks.notice_turns.clear()
    await _set_goal(goal, status="paused")

    # Do
    await _set_goal(goal, status="active")
    await goal.flush_notices()

    # Assert
    assert [notice.detail.event for notice in hooks.notices] == ["paused", "resumed"]
    [resumed] = [notice for notice in hooks.notices if notice.detail.event == "resumed"]
    assert resumed.message == "Goal resumed"
    assert resumed.detail.turn_id is None
    assert hooks.notice_turns == [None, None]


@pytest.mark.asyncio
async def test_a_retried_model_resume_records_one_notice(tmp_path: Path) -> None:
    """*Prepare*: A goal the model blocked in a turn that has since ended, and
    a model resume whose tool call is retried with the same call id.
    *Do*: Retry the resume call, then flush.
    *Assert*: Still exactly one "Goal resumed" notice: the retry is answered
    from its receipt and changes nothing again.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Keep going")
    await goal.flush_notices()
    hooks.notices.clear()
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    await goal.controller.run_tool(
        "update_goal", {"status": "blocked"}, call_id="c-1", turn_id="t-1"
    )
    await goal.turn_ended(_turn_end("t-1"))
    hooks.notices.clear()
    hooks.notice_turns.clear()
    await goal.controller.run_tool(
        "update_goal", {"status": "active"}, call_id="c-2", turn_id="t-2"
    )
    await goal.flush_notices()

    # Do
    await goal.controller.run_tool(
        "update_goal", {"status": "active"}, call_id="c-2", turn_id="t-2"
    )
    await goal.flush_notices()

    # Assert
    assert [notice.detail.event for notice in hooks.notices] == ["resumed"]
    assert goal.store.accounting.agent_resumes_used == 1


@pytest.mark.asyncio
async def test_a_model_block_enqueues_a_revisit_request(tmp_path: Path) -> None:
    """*Prepare*: An active goal with a running turn.
    *Do*: The model marks the goal blocked.
    *Assert*: One revisit request is queued for the blocked (goal,
    revision), carrying the model reason.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Keep going")
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)

    # Do
    await goal.controller.run_tool("update_goal", {"status": "blocked"}, call_id="c-1")

    # Assert
    assert goal.goal is not None
    assert goal.goal.status is GoalStatus.BLOCKED
    assert goal.pending_revisit() == (
        goal.goal.goal_id,
        goal.goal.revision,
        GoalStatusReason.MODEL,
    )


@pytest.mark.asyncio
async def test_a_model_pause_enqueues_a_revisit_request(tmp_path: Path) -> None:
    """*Prepare*: An active goal with a running turn.
    *Do*: The model marks the goal paused.
    *Assert*: One revisit request is queued for the paused (goal,
    revision), carrying the model reason: a model pause earns the same
    reconsideration as a block.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Keep going")
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)

    # Do
    await goal.controller.run_tool("update_goal", {"status": "paused"}, call_id="c-1")

    # Assert
    assert goal.goal is not None
    assert goal.goal.status is GoalStatus.PAUSED
    assert goal.goal.status_reason is GoalStatusReason.MODEL
    assert goal.pending_revisit() == (
        goal.goal.goal_id,
        goal.goal.revision,
        GoalStatusReason.MODEL,
    )


@pytest.mark.asyncio
async def test_a_user_pause_never_enqueues_a_revisit(tmp_path: Path) -> None:
    """*Prepare*: An active goal with a running turn.
    *Do*: The user pauses the goal.
    *Assert*: No revisit request is queued: a pause the user asked for is
    explicit user control, never a revisit invitation.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Keep going")
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)

    # Do
    await _set_goal(goal, status="paused")

    # Assert
    assert goal.goal is not None
    assert goal.goal.status is GoalStatus.PAUSED
    assert goal.goal.status_reason is GoalStatusReason.USER
    assert goal.pending_revisit() is None


@pytest.mark.asyncio
async def test_the_revisit_gate_itself_rejects_a_user_pause(tmp_path: Path) -> None:
    """*Prepare*: A goal the user paused.
    *Do*: Call the enqueue gate directly with the user-paused goal.
    *Assert*: Nothing is queued: the gate itself rejects a user pause,
    so no future call path can invite a revisit over explicit user
    control.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Keep going")
    await _set_goal(goal, status="paused")
    assert goal.goal is not None
    assert goal.goal.status_reason is GoalStatusReason.USER

    # Do
    goal._enqueue_revisit(None, goal.goal)

    # Assert
    assert goal.pending_revisit() is None


@pytest.mark.asyncio
async def test_a_zero_resume_allowance_never_enqueues_a_revisit_on_pause(
    tmp_path: Path,
) -> None:
    """*Prepare*: A goal whose self-resume allowance is off (max 0).
    *Do*: The model marks the goal paused.
    *Assert*: No revisit request is queued: a doomed invitation is never
    queued when the allowance is off.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks, max_agent_resumes=0)
    await goal.restore()
    await _set_goal(goal, objective="Keep going")
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)

    # Do
    await goal.controller.run_tool("update_goal", {"status": "paused"}, call_id="c-1")

    # Assert
    assert goal.goal is not None
    assert goal.goal.status is GoalStatus.PAUSED
    assert goal.pending_revisit() is None


@pytest.mark.asyncio
async def test_a_spent_resume_allowance_does_not_enqueue_a_revisit_on_pause(
    tmp_path: Path,
) -> None:
    """*Prepare*: A goal with a one-resume allowance, already spent by a
    model resume; the first pause's request was claimed.
    *Do*: The model pauses the goal again.
    *Assert*: No new revisit request is queued: the allowance gate at
    enqueue keeps a doomed invitation from being queued.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks, max_agent_resumes=1)
    await goal.restore()
    await _set_goal(goal, objective="Keep going")
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    await goal.controller.run_tool("update_goal", {"status": "paused"}, call_id="c-1")
    assert goal.goal is not None
    assert await goal.claim_revisit(goal.goal.goal_id, goal.goal.revision)
    await goal.controller.run_tool(
        "update_goal", {"status": "active"}, call_id="c-2", turn_id="t-1"
    )
    assert goal.store.accounting.agent_resumes_used == 1

    # Do
    await goal.controller.run_tool(
        "update_goal", {"status": "paused"}, call_id="c-3", turn_id="t-1"
    )

    # Assert
    assert goal.goal is not None
    assert goal.goal.status is GoalStatus.PAUSED
    assert goal.pending_revisit() is None


@pytest.mark.asyncio
async def test_a_pause_resume_repause_enqueues_the_new_revision(tmp_path: Path) -> None:
    """*Prepare*: A goal whose first pause's revisit was claimed, then
    resumed by the model (spending one allowance).
    *Do*: The model pauses the goal again — a new revision.
    *Assert*: A new revisit request is queued for the new (goal,
    revision): the per-revision dedupe does not suppress a new
    transition.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Keep going")
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    await goal.controller.run_tool("update_goal", {"status": "paused"}, call_id="c-1")
    assert goal.goal is not None
    first_revision = goal.goal.revision
    assert await goal.claim_revisit(goal.goal.goal_id, first_revision)
    await goal.controller.run_tool(
        "update_goal", {"status": "active"}, call_id="c-2", turn_id="t-1"
    )

    # Do
    await goal.controller.run_tool(
        "update_goal", {"status": "paused"}, call_id="c-3", turn_id="t-1"
    )

    # Assert
    assert goal.goal is not None
    assert goal.goal.status is GoalStatus.PAUSED
    assert goal.goal.revision != first_revision
    assert goal.pending_revisit() == (
        goal.goal.goal_id,
        goal.goal.revision,
        GoalStatusReason.MODEL,
    )


@pytest.mark.asyncio
async def test_an_engine_streak_block_enqueues_a_revisit_request(
    tmp_path: Path,
) -> None:
    """*Prepare*: An active goal.
    *Do*: End three continuations in a row that neither answer nor call a
    tool.
    *Assert*: The streak block queues one revisit request for the blocked
    (goal, revision), carrying the no_progress reason.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Keep going")

    # Do
    for index in range(3):
        await goal.turn_started(f"t-{index}", TurnOrigin.CONTINUATION)
        await goal.turn_ended(_empty_turn_end(f"t-{index}"))

    # Assert
    assert goal.goal is not None
    assert goal.goal.status is GoalStatus.BLOCKED
    assert goal.pending_revisit() == (
        goal.goal.goal_id,
        goal.goal.revision,
        GoalStatusReason.NO_PROGRESS,
    )


@pytest.mark.asyncio
async def test_a_turn_failed_block_does_not_enqueue_a_revisit(tmp_path: Path) -> None:
    """*Prepare*: An active goal with a running turn.
    *Do*: End the turn in failure, which blocks the goal with the
    turn_failed reason.
    *Assert*: No revisit request is queued: the reason filter excludes
    turn_failed blocks.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Keep going")
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)

    # Do
    await goal.turn_ended(
        TurnEnd(
            turn_id="t-1",
            origin=TurnOrigin.CONTINUATION,
            outcome=TurnOutcome.FAILED,
            error_code="backend_error",
            tool_calls=0,
            succeeded_tool_calls=0,
            failed_tool_calls=0,
            error_message="boom",
        )
    )

    # Assert
    assert goal.goal is not None
    assert goal.goal.status is GoalStatus.BLOCKED
    assert goal.goal.status_reason is GoalStatusReason.TURN_FAILED
    assert goal.pending_revisit() is None


@pytest.mark.asyncio
async def test_a_zero_resume_allowance_never_enqueues_a_revisit(tmp_path: Path) -> None:
    """*Prepare*: A goal whose self-resume allowance is off (max 0).
    *Do*: The model marks the goal blocked.
    *Assert*: No revisit request is queued: a doomed invitation is never
    queued when the allowance is off.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks, max_agent_resumes=0)
    await goal.restore()
    await _set_goal(goal, objective="Keep going")
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)

    # Do
    await goal.controller.run_tool("update_goal", {"status": "blocked"}, call_id="c-1")

    # Assert
    assert goal.goal is not None
    assert goal.goal.status is GoalStatus.BLOCKED
    assert goal.pending_revisit() is None


@pytest.mark.asyncio
async def test_a_spent_resume_allowance_does_not_enqueue_a_revisit(
    tmp_path: Path,
) -> None:
    """*Prepare*: A goal with a one-resume allowance, already spent by a
    model resume; the first block's request was claimed.
    *Do*: The model marks the goal blocked again.
    *Assert*: No new revisit request is queued: the allowance gate at
    enqueue keeps a doomed invitation from being queued.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks, max_agent_resumes=1)
    await goal.restore()
    await _set_goal(goal, objective="Keep going")
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    await goal.controller.run_tool("update_goal", {"status": "blocked"}, call_id="c-1")
    assert goal.goal is not None
    assert await goal.claim_revisit(goal.goal.goal_id, goal.goal.revision)
    await goal.controller.run_tool(
        "update_goal", {"status": "active"}, call_id="c-2", turn_id="t-1"
    )
    assert goal.store.accounting.agent_resumes_used == 1

    # Do
    await goal.controller.run_tool(
        "update_goal", {"status": "blocked"}, call_id="c-3", turn_id="t-1"
    )

    # Assert
    assert goal.goal is not None
    assert goal.goal.status is GoalStatus.BLOCKED
    assert goal.pending_revisit() is None


@pytest.mark.asyncio
async def test_claim_revisit_marks_the_revision_for_one_caller(tmp_path: Path) -> None:
    """*Prepare*: A queued revisit request.
    *Do*: Claim it twice, and claim a different revision.
    *Assert*: The first claim wins and consumes the request; every later
    caller loses, and the revision stays marked so the same block cannot
    be revisited again in this process.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Keep going")
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    await goal.controller.run_tool("update_goal", {"status": "blocked"}, call_id="c-1")
    assert goal.goal is not None
    goal_id, revision = goal.goal.goal_id, goal.goal.revision

    # Do / Assert
    assert await goal.claim_revisit(goal_id, revision)
    assert goal.pending_revisit() is None
    assert not await goal.claim_revisit(goal_id, revision)
    assert not await goal.claim_revisit(goal_id, revision + 1)


@pytest.mark.asyncio
async def test_a_block_persisting_across_its_turn_does_not_reenqueue(
    tmp_path: Path,
) -> None:
    """*Prepare*: A goal the model blocked in a running turn, whose revisit
    request was claimed.
    *Do*: End the turn: the charge lands on the still-blocked goal at the
    same (goal, revision) — no new transition.
    *Assert*: No new revisit request is queued: the claimed revision stays
    marked and the persisting block enqueues nothing.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Keep going")
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    await goal.controller.run_tool("update_goal", {"status": "blocked"}, call_id="c-1")
    assert goal.goal is not None
    assert await goal.claim_revisit(goal.goal.goal_id, goal.goal.revision)

    # Do
    await goal.turn_ended(_turn_end("t-1"))

    # Assert
    assert goal.goal is not None
    assert goal.goal.status is GoalStatus.BLOCKED
    assert goal.pending_revisit() is None


@pytest.mark.asyncio
async def test_a_resume_then_reblock_enqueues_the_new_revision(tmp_path: Path) -> None:
    """*Prepare*: A goal whose first block's revisit was claimed, then
    resumed by the model (spending one allowance).
    *Do*: The model blocks the goal again — a new revision.
    *Assert*: A new revisit request is queued for the new (goal,
    revision): the per-revision dedupe does not suppress a new
    transition.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Keep going")
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    await goal.controller.run_tool("update_goal", {"status": "blocked"}, call_id="c-1")
    assert goal.goal is not None
    first_revision = goal.goal.revision
    assert await goal.claim_revisit(goal.goal.goal_id, first_revision)
    await goal.controller.run_tool(
        "update_goal", {"status": "active"}, call_id="c-2", turn_id="t-1"
    )

    # Do
    await goal.controller.run_tool(
        "update_goal", {"status": "blocked"}, call_id="c-3", turn_id="t-1"
    )

    # Assert
    assert goal.goal is not None
    assert goal.goal.status is GoalStatus.BLOCKED
    assert goal.goal.revision != first_revision
    assert goal.pending_revisit() == (
        goal.goal.goal_id,
        goal.goal.revision,
        GoalStatusReason.MODEL,
    )


@pytest.mark.asyncio
async def test_a_restored_session_has_no_pending_revisit(tmp_path: Path) -> None:
    """*Prepare*: A session whose goal was blocked, queuing a revisit
    request, then closed and reopened in a new host over the same store.
    *Do*: Restore the reopened session.
    *Assert*: No revisit request is pending: revisit state is in-memory
    only, and pre-restart blocks do not re-trigger.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Keep going")
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    await goal.controller.run_tool("update_goal", {"status": "blocked"}, call_id="c-1")
    assert goal.pending_revisit() is not None

    # Do
    reopened = _session_goal(tmp_path, _FakeGoalHooks())
    await reopened.restore()

    # Assert
    assert reopened.goal is not None
    assert reopened.goal.status is GoalStatus.BLOCKED
    assert reopened.pending_revisit() is None


@pytest.mark.asyncio
async def test_a_resume_during_the_revisit_turn_binds_it_and_charges_its_work(
    tmp_path: Path,
) -> None:
    """*Prepare*: A goal the model blocked with a token budget, and its
    revisit turn started unbound (``bind_turn`` requires ACTIVE).
    *Do*: The model self-resumes inside the revisit turn; the running turn
    is observed again, reports usage past the budget, and ends.
    *Assert*: Once the goal is ACTIVE again the turn binds: its post-resume
    work stops the goal at its budget mid-turn and is charged at end_turn.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Keep going", tokenBudget=100)
    goal_id = goal.goal.goal_id if goal.goal is not None else ""
    assert goal_id
    await goal.controller.run_tool(
        "update_goal", {"status": "blocked"}, call_id="c-block", turn_id="t-1"
    )
    # The revisit turn starts unbound while the goal is blocked.
    await goal.track_turn("t-revisit", TurnOrigin.CONTINUATION, started=True)
    assert not goal.bound("t-revisit")
    goal.note_revisit_turn("t-revisit", goal_id)
    hooks.running_turn = "t-revisit"

    # Do: the model self-resumes inside the revisit turn
    await goal.controller.run_tool(
        "update_goal", {"status": "active"}, call_id="c-resume", turn_id="t-revisit"
    )
    assert goal.goal is not None and goal.goal.status is GoalStatus.ACTIVE
    # The running turn is observed again: it binds now that the goal is active.
    await goal.track_turn("t-revisit", TurnOrigin.CONTINUATION, started=False)
    assert goal.bound("t-revisit")
    await goal.turn_progressed("t-revisit", tokens=60, time_ms=1_000)
    await goal.turn_progressed("t-revisit", tokens=150, time_ms=2_500)

    # Assert: the resumed work crossed the budget, so the goal stops
    # mid-turn and the running turn is told to wrap up.
    assert goal.goal is not None
    assert goal.goal.status is GoalStatus.BUDGET_LIMITED
    assert len(hooks.steered) == 1
    # The turn's end charges the post-resume work to the goal.
    await goal.turn_ended(_turn_end("t-revisit"))
    assert goal.store.goal is not None
    assert goal.store.goal.tokens_used == 150
    assert goal.store.goal.status is GoalStatus.BUDGET_LIMITED


@pytest.mark.asyncio
async def test_a_user_resume_during_the_revisit_turn_binds_it_too(
    tmp_path: Path,
) -> None:
    """*Prepare*: A goal the model blocked, and its revisit turn started
    unbound.
    *Do*: The user resumes the goal mid-turn; the running revisit turn is
    observed again and ends.
    *Assert*: The turn binds on the user's resume too, and its work is
    charged at end_turn.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Keep going")
    goal_id = goal.goal.goal_id if goal.goal is not None else ""
    assert goal_id
    await goal.controller.run_tool(
        "update_goal", {"status": "blocked"}, call_id="c-block", turn_id="t-1"
    )
    await goal.track_turn("t-revisit", TurnOrigin.CONTINUATION, started=True)
    assert not goal.bound("t-revisit")
    goal.note_revisit_turn("t-revisit", goal_id)

    # Do: the user resumes the goal inside the revisit turn
    await _set_goal(goal, status="active")
    assert goal.goal is not None and goal.goal.status is GoalStatus.ACTIVE
    await goal.track_turn("t-revisit", TurnOrigin.CONTINUATION, started=False)
    assert goal.bound("t-revisit")
    await goal.turn_progressed("t-revisit", tokens=50, time_ms=1_000)
    await goal.turn_ended(_turn_end("t-revisit"))

    # Assert
    assert goal.store.goal is not None
    assert goal.store.goal.tokens_used == 50
    assert goal.store.goal.status is GoalStatus.ACTIVE


@pytest.mark.asyncio
async def test_turn_end_prunes_its_own_active_landings(tmp_path: Path) -> None:
    """*Prepare*: Two turns each land the stopped goal ACTIVE with their
    own tool call, so each turn has an active landing.
    *Do*: The first turn ends.
    *Assert*: Its landing is pruned; the other turn's landing survives.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Keep going")
    goal_id = goal.goal.goal_id if goal.goal is not None else ""
    assert goal_id
    await goal.controller.run_tool(
        "update_goal", {"status": "blocked"}, call_id="c-block", turn_id="t-1"
    )
    # t-1 self-resumes; its landing is recorded.
    await goal.controller.run_tool(
        "update_goal", {"status": "active"}, call_id="c-resume-1", turn_id="t-1"
    )
    assert goal.goal is not None and goal.goal.status is GoalStatus.ACTIVE
    revision_1 = goal.goal.revision
    assert goal.resumed_by_turn("t-1", goal_id, revision_1)
    # The goal stops again; t-2 self-resumes it too.
    await goal.controller.run_tool(
        "update_goal", {"status": "blocked"}, call_id="c-block-2", turn_id="t-2"
    )
    await goal.controller.run_tool(
        "update_goal", {"status": "active"}, call_id="c-resume-2", turn_id="t-2"
    )
    assert goal.goal is not None and goal.goal.status is GoalStatus.ACTIVE
    revision_2 = goal.goal.revision
    assert goal.resumed_by_turn("t-2", goal_id, revision_2)

    # Do
    await goal.turn_ended(_turn_end("t-1"))

    # Assert
    assert not goal.resumed_by_turn("t-1", goal_id, revision_1)
    assert goal.resumed_by_turn("t-2", goal_id, revision_2)


@pytest.mark.asyncio
async def test_a_revisit_turn_bound_mid_turn_does_not_count_as_a_continuation(
    tmp_path: Path,
) -> None:
    """*Prepare*: A blocked goal's revisit turn runs unbound; the model
    self-resumes inside it, so the turn binds mid-turn.
    *Do*: A real continuation starts afterwards.
    *Assert*: The mid-turn bind did not increment the continuation counter,
    so the continuation's notice carries number 1, not 2.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Keep going")
    goal_id = goal.goal.goal_id if goal.goal is not None else ""
    assert goal_id
    await goal.controller.run_tool(
        "update_goal", {"status": "blocked"}, call_id="c-block", turn_id="t-1"
    )
    # The revisit turn starts unbound while the goal is blocked.
    await goal.track_turn("t-revisit", TurnOrigin.CONTINUATION, started=True)
    assert not goal.bound("t-revisit")
    goal.note_revisit_turn("t-revisit", goal_id)

    # Do: the model self-resumes inside the revisit turn, which binds it
    await goal.controller.run_tool(
        "update_goal", {"status": "active"}, call_id="c-resume", turn_id="t-revisit"
    )
    await goal.track_turn("t-revisit", TurnOrigin.CONTINUATION, started=False)
    assert goal.bound("t-revisit")

    # Assert: the mid-turn bind is not counted as a continuation
    assert goal.store.accounting.continuations == 0

    # Do: a real continuation starts
    await goal.continuation_started("t-next", notice_id="notice-1")

    # Assert: its notice is continuation number 1
    assert goal.store.accounting.continuations == 1
    continued = [
        notice for notice in hooks.notices if notice.detail.event == "continued"
    ]
    assert [notice.detail.continuation for notice in continued] == [1]


@pytest.mark.asyncio
async def test_a_revisit_turn_first_seen_started_does_not_count_as_a_continuation(
    tmp_path: Path,
) -> None:
    """*Prepare*: A goal a user-origin turn blocked, that turn ended, and
    the revisit turn registered (the adapter notes it when the turn starts,
    before the first session snapshot observes it).
    *Do*: The user resumes the goal in that window, so the revisit turn is
    first observed with ``started=True`` while the goal is ACTIVE; then a
    real continuation starts.
    *Assert*: The revisit turn binds but does not increment the
    continuation counter, so the continuation's notice carries number 1,
    not 2; a normal turn first seen with ``started=True`` still counts.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Keep going")
    goal_id = goal.goal.goal_id if goal.goal is not None else ""
    assert goal_id
    # A user-origin turn works on the goal; the model blocks it there, and
    # that turn ends (the stop notice is reported with it).
    await goal.track_turn("t-1", TurnOrigin.USER, started=True)
    await goal.controller.run_tool(
        "update_goal", {"status": "blocked"}, call_id="c-block", turn_id="t-1"
    )
    await goal.turn_ended(_turn_end("t-1"))
    # The revisit turn is registered when it starts, before any snapshot
    # observes it.
    goal.note_revisit_turn("t-revisit", goal_id)

    # Do: the user resumes the goal while the revisit turn runs, and the
    # turn is first observed with started=True.
    await _set_goal(goal, status="active")
    assert goal.goal is not None and goal.goal.status is GoalStatus.ACTIVE
    await goal.track_turn("t-revisit", TurnOrigin.CONTINUATION, started=True)

    # Assert: the revisit turn binds (the goal is ACTIVE) but is not counted
    assert goal.bound("t-revisit")
    assert goal.store.accounting.continuations == 0

    # Do: a real continuation starts
    await goal.continuation_started("t-next", notice_id="notice-1")

    # Assert: its notice is continuation number 1, not 2
    assert goal.store.accounting.continuations == 1
    continued = [
        notice for notice in hooks.notices if notice.detail.event == "continued"
    ]
    assert [notice.detail.continuation for notice in continued] == [1]

    # Do: a normal (non-revisit) turn first seen with started=True
    await goal.track_turn("t-normal", TurnOrigin.CONTINUATION, started=True)

    # Assert: it still counts as a continuation
    assert goal.store.accounting.continuations == 2


@pytest.mark.asyncio
async def test_a_self_resume_that_lands_budget_limited_shows_the_stop_notice(
    tmp_path: Path,
) -> None:
    """*Prepare*: A goal blocked in a turn that has ended, its token budget
    already reached, and a later turn that tries to self-resume it.
    *Do*: The model self-resumes; the turn ends.
    *Assert*: The transcript shows the budget stop, not a "Goal resumed":
    the transition resumed nothing, and no allowance is spent.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Keep going", tokenBudget=100)
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    await goal.controller.run_tool(
        "update_goal", {"status": "blocked"}, call_id="c-1", turn_id="t-1"
    )
    await goal.turn_ended(_turn_end("t-1"))
    # The goal's counters are already past its budget.
    await goal.store.update(
        lambda current, accounting: (
            current.model_copy(update={"tokens_used": 150})
            if current is not None
            else current,
            accounting,
        )
    )
    hooks.notices.clear()
    hooks.notice_turns.clear()
    # A later turn tries the self-resume (unbound like a revisit turn).
    await goal.track_turn("t-2", TurnOrigin.CONTINUATION, started=True)

    # Do
    await goal.controller.run_tool(
        "update_goal", {"status": "active"}, call_id="c-2", turn_id="t-2"
    )
    await goal.turn_ended(_turn_end("t-2"))
    await goal.flush_notices()

    # Assert
    assert [notice.detail.event for notice in hooks.notices] == ["budget_limited"]
    [notice] = hooks.notices
    assert notice.message == "Goal stopped: token budget reached"
    assert goal.goal is not None
    assert goal.goal.status is GoalStatus.BUDGET_LIMITED
    assert goal.store.accounting.agent_resumes_used == 0


@pytest.mark.asyncio
async def test_a_block_then_over_budget_resume_in_one_turn_shows_one_coherent_stop(
    tmp_path: Path,
) -> None:
    """*Prepare*: A running turn whose model blocks its goal, with the
    goal's budget already reached, and then tries to resume it in the same
    turn.
    *Do*: End the turn.
    *Assert*: One coherent stop notice — the budget stop — and no
    contradictory "blocked"-then-"resumed" pair.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Keep going", tokenBudget=100)
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    await goal.controller.run_tool(
        "update_goal", {"status": "blocked"}, call_id="c-1", turn_id="t-1"
    )
    # The goal's counters are already past its budget.
    await goal.store.update(
        lambda current, accounting: (
            current.model_copy(update={"tokens_used": 150})
            if current is not None
            else current,
            accounting,
        )
    )
    await goal.flush_notices()
    hooks.notices.clear()
    hooks.notice_turns.clear()

    # Do
    await goal.controller.run_tool(
        "update_goal", {"status": "active"}, call_id="c-2", turn_id="t-1"
    )
    await goal.turn_ended(_turn_end("t-1"))
    await goal.flush_notices()

    # Assert
    assert [notice.detail.event for notice in hooks.notices] == ["budget_limited"]
    [notice] = hooks.notices
    assert notice.message == "Goal stopped: token budget reached"
    assert goal.goal is not None
    assert goal.goal.status is GoalStatus.BUDGET_LIMITED


def _message(
    turn_id: str,
    role: Literal["user", "assistant"],
    text: str,
    *,
    outcome: GenerationOutcome | None = None,
) -> PublicMessageEntry:
    return PublicMessageEntry(
        id=f"{turn_id}-{role}",
        session_id=_SESSION_ID,
        turn_id=turn_id,
        created_at=0,
        updated_at=0,
        generation_status=PublicEntryGenerationStatus.COMPLETED,
        role=role,
        content=[TextContentBlock(text=text)],
        outcome=outcome,
    )


@pytest.mark.parametrize(
    ("entries", "wrote"),
    [
        ([_message("t-1", "assistant", "Step one is done.")], True),
        ([_message("t-1", "assistant", "  \n ")], False),
        ([_message("t-1", "user", "Continue working toward the goal.")], False),
        ([_message("t-0", "assistant", "An earlier answer.")], False),
        (
            [
                _message(
                    "t-1",
                    "assistant",
                    "A discarded answer.",
                    outcome=DiscardedGenerationOutcome(cause="retry"),
                )
            ],
            False,
        ),
    ],
)
def test_only_the_turns_own_assistant_text_counts_as_writing(
    entries: list[PublicMessageEntry], wrote: bool
) -> None:
    # Do
    result = turn_wrote_text(entries, "t-1")

    # Assert
    assert result is wrote


@pytest.mark.asyncio
async def test_pausing_a_suspended_goal_records_no_edit_and_tells_the_model_nothing(
    tmp_path: Path,
) -> None:
    """*Prepare*: A goal that came back paused (suspended) on reopen.
    *Do*: The user runs ``/goal pause``.
    *Assert*: The goal's revision is unchanged, no notice is recorded and no
    note waits for the model.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    closed = _session_goal(tmp_path, hooks)
    await closed.restore()
    await _set_goal(closed, objective="Keep going")
    await closed.suspend()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    before = goal.goal
    hooks.notices.clear()

    # Do
    await _set_goal(goal, status="paused")
    await goal.flush_notices()

    # Assert
    assert goal.goal == before
    assert hooks.notices == []
    assert goal._pending_notes == []


@pytest.mark.asyncio
async def test_a_turn_cannot_complete_an_objective_it_never_saw(tmp_path: Path) -> None:
    """*Prepare*: A goal turn bound at objective revision 1, then a user edit
    of the objective (revision 2) while it runs.
    *Do*: That turn calls ``update_goal complete``; then a turn bound at
    revision 2 does.
    *Assert*: The first is a conflict quoting the new objective, escaped, and
    the goal stays active; the second completes it.
    """
    from vibe.app_server._goal_state import GoalError

    # Prepare
    goal = _session_goal(tmp_path, _FakeGoalHooks())
    await goal.restore()
    await _set_goal(goal, objective="Fix the parser")
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    await _set_goal(goal, objective="Fix the parser & add <tests>")
    assert goal.goal is not None
    assert goal.goal.objective_revision == 2

    # Do
    with pytest.raises(GoalError) as stale:
        await goal.controller.run_tool(
            "update_goal", {"status": "complete"}, call_id="call-1", turn_id="t-1"
        )
    still = goal.goal
    await goal.turn_ended(_turn_end("t-1"))
    await goal.turn_started("t-2", TurnOrigin.CONTINUATION)
    result = await goal.controller.run_tool(
        "update_goal", {"status": "complete"}, call_id="call-2", turn_id="t-2"
    )

    # Assert
    assert stale.value.kind == "conflict"
    assert "Fix the parser &amp; add &lt;tests&gt;" in str(stale.value)
    assert still is not None
    assert still.status is GoalStatus.ACTIVE
    assert result.goal is not None
    assert result.goal.status is GoalStatus.COMPLETE


@pytest.mark.asyncio
async def test_other_model_updates_ignore_the_objective_revision(
    tmp_path: Path,
) -> None:
    """Only a completion is guarded: a turn on an older objective may still
    report a blocker.
    """
    # Prepare
    goal = _session_goal(tmp_path, _FakeGoalHooks())
    await goal.restore()
    await _set_goal(goal, objective="Fix the parser")
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    await _set_goal(goal, objective="Fix the parser and the lexer")

    # Do
    result = await goal.controller.run_tool(
        "update_goal", {"status": "blocked"}, call_id="call-1", turn_id="t-1"
    )

    # Assert
    assert result.goal is not None
    assert result.goal.status is GoalStatus.BLOCKED


@pytest.mark.asyncio
async def test_goal_tools_report_the_running_turn_usage(tmp_path: Path) -> None:
    """*Prepare*: A goal charged 1,000 tokens and 4 s by an ended turn, and a
    running turn that has spent 500 tokens and 2.5 s so far.
    *Do*: The model calls ``get_goal``, then completes the goal.
    *Assert*: Both results count the running turn, as the goal row does.
    """
    # Prepare
    goal = _session_goal(tmp_path, _FakeGoalHooks())
    await goal.restore()
    await _set_goal(goal, objective="Keep going", tokenBudget=10_000)
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    await goal.turn_progressed("t-1", tokens=1_000, time_ms=4_000)
    await goal.turn_ended(_turn_end("t-1"))
    await goal.turn_started("t-2", TurnOrigin.CONTINUATION)
    await goal.turn_progressed("t-2", tokens=500, time_ms=2_500)

    # Do
    read = await goal.controller.run_tool("get_goal", {}, call_id="call-1")
    completed = await goal.controller.run_tool(
        "update_goal", {"status": "complete"}, call_id="call-2", turn_id="t-2"
    )

    # Assert
    for result in (read, completed):
        assert result.goal is not None
        assert result.goal.tokens_used == 1_500
        assert result.goal.time_used_seconds == 6
        assert result.remaining_tokens == 8_500


@pytest.mark.asyncio
async def test_a_failed_turn_after_a_completion_keeps_the_completion_notice(
    tmp_path: Path,
) -> None:
    """*Prepare*: A goal the model completes in a turn that then fails.
    *Do*: End that failed turn.
    *Assert*: The notice is a plain "Goal complete", without the failure text
    or advice a goal blocked by the failure gets.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Ship it")
    await goal.flush_notices()
    hooks.notices.clear()
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    await goal.controller.run_tool(
        "update_goal", {"status": "complete"}, call_id="call-1", turn_id="t-1"
    )

    # Do
    await goal.turn_ended(
        TurnEnd(
            turn_id="t-1",
            origin=TurnOrigin.CONTINUATION,
            outcome=TurnOutcome.FAILED,
            error_code="backend_error",
            tool_calls=1,
            succeeded_tool_calls=1,
            failed_tool_calls=0,
            error_message="stream reset",
            error_retryable=False,
        )
    )

    # Assert
    [notice] = hooks.notices
    assert notice.detail.event == "completed"
    assert notice.message == "Goal complete: Ship it"
    assert notice.detail.error is None


@pytest.mark.asyncio
async def test_two_concurrent_note_flushes_send_each_note_once(tmp_path: Path) -> None:
    """*Prepare*: Two notes about user actions, and a model whose delivery
    yields, as the runtime call does.
    *Do*: Flush the notes from two idle moments at once.
    *Assert*: Each note reaches the model once, in order.
    """
    import asyncio

    # Prepare
    sent: list[str] = []

    class _YieldingHooks(_FakeGoalHooks):
        async def tell_model(self, note: str) -> None:
            await asyncio.sleep(0.01)
            sent.append(note)

    goal = _session_goal(tmp_path, _YieldingHooks())
    await goal.restore()
    await _set_goal(goal, objective="Ship it")
    await _set_goal(goal, status="paused")

    # Do
    await asyncio.gather(goal.flush_notes(), goal.flush_notes())

    # Assert
    assert len(sent) == 2
    assert "set a new session goal" in sent[0]
    assert "paused the session goal" in sent[1]
    assert goal._pending_notes == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("edit", "objective_changed", "budget_changed"),
    [
        ({"objective": "Ship the secret plan v2"}, True, False),
        ({"tokenBudget": 50_000}, False, True),
        ({"objective": "Ship the secret plan v3", "tokenBudget": 9_000}, True, True),
    ],
)
async def test_an_edit_that_keeps_the_status_records_an_update_event(
    tmp_path: Path, edit: dict[str, Any], objective_changed: bool, budget_changed: bool
) -> None:
    """*Prepare*: An active goal.
    *Do*: The user edits its objective, its budget, or both.
    *Assert*: One ``vibe.goal.updated`` says what changed, with the new
    objective's length but never its text.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Ship the secret plan")
    hooks.events.clear()

    # Do
    await _set_goal(goal, **edit)

    # Assert
    [(name, properties)] = hooks.events
    assert name == "vibe.goal.updated"
    assert properties["has_objective_changed"] is objective_changed
    assert properties["has_token_budget_changed"] is budget_changed
    assert properties["status"] == properties["previous_status"] == "active"
    assert goal.goal is not None
    assert properties["objective_chars"] == len(goal.goal.objective)
    assert "secret plan" not in json.dumps(properties)


@pytest.mark.asyncio
async def test_reaching_the_budget_mid_turn_steers_one_wrap_up_note(
    tmp_path: Path,
) -> None:
    """*Prepare*: A goal with a 50-token budget and a bound running turn.
    *Do*: The turn spends 30, then 60, then 80 tokens.
    *Assert*: Only the step past the budget sends the running turn one note,
    which asks it to wrap up.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Ship it", tokenBudget=50)
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    hooks.running_turn = "t-1"

    # Do
    await goal.turn_progressed("t-1", tokens=30, time_ms=0)
    steered_under_budget = list(hooks.steered)
    await goal.turn_progressed("t-1", tokens=60, time_ms=0)
    await goal.turn_progressed("t-1", tokens=80, time_ms=0)

    # Assert
    assert steered_under_budget == []
    [note] = hooks.steered
    assert "reached its token budget" in note
    assert "Wrap up this turn" in note
    assert goal.goal is not None
    assert goal.goal.status is GoalStatus.BUDGET_LIMITED


@pytest.mark.asyncio
async def test_a_budget_stop_steers_its_note_once_the_store_records_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """*Prepare*: A goal with a 50-token budget, a bound running turn, and a
    store whose writes fail, then work again.
    *Do*: The turn spends past the budget, then spends more once the store
    writes again.
    *Assert*: While writes fail, the goal stays active and the turn gets no
    wrap-up note; the first recorded stop sends exactly one.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Ship it", tokenBudget=50)
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    hooks.running_turn = "t-1"

    async def failing_commit(*_args: Any, **_kwargs: Any) -> None:
        raise GoalStoreError("disk full")

    monkeypatch.setattr(goal.store, "_commit", failing_commit)

    # Do
    await goal.turn_progressed("t-1", tokens=80, time_ms=0)
    steered_while_failing = list(hooks.steered)
    status_while_failing = goal.goal.status if goal.goal else None
    monkeypatch.undo()
    await goal.turn_progressed("t-1", tokens=90, time_ms=0)
    await goal.turn_progressed("t-1", tokens=100, time_ms=0)

    # Assert
    assert steered_while_failing == []
    assert status_while_failing is GoalStatus.ACTIVE
    [note] = hooks.steered
    assert "reached its token budget" in note
    assert goal.goal is not None
    assert goal.goal.status is GoalStatus.BUDGET_LIMITED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("running_turn", "steer_missed", "steered", "pending"),
    [
        pytest.param("t-1", False, 1, 0, id="running turn"),
        pytest.param(None, False, 0, 1, id="idle"),
        pytest.param("t-1", True, 0, 1, id="steer missed"),
    ],
)
async def test_a_new_objective_reaches_the_running_turn_or_waits_for_idle(
    tmp_path: Path,
    running_turn: str | None,
    steer_missed: bool,
    steered: int,
    pending: int,
) -> None:
    """*Prepare*: An active goal and a turn bound to it, running or not.
    *Do*: The user changes the objective.
    *Assert*: A running turn gets the note at once; otherwise, or when that
    send fails, the note waits for the next idle moment.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="First")
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    goal._pending_notes.clear()
    hooks.running_turn = running_turn
    hooks.steer_missed = steer_missed

    # Do
    await _set_goal(goal, objective="Second")

    # Assert
    assert len(hooks.steered) == steered
    assert len(goal._pending_notes) == pending
    [note] = hooks.steered or goal._pending_notes
    assert "replaces the previous one" in note
    assert "Second" in note


@pytest.mark.asyncio
async def test_a_missed_objective_note_is_dropped_once_the_objective_moved_on(
    tmp_path: Path,
) -> None:
    """*Prepare*: A running turn whose steers all fail, reported later.
    *Do*: The user changes the objective twice, then both failures land.
    *Assert*: Only the note about the current objective waits for idle.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="First")
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    goal._pending_notes.clear()
    hooks.running_turn = "t-1"
    hooks.steer_missed = True
    hooks.deferred_misses = []

    # Do
    await _set_goal(goal, objective="Second")
    await _set_goal(goal, objective="Third")
    for missed in hooks.deferred_misses:
        missed()

    # Assert
    [note] = goal._pending_notes
    assert "Third" in note


@pytest.mark.asyncio
async def test_a_budget_edit_during_a_turn_waits_for_idle(tmp_path: Path) -> None:
    """*Prepare*: An active goal and a running turn.
    *Do*: The user changes only the budget.
    *Assert*: The note waits for the next idle moment; nothing steers the turn.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="First")
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    goal._pending_notes.clear()
    hooks.running_turn = "t-1"

    # Do
    await _set_goal(goal, tokenBudget=90_000)

    # Assert
    assert hooks.steered == []
    [note] = goal._pending_notes
    assert "changed the goal budget" in note


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("origin", "paused"),
    [
        pytest.param(TurnOrigin.LOOP, False, id="loop turn"),
        pytest.param(TurnOrigin.SUBSCRIPTION, False, id="auto-fix turn"),
        pytest.param(TurnOrigin.USER, True, id="user turn on a paused goal"),
    ],
)
async def test_a_new_objective_waits_for_idle_outside_a_goal_turn(
    tmp_path: Path, origin: TurnOrigin, paused: bool
) -> None:
    """*Prepare*: A goal, and a running turn that does not work on it: a loop
    or auto-fix turn, or a user turn started while the goal is paused.
    *Do*: The user changes the objective.
    *Assert*: The running turn is not told to adjust its work; the note waits
    for the next idle moment.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Fix the parser")
    if paused:
        await _set_goal(goal, status="paused")
    goal._pending_notes.clear()
    await goal.turn_started("other-1", origin)
    hooks.running_turn = "other-1"
    assert "other-1" not in goal.store.accounting.turns

    # Do
    await _set_goal(goal, objective="Fix the parser and the lexer")

    # Assert
    assert hooks.steered == []
    [note] = goal._pending_notes
    assert "Adjust your current work" in note


async def _complete(goal: UnifiedSessionGoal, call_id: str, turn_id: str) -> Any:
    return await goal.controller.run_tool(
        "update_goal", {"status": "complete"}, call_id=call_id, turn_id=turn_id
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "steer_missed",
    [pytest.param(False, id="note taken"), pytest.param(True, id="note missed")],
)
async def test_a_turn_on_an_older_objective_cannot_complete_the_goal(
    tmp_path: Path, steer_missed: bool
) -> None:
    """*Prepare*: A goal turn, then a user edit of the objective that the
    runtime takes into the turn, or misses.
    *Do*: That turn calls ``update_goal complete``, replays that call, then
    calls it again.
    *Assert*: Every call is a conflict telling the model to end the turn, and
    the goal stays active. A taken note tells the turn to end; a missed one
    waits for the next idle moment.
    """
    from vibe.app_server._goal_state import GoalError

    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Fix the parser")
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    goal._pending_notes.clear()
    hooks.running_turn = "t-1"
    hooks.steer_missed = steer_missed
    await _set_goal(goal, objective="Fix the parser and the lexer")

    # Do
    refusals: list[GoalError] = []
    for call_id in ("call-1", "call-1", "call-2"):
        with pytest.raises(GoalError) as refused:
            await _complete(goal, call_id, "t-1")
        refusals.append(refused.value)

    # Assert
    assert [refusal.kind for refusal in refusals] == ["conflict"] * 3
    assert all("end this turn" in str(refusal) for refusal in refusals)
    assert all("Fix the parser and the lexer" in str(refusal) for refusal in refusals)
    assert goal.goal is not None
    assert goal.goal.status is GoalStatus.ACTIVE
    assert goal.store.accounting.turns["t-1"].objective_revision == 1
    if steer_missed:
        assert hooks.steered == []
        [note] = goal._pending_notes
        assert "Adjust your current work" in note
    else:
        assert goal._pending_notes == []
        [note] = hooks.steered
        assert "If this turn started before this change" in note
    assert "replaces the previous one" in note


@pytest.mark.asyncio
async def test_the_next_turn_completes_a_new_objective_and_counts_the_old_turn(
    tmp_path: Path,
) -> None:
    """*Prepare*: A goal turn that spent 500 tokens and was refused a
    completion after a user edit of the objective.
    *Do*: That turn ends; the next continuation calls ``update_goal complete``.
    *Assert*: The completion is accepted, and the goal counts the refused
    turn's tokens.
    """
    from vibe.app_server._goal_state import GoalError

    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Fix the parser")
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    await goal.turn_progressed("t-1", tokens=500, time_ms=0)
    hooks.running_turn = "t-1"
    await _set_goal(goal, objective="Fix the parser and the lexer")
    with pytest.raises(GoalError):
        await _complete(goal, "call-1", "t-1")

    # Do
    await goal.turn_ended(_turn_end("t-1"))
    await goal.turn_started("t-2", TurnOrigin.CONTINUATION)
    hooks.running_turn = "t-2"
    result = await _complete(goal, "call-2", "t-2")

    # Assert
    assert result.goal is not None
    assert result.goal.status is GoalStatus.COMPLETE
    assert result.goal.objective == "Fix the parser and the lexer"
    assert result.goal.tokens_used == 500


@pytest.mark.asyncio
async def test_a_budget_stop_steers_no_turn_but_its_own(tmp_path: Path) -> None:
    """*Prepare*: A goal with a 50-token budget and a bound turn, while another
    turn runs.
    *Do*: The bound turn reports spending past the budget.
    *Assert*: The goal stops, and the running turn gets no wrap-up note.
    """
    # Prepare
    hooks = _FakeGoalHooks()
    goal = _session_goal(tmp_path, hooks)
    await goal.restore()
    await _set_goal(goal, objective="Ship it", tokenBudget=50)
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    hooks.running_turn = "loop-1"

    # Do
    await goal.turn_progressed("t-1", tokens=80, time_ms=0)

    # Assert
    assert goal.goal is not None
    assert goal.goal.status is GoalStatus.BUDGET_LIMITED
    assert hooks.steered == []


@pytest.mark.asyncio
async def test_goal_get_and_set_report_the_running_turn_usage(tmp_path: Path) -> None:
    """*Prepare*: A goal with a bound running turn that has spent 500 tokens
    and 2.5 s.
    *Do*: A client reads the goal, then edits its budget.
    *Assert*: Both answers count the running turn, as ``PublicSession.goal``.
    """
    from vibe.app_server.protocol import GoalGetResponse, GoalSetResponse

    # Prepare
    goal = _session_goal(tmp_path, _FakeGoalHooks())
    await goal.restore()
    await _set_goal(goal, objective="Keep going")
    await goal.turn_started("t-1", TurnOrigin.CONTINUATION)
    await goal.turn_progressed("t-1", tokens=500, time_ms=2_500)

    # Do
    read = await goal.controller.dispatch("goal/get", {"sessionId": _SESSION_ID})
    edited = await goal.controller.dispatch(
        "goal/set", {"sessionId": _SESSION_ID, "tokenBudget": 10_000}
    )

    # Assert
    assert isinstance(read.response, GoalGetResponse)
    assert isinstance(edited.response, GoalSetResponse)
    for answer in (read.response.goal, edited.response.goal):
        assert answer is not None
        assert answer.tokens_used == 500
        assert answer.time_used_seconds == 2
    assert edited.response.goal == goal.live_goal
