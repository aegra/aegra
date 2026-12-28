"""Unit tests for CronScheduler background task.

All external dependencies (database, run preparation) are mocked.
"""

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest
from fastapi import HTTPException

from aegra_api.models.run_job import CronTrigger, RunJob
from aegra_api.services.cron_scheduler import CronScheduler, _build_run_create
from aegra_api.services.run_executor import _build_run_config
from aegra_api.services.webhook_delivery import RunOutcome, build_run_payload

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_cron_orm(
    *,
    cron_id: str = "cron-001",
    assistant_id: str = "asst-001",
    thread_id: str | None = None,
    user_id: str = "test-user",
    schedule: str = "*/5 * * * *",
    payload: dict[str, Any] | None = None,
    enabled: bool = True,
    on_run_completed: str | None = None,
    end_time: datetime | None = None,
    next_run_date: datetime | None = None,
    metadata: dict[str, Any] | None = None,
) -> Mock:
    """Build a mock CronORM row for scheduler tests."""
    now = datetime.now(UTC)
    cron = Mock()
    cron.cron_id = cron_id
    cron.assistant_id = assistant_id
    cron.thread_id = thread_id
    cron.user_id = user_id
    cron.schedule = schedule
    cron.payload = payload if payload is not None else {"input": {"msg": "tick"}}
    cron.enabled = enabled
    cron.on_run_completed = on_run_completed
    cron.end_time = end_time
    cron.next_run_date = next_run_date or now
    cron.metadata_dict = metadata or {}
    cron.created_at = now
    return cron


class TestBuildRunCreate:
    """Fired runs carry the durability fields stored on the cron."""

    def test_forwards_durability_and_checkpoint_during(self) -> None:
        cron = _make_cron_orm(payload={"input": {"msg": "tick"}, "durability": "sync", "checkpoint_during": False})

        run_create = _build_run_create(cron)

        assert run_create.durability == "sync"
        assert run_create.checkpoint_during is False

    def test_cron_stored_before_durability_leaves_both_unset(self) -> None:
        run_create = _build_run_create(_make_cron_orm(payload={"input": {"msg": "tick"}}))

        assert run_create.durability is None
        assert run_create.checkpoint_during is None

    def test_forwards_webhook(self) -> None:
        cron = _make_cron_orm(payload={"input": {"msg": "tick"}, "webhook": "https://hooks.example.com/cron?t=1"})

        assert _build_run_create(cron).webhook == "https://hooks.example.com/cron?t=1"

    def test_cron_without_webhook_fires_runs_without_one(self) -> None:
        assert _build_run_create(_make_cron_orm(payload={"input": {"msg": "tick"}})).webhook is None

    def test_forwards_stream_resumable(self) -> None:
        cron = _make_cron_orm(payload={"input": {"msg": "tick"}, "stream_resumable": True})

        assert _build_run_create(cron).stream_resumable is True


# ---------------------------------------------------------------------------
# Lifecycle: start / stop
# ---------------------------------------------------------------------------


class TestSchedulerLifecycle:
    """Test CronScheduler.start() and stop()."""

    @pytest.mark.asyncio
    async def test_start_creates_task(self) -> None:
        scheduler = CronScheduler()
        with patch.object(scheduler, "_loop", new_callable=AsyncMock):
            await scheduler.start()
            assert scheduler._task is not None
            assert scheduler._running is True
            await scheduler.stop()

    @pytest.mark.asyncio
    async def test_stop_cancels_task(self) -> None:
        scheduler = CronScheduler()
        with patch.object(scheduler, "_loop", new_callable=AsyncMock):
            await scheduler.start()
            await scheduler.stop()
            assert scheduler._running is False
            assert scheduler._task is None

    @pytest.mark.asyncio
    async def test_stop_when_not_started(self) -> None:
        scheduler = CronScheduler()
        await scheduler.stop()  # should not raise
        assert scheduler._running is False
        assert scheduler._task is None


# ---------------------------------------------------------------------------
# _tick
# ---------------------------------------------------------------------------


class TestSchedulerTick:
    """Test CronScheduler._tick()."""

    @pytest.mark.asyncio
    async def test_find_due_crons_delegates_to_cron_service(self) -> None:
        scheduler = CronScheduler()
        mock_session = AsyncMock()
        due_crons = [_make_cron_orm(cron_id="delegated")]

        with patch("aegra_api.services.cron_scheduler.CronService") as mock_service_cls:
            mock_service = mock_service_cls.return_value
            mock_service.get_due_crons = AsyncMock(return_value=due_crons)

            result = await scheduler._find_due_crons(mock_session, datetime(2025, 6, 1, 12, 0, 0, tzinfo=UTC))

        mock_service_cls.assert_called_once_with(mock_session)
        mock_service.get_due_crons.assert_awaited_once()
        assert result == due_crons

    @pytest.mark.asyncio
    async def test_tick_no_due_crons(self) -> None:
        scheduler = CronScheduler()

        mock_session = AsyncMock()
        mock_maker = Mock(return_value=mock_session)
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)

        with (
            patch(
                "aegra_api.services.cron_scheduler._get_session_maker",
                return_value=mock_maker,
            ),
            patch.object(scheduler, "_find_due_crons", new_callable=AsyncMock, return_value=[]),
        ):
            await scheduler._tick()

    @pytest.mark.asyncio
    async def test_tick_fires_due_crons(self) -> None:
        scheduler = CronScheduler()

        cron = _make_cron_orm()
        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)

        mock_maker = Mock(return_value=mock_session)

        with (
            patch(
                "aegra_api.services.cron_scheduler._get_session_maker",
                return_value=mock_maker,
            ),
            patch.object(scheduler, "_find_due_crons", new_callable=AsyncMock, return_value=[cron]),
            patch.object(scheduler, "_fire_cron", new_callable=AsyncMock) as mock_fire,
        ):
            await scheduler._tick()
            mock_fire.assert_awaited_once_with(mock_session, cron)

    @pytest.mark.asyncio
    async def test_tick_continues_on_fire_error(self) -> None:
        """A failing cron should not prevent other crons from firing."""
        scheduler = CronScheduler()

        cron_ok = _make_cron_orm(cron_id="ok")
        cron_fail = _make_cron_orm(cron_id="fail")
        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)

        mock_maker = Mock(return_value=mock_session)

        call_count = 0

        async def _side_effect(_session: Any, cron: Any) -> None:
            nonlocal call_count
            call_count += 1
            if cron.cron_id == "fail":
                raise RuntimeError("boom")

        with (
            patch(
                "aegra_api.services.cron_scheduler._get_session_maker",
                return_value=mock_maker,
            ),
            patch.object(scheduler, "_find_due_crons", new_callable=AsyncMock, return_value=[cron_fail, cron_ok]),
            patch.object(scheduler, "_fire_cron", side_effect=_side_effect),
        ):
            await scheduler._tick()
            assert call_count == 2


# ---------------------------------------------------------------------------
# _tick (continued — tests added after class TestTick)
# ---------------------------------------------------------------------------


class TestTickTimezone:
    """Verify _fire_cron passes timezone from payload to _compute_next_run."""

    @pytest.mark.asyncio
    async def test_fire_cron_passes_timezone_from_payload(self) -> None:
        """_fire_cron must pass the stored timezone to _compute_next_run."""
        scheduler = CronScheduler()
        cron = _make_cron_orm(
            payload={"input": {"msg": "tz"}, "timezone": "America/New_York"},
            end_time=None,
        )
        cron.end_time = None
        mock_session = AsyncMock()

        with (
            patch(
                "aegra_api.services.cron_scheduler._prepare_run",
                new_callable=AsyncMock,
                return_value=("run-1", Mock(), None),
            ),
            patch(
                "aegra_api.services.cron_service._compute_next_run",
                return_value=datetime.now(UTC) + timedelta(minutes=5),
            ) as mock_compute,
        ):
            await scheduler._fire_cron(mock_session, cron)
            mock_compute.assert_called_once()
            _call_kwargs = mock_compute.call_args
            assert _call_kwargs.kwargs.get("timezone") == "America/New_York"

    @pytest.mark.asyncio
    async def test_fire_cron_no_timezone_when_absent(self) -> None:
        """When payload has no timezone, _compute_next_run gets timezone=None."""
        scheduler = CronScheduler()
        cron = _make_cron_orm(
            payload={"input": {"msg": "no-tz"}},
            end_time=None,
        )
        cron.end_time = None
        mock_session = AsyncMock()

        with (
            patch(
                "aegra_api.services.cron_scheduler._prepare_run",
                new_callable=AsyncMock,
                return_value=("run-1", Mock(), None),
            ),
            patch(
                "aegra_api.services.cron_service._compute_next_run",
                return_value=datetime.now(UTC) + timedelta(minutes=5),
            ) as mock_compute,
        ):
            await scheduler._fire_cron(mock_session, cron)
            _call_kwargs = mock_compute.call_args
            assert _call_kwargs.kwargs.get("timezone") is None


# ---------------------------------------------------------------------------
# _fire_cron
# ---------------------------------------------------------------------------


class TestFireCron:
    """Test CronScheduler._fire_cron()."""

    @pytest.mark.asyncio
    async def test_creates_run_and_advances(self) -> None:
        scheduler = CronScheduler()
        cron = _make_cron_orm(
            payload={"input": {"msg": "hi"}},
            end_time=None,
        )
        cron.end_time = None
        mock_session = AsyncMock()

        with patch(
            "aegra_api.services.cron_scheduler._prepare_run",
            new_callable=AsyncMock,
        ) as mock_prepare:
            mock_prepare.return_value = ("run-1", Mock(), None)
            await scheduler._fire_cron(mock_session, cron)

            mock_prepare.assert_awaited_once()
            # Should advance next_run_date
            mock_session.execute.assert_awaited_once()
            mock_session.commit.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_fires_without_revalidating_the_webhook(self) -> None:
        # Validated at cron create/update; a later policy change skips the call at delivery instead.
        cron = _make_cron_orm(payload={"input": {"msg": "hi"}, "webhook": "https://hooks.example.com/cron"})
        cron.end_time = None

        with patch("aegra_api.services.cron_scheduler._prepare_run", new_callable=AsyncMock) as mock_prepare:
            mock_prepare.return_value = ("run-1", Mock(), None)
            await CronScheduler._fire_cron(AsyncMock(), cron)

        assert mock_prepare.await_args.kwargs["validate_webhook"] is False
        assert mock_prepare.await_args.args[2].webhook == "https://hooks.example.com/cron"

    @pytest.mark.asyncio
    async def test_schedules_cleanup_for_stateless_cron_by_default(self) -> None:
        scheduler = CronScheduler()
        cron = _make_cron_orm(thread_id=None, end_time=None)
        cron.end_time = None
        mock_session = AsyncMock()

        with (
            patch("aegra_api.services.cron_scheduler.uuid4", return_value="eph-thread-1"),
            patch(
                "aegra_api.services.cron_scheduler._prepare_run",
                new_callable=AsyncMock,
                return_value=("run-1", Mock(), None),
            ),
            patch("aegra_api.services.cron_scheduler.schedule_background_cleanup") as mock_schedule,
        ):
            await scheduler._fire_cron(mock_session, cron)

        mock_schedule.assert_called_once_with("run-1", "eph-thread-1", cron.user_id)

    @pytest.mark.asyncio
    async def test_skips_cleanup_for_thread_bound_cron(self) -> None:
        scheduler = CronScheduler()
        cron = _make_cron_orm(thread_id="thread-bound-1", end_time=None)
        cron.end_time = None
        mock_session = AsyncMock()

        with (
            patch(
                "aegra_api.services.cron_scheduler._prepare_run",
                new_callable=AsyncMock,
                return_value=("run-1", Mock(), None),
            ),
            patch("aegra_api.services.cron_scheduler.schedule_background_cleanup") as mock_schedule,
        ):
            await scheduler._fire_cron(mock_session, cron)

        mock_schedule.assert_not_called()

    @pytest.mark.asyncio
    async def test_skips_cleanup_when_on_run_completed_is_keep(self) -> None:
        scheduler = CronScheduler()
        cron = _make_cron_orm(thread_id=None, on_run_completed="keep", end_time=None)
        cron.end_time = None
        mock_session = AsyncMock()

        with (
            patch("aegra_api.services.cron_scheduler.uuid4", return_value="eph-thread-keep"),
            patch(
                "aegra_api.services.cron_scheduler._prepare_run",
                new_callable=AsyncMock,
                return_value=("run-1", Mock(), None),
            ),
            patch("aegra_api.services.cron_scheduler.schedule_background_cleanup") as mock_schedule,
        ):
            await scheduler._fire_cron(mock_session, cron)

        mock_schedule.assert_not_called()

    @pytest.mark.asyncio
    async def test_deletes_stateless_thread_when_run_setup_fails(self) -> None:
        scheduler = CronScheduler()
        cron = _make_cron_orm(thread_id=None, end_time=None)
        cron.end_time = None
        mock_session = AsyncMock()

        with (
            patch("aegra_api.services.cron_scheduler.uuid4", return_value="eph-thread-fail"),
            patch(
                "aegra_api.services.cron_scheduler._prepare_run",
                new_callable=AsyncMock,
                side_effect=RuntimeError("boom"),
            ),
            patch(
                "aegra_api.services.cron_scheduler.delete_thread_by_id",
                new_callable=AsyncMock,
            ) as mock_delete,
        ):
            await scheduler._fire_cron(mock_session, cron)

        mock_delete.assert_awaited_once_with("eph-thread-fail", cron.user_id)

    @pytest.mark.asyncio
    async def test_uses_cron_thread_id_when_set(self) -> None:
        scheduler = CronScheduler()
        cron = _make_cron_orm(thread_id="t-bound", end_time=None)
        cron.end_time = None
        mock_session = AsyncMock()

        with patch(
            "aegra_api.services.cron_scheduler._prepare_run",
            new_callable=AsyncMock,
        ) as mock_prepare:
            mock_prepare.return_value = ("run-1", Mock(), None)
            await scheduler._fire_cron(mock_session, cron)

            call_args = mock_prepare.call_args
            assert call_args[0][1] == "t-bound"

    @pytest.mark.asyncio
    async def test_generates_uuid_thread_when_no_thread_id(self) -> None:
        scheduler = CronScheduler()
        cron = _make_cron_orm(thread_id=None, end_time=None)
        cron.end_time = None
        mock_session = AsyncMock()

        with patch(
            "aegra_api.services.cron_scheduler._prepare_run",
            new_callable=AsyncMock,
        ) as mock_prepare:
            mock_prepare.return_value = ("run-1", Mock(), None)
            await scheduler._fire_cron(mock_session, cron)

            call_args = mock_prepare.call_args
            thread_id = call_args[0][1]
            assert thread_id is not None
            assert thread_id != ""
            assert len(thread_id) == 36  # UUID format

    @pytest.mark.asyncio
    async def test_disables_cron_when_past_end_time(self) -> None:
        scheduler = CronScheduler()
        past = datetime.now(UTC) - timedelta(hours=1)
        cron = _make_cron_orm(end_time=past)
        mock_session = AsyncMock()

        with patch(
            "aegra_api.services.cron_scheduler._prepare_run",
            new_callable=AsyncMock,
        ) as mock_prepare:
            mock_prepare.return_value = ("run-1", Mock(), None)
            await scheduler._fire_cron(mock_session, cron)

            # Should set enabled=False via execute
            mock_session.execute.assert_awaited_once()
            mock_session.commit.assert_awaited_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error",
        [HTTPException(422, "configurable must be a mapping"), RuntimeError("graph failed to load")],
    )
    async def test_failed_run_setup_still_advances_next_run_date(self, error: Exception) -> None:
        """A cron left due would sort first in every batch and keep other users' crons from firing."""
        scheduler = CronScheduler()
        cron = _make_cron_orm(end_time=None)
        mock_session = AsyncMock()

        with (
            patch("aegra_api.services.cron_scheduler._prepare_run", new_callable=AsyncMock, side_effect=error),
            patch(
                "aegra_api.services.cron_scheduler.CronScheduler._cleanup_failed_stateless_thread",
                new_callable=AsyncMock,
            ),
        ):
            await scheduler._fire_cron(mock_session, cron)

        mock_session.execute.assert_awaited_once()
        compiled = str(mock_session.execute.call_args[0][0].compile())
        assert "next_run_date" in compiled
        assert "claimed_until" in compiled
        mock_session.commit.assert_awaited_once()
        mock_session.rollback.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_failed_advance_propagates_so_the_claim_expires_and_a_later_tick_retries(self) -> None:
        scheduler = CronScheduler()
        cron = _make_cron_orm(end_time=None)
        mock_session = AsyncMock()
        mock_session.execute.side_effect = ConnectionError("database connection lost")

        with (
            patch(
                "aegra_api.services.cron_scheduler._prepare_run",
                new_callable=AsyncMock,
                side_effect=ConnectionError("database connection lost"),
            ),
            patch(
                "aegra_api.services.cron_scheduler.CronScheduler._cleanup_failed_stateless_thread",
                new_callable=AsyncMock,
            ),
            pytest.raises(ConnectionError),
        ):
            await scheduler._fire_cron(mock_session, cron)

        mock_session.commit.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_builds_run_create_from_payload(self) -> None:
        scheduler = CronScheduler()
        cron = _make_cron_orm(
            payload={
                "input": {"data": True},
                "config": {"k": "v"},
                "interrupt_before": ["step1"],
                "stream_mode": "values",
                "checkpoint": {"checkpoint_id": "abc", "checkpoint_ns": ""},
            },
            end_time=None,
        )
        cron.end_time = None
        mock_session = AsyncMock()

        with patch(
            "aegra_api.services.cron_scheduler._prepare_run",
            new_callable=AsyncMock,
        ) as mock_prepare:
            mock_prepare.return_value = ("run-1", Mock(), None)
            await scheduler._fire_cron(mock_session, cron)

            call_args = mock_prepare.call_args
            run_request = call_args[0][2]
            assert run_request.input == {"data": True}
            assert run_request.config == {"k": "v"}
            assert run_request.interrupt_before == ["step1"]
            assert run_request.stream_mode == "values"
            assert run_request.checkpoint == {"checkpoint_id": "abc", "checkpoint_ns": ""}


# ---------------------------------------------------------------------------
# _loop
# ---------------------------------------------------------------------------


class TestSchedulerLoop:
    """Test CronScheduler._loop() behavior."""

    @pytest.mark.asyncio
    async def test_loop_stops_when_running_is_false(self) -> None:
        scheduler = CronScheduler()
        scheduler._running = True

        tick_count = 0

        async def counting_tick() -> None:
            nonlocal tick_count
            tick_count += 1
            scheduler._running = False  # stop after first tick

        with (
            patch.object(scheduler, "_tick", side_effect=counting_tick),
            patch("aegra_api.services.cron_scheduler.settings") as mock_settings,
        ):
            mock_settings.cron.CRON_POLL_INTERVAL_SECONDS = 0.01
            await scheduler._loop()

        assert tick_count == 1

    @pytest.mark.asyncio
    async def test_loop_handles_cancelled_error(self) -> None:
        scheduler = CronScheduler()
        scheduler._running = True

        async def raise_cancelled() -> None:
            raise asyncio.CancelledError

        with (
            patch.object(scheduler, "_tick", side_effect=raise_cancelled),
            patch("aegra_api.services.cron_scheduler.settings") as mock_settings,
        ):
            mock_settings.cron.CRON_POLL_INTERVAL_SECONDS = 0.01
            # Should exit cleanly
            await scheduler._loop()

    @pytest.mark.asyncio
    async def test_loop_handles_cancelled_error_during_sleep(self) -> None:
        """CancelledError raised during asyncio.sleep must not kill the loop silently."""
        scheduler = CronScheduler()
        scheduler._running = True

        call_count = 0
        original_sleep = asyncio.sleep

        async def cancelling_sleep(delay: float) -> None:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                await original_sleep(delay)
                return
            # Second sleep: simulate external cancellation
            raise asyncio.CancelledError

        with (
            patch.object(scheduler, "_tick", new_callable=AsyncMock),
            patch("aegra_api.services.cron_scheduler.settings") as mock_settings,
            patch("aegra_api.services.cron_scheduler.asyncio.sleep", side_effect=cancelling_sleep),
        ):
            mock_settings.cron.CRON_POLL_INTERVAL_SECONDS = 0.01
            # Should exit cleanly without propagating CancelledError
            await scheduler._loop()

    @pytest.mark.asyncio
    async def test_loop_survives_generic_exception(self) -> None:
        scheduler = CronScheduler()
        scheduler._running = True

        call_count = 0

        async def failing_tick() -> None:
            nonlocal call_count
            call_count += 1
            if call_count >= 2:
                scheduler._running = False
                return
            raise ValueError("unexpected error")

        with (
            patch.object(scheduler, "_tick", side_effect=failing_tick),
            patch("aegra_api.services.cron_scheduler.settings") as mock_settings,
        ):
            mock_settings.cron.CRON_POLL_INTERVAL_SECONDS = 0.01
            await scheduler._loop()

        assert call_count == 2


# ---------------------------------------------------------------------------
# What a fired run tells the graph about its cron
# ---------------------------------------------------------------------------


async def _fire_through_prepare_run(cron: Mock) -> RunJob:
    """Fire *cron* through the real ``_prepare_run`` and return the job it submitted."""
    assistant = Mock()
    assistant.assistant_id = cron.assistant_id
    assistant.graph_id = "graph-1"
    assistant.config = {}
    assistant.context = {}
    session = AsyncMock()
    session.scalar = AsyncMock(return_value=assistant)
    session.add = Mock()

    with (
        patch("aegra_api.services.run_preparation._validate_resume_command", new_callable=AsyncMock),
        patch("aegra_api.services.run_preparation.get_langgraph_service") as mock_service,
        patch("aegra_api.services.run_preparation.resolve_assistant_id", return_value=cron.assistant_id),
        patch("aegra_api.services.run_preparation.update_thread_metadata", new_callable=AsyncMock),
        patch("aegra_api.services.run_preparation.set_thread_status", new_callable=AsyncMock),
        patch("aegra_api.services.run_preparation.executor.submit", new_callable=AsyncMock) as mock_submit,
    ):
        mock_service.return_value.list_graphs.return_value = ["graph-1"]
        await CronScheduler._fire_cron(session, cron)

    mock_submit.assert_awaited_once()
    return mock_submit.await_args.args[0]


class TestFireCronTrigger:
    """_fire_cron names the claimed occurrence and the cron's metadata to _prepare_run."""

    @pytest.mark.asyncio
    async def test_passes_claimed_next_run_date_as_the_trigger(self) -> None:
        due = datetime(2026, 1, 1, 9, 0, tzinfo=UTC)
        cron = _make_cron_orm(cron_id="cron-7", thread_id="t-bound", next_run_date=due, metadata={"team": "ops"})
        cron.end_time = None

        with patch(
            "aegra_api.services.cron_scheduler._prepare_run",
            new_callable=AsyncMock,
            return_value=("run-1", Mock(), None),
        ) as mock_prepare:
            await CronScheduler._fire_cron(AsyncMock(), cron)

        assert mock_prepare.await_args.kwargs["trigger"] == CronTrigger(
            cron_id="cron-7", scheduled_time=due, cron_metadata={"team": "ops"}
        )

    @pytest.mark.asyncio
    async def test_falls_back_to_the_firing_time_when_the_cron_has_no_next_run_date(self) -> None:
        cron = _make_cron_orm(cron_id="cron-8", thread_id="t-bound")
        cron.next_run_date = None
        cron.created_at = datetime(2025, 1, 1, tzinfo=UTC)
        cron.end_time = None

        before = datetime.now(UTC)
        with patch(
            "aegra_api.services.cron_scheduler._prepare_run",
            new_callable=AsyncMock,
            return_value=("run-1", Mock(), None),
        ) as mock_prepare:
            await CronScheduler._fire_cron(AsyncMock(), cron)
        after = datetime.now(UTC)

        prepare_call = mock_prepare.await_args
        assert prepare_call is not None
        trigger = prepare_call.kwargs["trigger"]
        assert trigger.cron_id == "cron-8"
        assert before <= trigger.scheduled_time <= after


class TestFiredRunProvenance:
    """A fired run carries the cron that fired it and the occurrence it serves."""

    _DUE = datetime(2026, 1, 1, 9, 0, tzinfo=UTC)

    def _due_cron(self) -> Mock:
        cron = _make_cron_orm(
            cron_id="cron-9",
            thread_id="t-bound",
            next_run_date=self._DUE,
            metadata={"team": "research"},
        )
        cron.end_time = None
        return cron

    @pytest.mark.asyncio
    async def test_fired_run_metadata_carries_cron_id_and_scheduled_time(self) -> None:
        job = await _fire_through_prepare_run(self._due_cron())

        assert job.run_metadata["cron_id"] == "cron-9"
        assert job.run_metadata["cron_scheduled_time"] == "2026-01-01T09:00:00+00:00"

    @pytest.mark.asyncio
    async def test_fired_run_metadata_carries_cron_metadata(self) -> None:
        job = await _fire_through_prepare_run(self._due_cron())

        assert job.run_metadata["team"] == "research"

    @pytest.mark.asyncio
    async def test_fired_run_webhook_metadata_carries_cron_metadata_and_keys(self) -> None:
        job = await _fire_through_prepare_run(self._due_cron())

        payload = build_run_payload(job, RunOutcome(status="success"))

        assert payload["metadata"] == {
            "team": "research",
            "cron_id": "cron-9",
            "cron_scheduled_time": "2026-01-01T09:00:00+00:00",
        }

    @pytest.mark.asyncio
    async def test_fired_run_config_pins_cron_id_and_scheduled_time(self) -> None:
        job = await _fire_through_prepare_run(self._due_cron())

        with patch("aegra_api.services.langgraph_service.get_tracing_callbacks", return_value=[]):
            config = _build_run_config(job)

        assert config["configurable"]["cron_id"] == "cron-9"
        assert config["configurable"]["cron_scheduled_time"] == "2026-01-01T09:00:00+00:00"
