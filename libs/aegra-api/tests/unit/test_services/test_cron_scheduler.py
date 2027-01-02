"""Unit tests for CronScheduler background task.

All external dependencies (database, run preparation) are mocked.
"""

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest
from fastapi import HTTPException

from aegra_api.core.auth_deps import _to_user_model
from aegra_api.models import User
from aegra_api.services.cron_scheduler import CronScheduler, _build_run_create, _scheduler_user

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

    @pytest.mark.asyncio
    async def test_start_uses_the_configured_cron_user_resolver(self) -> None:
        scheduler = CronScheduler()
        resolver = AsyncMock(return_value=None)
        with (
            patch.object(scheduler, "_loop", new_callable=AsyncMock),
            patch("aegra_api.services.cron_scheduler.load_cron_user_resolver", return_value=resolver),
        ):
            await scheduler.start()
            assert scheduler._cron_user is resolver
            await scheduler.stop()

    @pytest.mark.asyncio
    async def test_start_keeps_the_scheduler_user_without_a_resolver(self) -> None:
        scheduler = CronScheduler()
        with (
            patch.object(scheduler, "_loop", new_callable=AsyncMock),
            patch("aegra_api.services.cron_scheduler.load_cron_user_resolver", return_value=None),
        ):
            await scheduler.start()
            assert scheduler._cron_user is _scheduler_user
            await scheduler.stop()

    @pytest.mark.asyncio
    async def test_start_fails_when_the_cron_user_resolver_does_not_load(self) -> None:
        scheduler = CronScheduler()
        with (
            patch.object(scheduler, "_loop", new_callable=AsyncMock),
            patch(
                "aegra_api.services.cron_scheduler.load_cron_user_resolver",
                side_effect=FileNotFoundError("missing.py"),
            ),
            pytest.raises(FileNotFoundError),
        ):
            await scheduler.start()
        assert scheduler._task is None
        assert scheduler._running is False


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
            await CronScheduler()._fire_cron(AsyncMock(), cron)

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
# The user a firing runs as
# ---------------------------------------------------------------------------


class TestFiringUser:
    """A firing runs as the scheduler user, or as the user ``auth.cron_user`` resolves."""

    @staticmethod
    async def _fire(scheduler: CronScheduler, cron: Mock, session: AsyncMock) -> AsyncMock:
        with patch(
            "aegra_api.services.cron_scheduler._prepare_run",
            new_callable=AsyncMock,
            return_value=("run-1", Mock(), None),
        ) as mock_prepare:
            await scheduler._fire_cron(session, cron)
        return mock_prepare

    @pytest.mark.asyncio
    async def test_fires_as_the_owner_named_cron_scheduler_by_default(self) -> None:
        scheduler = CronScheduler()
        cron = _make_cron_orm(user_id="alice", thread_id="t-1")

        mock_prepare = await self._fire(scheduler, cron, AsyncMock())

        user = mock_prepare.call_args[0][3]
        assert user.to_dict() == User(identity="alice", display_name="cron-scheduler").to_dict()

    @pytest.mark.asyncio
    async def test_fires_as_the_user_the_resolver_returns(self) -> None:
        resolver = AsyncMock(
            return_value={
                "identity": "alice",
                "display_name": "Alice",
                "permissions": ["reports:run"],
                "tenant_id": "acme",
            }
        )
        scheduler = CronScheduler()
        scheduler._cron_user = resolver
        cron = _make_cron_orm(user_id="alice", thread_id="t-1")

        mock_prepare = await self._fire(scheduler, cron, AsyncMock())

        resolver.assert_awaited_once_with("alice")
        user = mock_prepare.call_args[0][3]
        assert user.identity == "alice"
        assert user.display_name == "Alice"
        assert user.permissions == ["reports:run"]
        assert user.tenant_id == "acme"

    @pytest.mark.asyncio
    async def test_defaults_the_display_name_to_the_identity_as_a_request_does(self) -> None:
        resolved = {"identity": "alice", "permissions": ["reports:run"], "tenant_id": "acme"}
        scheduler = CronScheduler()
        scheduler._cron_user = AsyncMock(return_value=dict(resolved))
        cron = _make_cron_orm(user_id="alice", thread_id="t-1")

        mock_prepare = await self._fire(scheduler, cron, AsyncMock())

        user = mock_prepare.call_args[0][3]
        assert user.display_name == "alice"
        assert user.to_dict() == _to_user_model(dict(resolved)).to_dict()

    @pytest.mark.asyncio
    async def test_fires_as_a_user_model_the_resolver_returns(self) -> None:
        resolved = User.model_validate({"identity": "alice", "display_name": "Alice", "role": "admin"})
        scheduler = CronScheduler()
        scheduler._cron_user = AsyncMock(return_value=resolved)
        cron = _make_cron_orm(user_id="alice", thread_id="t-1")

        mock_prepare = await self._fire(scheduler, cron, AsyncMock())

        assert mock_prepare.call_args[0][3].role == "admin"

    @pytest.mark.asyncio
    async def test_gives_each_firing_its_own_copy_of_a_user_model_the_resolver_keeps(self) -> None:
        kept = User(identity="alice", permissions=["reports:run"])
        scheduler = CronScheduler()
        scheduler._cron_user = AsyncMock(return_value=kept)
        cron = _make_cron_orm(user_id="alice", thread_id="t-1")

        mock_prepare = await self._fire(scheduler, cron, AsyncMock())

        user = mock_prepare.call_args[0][3]
        assert user is not kept
        assert user.permissions == ["reports:run"]
        assert user.permissions is not kept.permissions
        assert user.display_name == "alice"
        assert kept.display_name is None

    @pytest.mark.asyncio
    async def test_disables_the_cron_when_the_resolver_returns_none(self) -> None:
        scheduler = CronScheduler()
        scheduler._cron_user = AsyncMock(return_value=None)
        cron = _make_cron_orm(user_id="removed-user")
        mock_session = AsyncMock()

        mock_prepare = await self._fire(scheduler, cron, mock_session)

        mock_prepare.assert_not_awaited()
        stmt = mock_session.execute.call_args[0][0]
        assert stmt.compile().params["enabled"] is False
        mock_session.commit.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_disables_the_cron_of_an_empty_owner_by_default(self) -> None:
        scheduler = CronScheduler()
        cron = _make_cron_orm(user_id="")
        mock_session = AsyncMock()

        mock_prepare = await self._fire(scheduler, cron, mock_session)

        mock_prepare.assert_not_awaited()
        assert mock_session.execute.call_args[0][0].compile().params["enabled"] is False

    @pytest.mark.asyncio
    async def test_does_not_fire_as_another_identity(self) -> None:
        scheduler = CronScheduler()
        scheduler._cron_user = AsyncMock(return_value={"identity": "mallory"})
        cron = _make_cron_orm(user_id="alice")
        mock_session = AsyncMock()

        with pytest.raises(ValueError, match="mallory"):
            await self._fire(scheduler, cron, mock_session)

        mock_session.execute.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_leaves_the_claim_when_the_resolver_raises(self) -> None:
        scheduler = CronScheduler()
        scheduler._cron_user = AsyncMock(side_effect=ConnectionError("user store unavailable"))
        cron = _make_cron_orm(user_id="alice")
        mock_session = AsyncMock()

        with pytest.raises(ConnectionError):
            await self._fire(scheduler, cron, mock_session)

        mock_session.execute.assert_not_awaited()
        mock_session.commit.assert_not_awaited()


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
