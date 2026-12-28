"""Unit tests for cron API helpers."""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest

from aegra_api.api.crons import _authorize_cron_create, _create_cron_atomic, _trigger_first_run, update_cron
from aegra_api.models import Run, User
from aegra_api.models.crons import CronCreate, CronUpdate


def _make_cron(
    *,
    assistant_id: str = "agent",
    thread_id: str | None = None,
    on_run_completed: str | None = None,
    payload: dict | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        cron_id="cron-001",
        assistant_id=assistant_id,
        thread_id=thread_id,
        on_run_completed=on_run_completed,
        payload=payload
        if payload is not None
        else {"input": {"messages": [{"role": "user", "content": "hi"}]}, "config": {"k": "v"}},
    )


class TestTriggerFirstRun:
    """Test initial run triggering for cron creation."""

    @pytest.fixture
    def mock_user(self) -> User:
        return User(identity="test-user", scopes=[])

    @pytest.fixture
    def mock_session(self) -> AsyncMock:
        return AsyncMock()

    @pytest.fixture
    def mock_run(self, mock_user: User) -> Run:
        return Run(
            run_id="run-001",
            thread_id="thread-001",
            assistant_id="agent",
            status="pending",
            input={"messages": [{"role": "user", "content": "hi"}]},
            user_id=mock_user.identity,
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        )

    @pytest.mark.asyncio
    async def test_schedules_cleanup_for_stateless_cron(
        self, mock_user: User, mock_session: AsyncMock, mock_run: Run
    ) -> None:
        cron = _make_cron(thread_id=None, on_run_completed=None)

        with (
            patch("aegra_api.api.crons.uuid4", return_value="eph-thread-1"),
            patch(
                "aegra_api.api.crons._prepare_run",
                new_callable=AsyncMock,
                return_value=("run-001", mock_run, Mock()),
            ) as mock_prepare,
            patch("aegra_api.api.crons.schedule_background_cleanup") as mock_schedule,
        ):
            result = await _trigger_first_run(mock_session, cron, mock_user)

        assert result is mock_run
        mock_prepare.assert_awaited_once()
        assert mock_prepare.await_args.args[1] == "eph-thread-1"
        mock_schedule.assert_called_once_with("run-001", "eph-thread-1", mock_user.identity)

    @pytest.mark.asyncio
    async def test_skips_cleanup_for_thread_bound_cron(
        self, mock_user: User, mock_session: AsyncMock, mock_run: Run
    ) -> None:
        cron = _make_cron(thread_id="thread-bound-1")

        with (
            patch(
                "aegra_api.api.crons._prepare_run",
                new_callable=AsyncMock,
                return_value=("run-001", mock_run, Mock()),
            ),
            patch("aegra_api.api.crons.schedule_background_cleanup") as mock_schedule,
        ):
            await _trigger_first_run(mock_session, cron, mock_user)

        mock_schedule.assert_not_called()

    @pytest.mark.asyncio
    async def test_skips_cleanup_when_keep_requested(
        self, mock_user: User, mock_session: AsyncMock, mock_run: Run
    ) -> None:
        cron = _make_cron(thread_id=None, on_run_completed="keep")

        with (
            patch("aegra_api.api.crons.uuid4", return_value="eph-thread-keep"),
            patch(
                "aegra_api.api.crons._prepare_run",
                new_callable=AsyncMock,
                return_value=("run-001", mock_run, Mock()),
            ),
            patch("aegra_api.api.crons.schedule_background_cleanup") as mock_schedule,
        ):
            await _trigger_first_run(mock_session, cron, mock_user)

        mock_schedule.assert_not_called()

    @pytest.mark.asyncio
    async def test_deletes_ephemeral_thread_when_initial_run_setup_fails(
        self, mock_user: User, mock_session: AsyncMock
    ) -> None:
        cron = _make_cron(thread_id=None, on_run_completed=None)

        with (
            patch("aegra_api.api.crons.uuid4", return_value="eph-thread-fail"),
            patch(
                "aegra_api.api.crons._prepare_run",
                new_callable=AsyncMock,
                side_effect=RuntimeError("boom"),
            ),
            patch("aegra_api.api.crons.delete_thread_by_id", new_callable=AsyncMock) as mock_delete,
            pytest.raises(RuntimeError, match="boom"),
        ):
            await _trigger_first_run(mock_session, cron, mock_user)

        mock_delete.assert_awaited_once_with("eph-thread-fail", mock_user.identity)


@contextmanager
def _patch_handle_event(**kwargs: Any) -> Iterator[AsyncMock]:
    """One mock for both modules the cron-create chain dispatches from."""
    mock = AsyncMock(**{"return_value": None, **kwargs})
    with (
        patch("aegra_api.api.crons.handle_event", mock),
        patch("aegra_api.services.run_preparation.handle_event", mock),
    ):
        yield mock


class TestAuthorizeCronCreate:
    """Regression tests for the multi-resource auth chain on cron creation.

    Spec contract: cron creation must dispatch ``crons.create`` plus the
    underlying ``assistants.read`` and either ``threads.read`` (thread-bound)
    or ``threads.search`` (stateless). A handler can deny at any layer.
    """

    @pytest.fixture
    def user(self) -> User:
        return User(identity="alice", scopes=[])

    @pytest.fixture
    def request_body(self) -> CronCreate:
        return CronCreate(input={"q": 1}, assistant_id="agent-1", schedule="*/5 * * * *")

    @pytest.mark.asyncio
    async def test_stateless_create_fires_full_chain(self, user: User, request_body: CronCreate) -> None:
        with _patch_handle_event() as mock_handle:
            await _authorize_cron_create(user, request_body, thread_id=None, session=AsyncMock())

        # crons.create, assistants.read, threads.search, then the run the cron fires.
        assert mock_handle.await_count == 4
        contexts = [call.args[0] for call in mock_handle.await_args_list]
        values = [call.args[1] for call in mock_handle.await_args_list]

        assert (contexts[0].resource, contexts[0].action) == ("crons", "create")
        assert (contexts[1].resource, contexts[1].action) == ("assistants", "read")
        assert (contexts[2].resource, contexts[2].action) == ("threads", "search")

        assert (contexts[3].resource, contexts[3].action) == ("threads", "create_run")

        assert values[1] == {"assistant_id": "agent-1"}
        assert values[2] == {}
        assert values[3]["thread_id"] is None

    @pytest.mark.asyncio
    async def test_thread_bound_create_fires_threads_read_instead_of_search(
        self, user: User, request_body: CronCreate
    ) -> None:
        with _patch_handle_event() as mock_handle:
            await _authorize_cron_create(user, request_body, thread_id="t-42", session=AsyncMock())

        assert mock_handle.await_count == 4
        contexts = [call.args[0] for call in mock_handle.await_args_list]
        values = [call.args[1] for call in mock_handle.await_args_list]

        assert (contexts[0].resource, contexts[0].action) == ("crons", "create")
        assert (contexts[1].resource, contexts[1].action) == ("assistants", "read")
        assert (contexts[2].resource, contexts[2].action) == ("threads", "read")

        # Crons.create value carries thread_id; threads.read value targets that thread.
        assert values[0]["thread_id"] == "t-42"
        assert values[2] == {"thread_id": "t-42"}
        assert (contexts[3].resource, contexts[3].action) == ("threads", "create_run")
        assert values[3]["thread_id"] == "t-42"

    @pytest.mark.asyncio
    async def test_chain_stops_when_assistants_read_denies(self, user: User, request_body: CronCreate) -> None:
        """A 403 from assistants.read must short-circuit before threads.read fires."""
        from fastapi import HTTPException

        async def fake_handle(ctx, _value: dict[str, object]) -> None:
            if ctx.resource == "assistants":
                raise HTTPException(status_code=403, detail="denied")

        with (
            _patch_handle_event(side_effect=fake_handle) as mock_handle,
            pytest.raises(HTTPException) as exc_info,
        ):
            await _authorize_cron_create(user, request_body, thread_id="t-42", session=AsyncMock())

        assert exc_info.value.status_code == 403
        # Only crons.create and assistants.read should have run.
        assert mock_handle.await_count == 2


class TestCreateCronAtomic:
    @pytest.mark.asyncio
    async def test_failed_first_run_rolls_back_before_deleting_the_cron(self) -> None:
        # The gate's 409 leaves the thread update of the failed run setup pending on the request
        # session (and a DB error leaves it failed): delete the committed cron on a clean session.
        session = AsyncMock()
        service = AsyncMock()
        service.create_cron.return_value = SimpleNamespace(cron_id="cron-1", thread_id="t1")
        order = Mock()
        order.attach_mock(session.rollback, "rollback")
        order.attach_mock(service.delete_cron, "delete_cron")
        request = Mock(enabled=True)

        with (
            patch("aegra_api.api.crons._trigger_first_run", new_callable=AsyncMock, side_effect=RuntimeError("409")),
            pytest.raises(RuntimeError),
        ):
            await _create_cron_atomic(request, User(identity="u"), service, session, thread_id="t1")

        assert [c[0] for c in order.mock_calls] == ["rollback", "delete_cron"]
        service.delete_cron.assert_awaited_once_with("cron-1", "u")

    @staticmethod
    def _session_expiring(cron: "_ExpiringCron") -> AsyncMock:
        session = AsyncMock()
        session.rollback.side_effect = cron.expire
        return session

    @pytest.mark.asyncio
    async def test_failed_first_run_deletes_the_cron_the_rollback_expired(self) -> None:
        cron = _ExpiringCron()
        service = AsyncMock()
        service.create_cron.return_value = cron
        first_run_error = RuntimeError("409")

        with (
            patch("aegra_api.api.crons._trigger_first_run", new_callable=AsyncMock, side_effect=first_run_error),
            pytest.raises(RuntimeError) as exc_info,
        ):
            await _create_cron_atomic(Mock(enabled=True), User(identity="u"), service, self._session_expiring(cron))

        assert exc_info.value is first_run_error
        service.delete_cron.assert_awaited_once_with("cron-1", "u")

    @pytest.mark.asyncio
    async def test_failed_cleanup_still_raises_the_first_run_error(self) -> None:
        cron = _ExpiringCron()
        service = AsyncMock()
        service.create_cron.return_value = cron
        service.delete_cron.side_effect = OSError("database is down")
        first_run_error = RuntimeError("409")

        with (
            patch("aegra_api.api.crons._trigger_first_run", new_callable=AsyncMock, side_effect=first_run_error),
            patch("aegra_api.api.crons.logger") as mock_logger,
            pytest.raises(RuntimeError) as exc_info,
        ):
            await _create_cron_atomic(Mock(enabled=True), User(identity="u"), service, self._session_expiring(cron))

        assert exc_info.value is first_run_error
        assert mock_logger.exception.call_args.kwargs == {"cron_id": "cron-1"}


class _ExpiringCron:
    """Stands in for the saved ORM row: a rollback expires it, and reading it afterwards fails
    the way an expired attribute does outside an awaited database call."""

    thread_id = "t1"

    def __init__(self) -> None:
        self._expired = False

    def expire(self) -> None:
        self._expired = True

    @property
    def cron_id(self) -> str:
        if self._expired:
            raise AssertionError("cron.cron_id read after the session rollback expired the row")
        return "cron-1"


class TestUpdateCronAuthorization:
    """A cron the update leaves able to fire is authorized like a new one."""

    @pytest.fixture
    def user(self) -> User:
        return User(identity="alice", scopes=[])

    @staticmethod
    def _service(*, enabled: bool, thread_id: str | None = "t-42") -> Mock:
        stored = SimpleNamespace(
            assistant_id="agent-1", thread_id=thread_id, payload={"input": {"q": 1}}, enabled=enabled
        )
        return Mock(get_owned_cron=AsyncMock(return_value=stored), update_cron=AsyncMock(return_value="updated"))

    @staticmethod
    def _events(mock_handle: AsyncMock) -> list[tuple[str, str]]:
        return [(call.args[0].resource, call.args[0].action) for call in mock_handle.await_args_list]

    @pytest.mark.asyncio
    async def test_enabling_a_cron_rechecks_its_assistant_and_thread(self, user: User) -> None:
        service = self._service(enabled=False)

        with _patch_handle_event() as mock_handle:
            result = await update_cron("cron-1", CronUpdate(enabled=True), user=user, service=service)

        assert result == "updated"
        assert self._events(mock_handle) == [
            ("crons", "update"),
            ("assistants", "read"),
            ("threads", "read"),
            ("threads", "create_run"),
        ]
        assert mock_handle.await_args_list[2].args[1] == {"thread_id": "t-42"}

    @pytest.mark.asyncio
    async def test_disabling_a_cron_only_dispatches_crons_update(self, user: User) -> None:
        service = self._service(enabled=True)

        with _patch_handle_event() as mock_handle:
            await update_cron("cron-1", CronUpdate(enabled=False), user=user, service=service)

        assert self._events(mock_handle) == [("crons", "update")]
        service.update_cron.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_assistants_read_denial_stops_the_update(self, user: User) -> None:
        from fastapi import HTTPException

        async def deny_assistant(ctx: Any, _value: dict[str, object]) -> None:
            if ctx.resource == "assistants":
                raise HTTPException(status_code=403, detail="denied")

        service = self._service(enabled=False, thread_id=None)

        with _patch_handle_event(side_effect=deny_assistant), pytest.raises(HTTPException) as exc_info:
            await update_cron("cron-1", CronUpdate(enabled=True), user=user, service=service)

        assert exc_info.value.status_code == 403
        service.update_cron.assert_not_awaited()
