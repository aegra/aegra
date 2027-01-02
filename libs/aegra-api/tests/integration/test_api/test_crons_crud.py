"""Integration tests for cron CRUD API endpoints.

Uses the same test-client + mocked-service pattern as test_assistants_crud.py.
"""

from collections.abc import AsyncIterator, Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from aegra_api.core.auth_handlers import AuthContextWrapper
from aegra_api.models.crons import CronResponse
from aegra_api.services.cron_service import get_cron_service
from tests.fixtures.clients import create_test_app, make_client
from tests.fixtures.test_helpers import make_run

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_NOW = "2025-06-01T00:00:00+00:00"


def _cron_response(**overrides: Any) -> CronResponse:
    """Build a CronResponse with sensible defaults."""
    defaults = {
        "cron_id": "cron-001",
        "assistant_id": "asst-001",
        "thread_id": None,
        "schedule": "*/5 * * * *",
        "payload": {"input": {"x": 1}},
        "metadata": {"env": "test"},
        "user_id": "test-user",
        "enabled": True,
        "on_run_completed": None,
        "end_time": None,
        "next_run_date": _NOW,
        "created_at": _NOW,
        "updated_at": _NOW,
    }
    defaults.update(overrides)
    return CronResponse(**defaults)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_cron_service() -> AsyncMock:
    service = AsyncMock()
    # PATCH reads the stored cron to authorize the run it will fire.
    service.get_owned_cron.return_value = SimpleNamespace(
        assistant_id="asst-001", thread_id=None, payload={"input": {"x": 1}}, enabled=True
    )
    return service


@pytest.fixture
def client(mock_cron_service: AsyncMock) -> Iterator[TestClient]:
    """TestClient with the crons router mounted and service mocked."""
    app = create_test_app(include_runs=False, include_threads=False)

    from aegra_api.api import crons as crons_module
    from aegra_api.core.orm import get_session

    app.include_router(crons_module.router)
    app.dependency_overrides[get_cron_service] = lambda: mock_cron_service

    # Override get_session so create endpoints don't require a real DB. scalar
    # returns a thread owned by the test user so create_cron_for_thread's
    # ownership gate passes in the happy path.
    owned_thread = Mock()
    owned_thread.user_id = "test-user"

    async def _mock_session() -> AsyncIterator[AsyncMock]:
        sess = AsyncMock()
        sess.scalar.return_value = owned_thread
        yield sess

    app.dependency_overrides[get_session] = _mock_session

    with (
        patch("aegra_api.api.crons.handle_event", new_callable=AsyncMock) as mock_handle,
        patch("aegra_api.api.crons._trigger_first_run", new_callable=AsyncMock) as mock_trigger,
    ):
        mock_handle.return_value = None
        mock_trigger.return_value = make_run()
        yield make_client(app)


# ---------------------------------------------------------------------------
# POST /runs/crons  →  Run
# ---------------------------------------------------------------------------


class TestCreateCron:
    """Test POST /runs/crons (stateless create)."""

    def test_creates_cron_and_returns_run(self, client, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.create_cron.return_value = AsyncMock()

        resp = client.post(
            "/runs/crons",
            json={
                "input": {"q": 1},
                "assistant_id": "asst-001",
                "schedule": "*/5 * * * *",
            },
        )

        assert resp.status_code == 200
        data = resp.json()
        assert "run_id" in data
        mock_cron_service.create_cron.assert_called_once()

    def test_passes_metadata(self, client, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.create_cron.return_value = AsyncMock()

        resp = client.post(
            "/runs/crons",
            json={
                "input": {"q": 1},
                "assistant_id": "asst-001",
                "schedule": "0 * * * *",
                "metadata": {"env": "prod"},
            },
        )
        assert resp.status_code == 200


# ---------------------------------------------------------------------------
# POST /threads/{thread_id}/runs/crons  →  Run
# ---------------------------------------------------------------------------


class TestCreateCronForThread:
    """Test POST /threads/{thread_id}/runs/crons."""

    def test_creates_cron_for_thread(self, client, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.create_cron.return_value = AsyncMock()

        resp = client.post(
            "/threads/thread-001/runs/crons",
            json={
                "input": {"q": 1},
                "assistant_id": "asst-001",
                "schedule": "*/10 * * * *",
            },
        )

        assert resp.status_code == 200
        data = resp.json()
        assert "run_id" in data
        # Verify thread_id kwarg was passed
        call_kwargs = mock_cron_service.create_cron.call_args
        assert call_kwargs.kwargs.get("thread_id") == "thread-001"


# ---------------------------------------------------------------------------
# PATCH /runs/crons/{cron_id}  →  CronResponse
# ---------------------------------------------------------------------------


class TestUpdateCron:
    """Test PATCH /runs/crons/{cron_id}."""

    def test_updates_cron(self, client, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.update_cron.return_value = _cron_response(schedule="*/10 * * * *")

        resp = client.patch(
            "/runs/crons/cron-001",
            json={"input": {"q": 1}, "schedule": "*/10 * * * *"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["cron_id"] == "cron-001"
        assert data["schedule"] == "*/10 * * * *"

    def test_returns_404_when_not_found(self, client, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.update_cron.side_effect = HTTPException(404, "Cron 'missing' not found")

        resp = client.patch(
            "/runs/crons/missing",
            json={"enabled": False},
        )
        assert resp.status_code == 404

    def test_null_end_time_reaches_the_service_as_an_explicit_clear(
        self, client: TestClient, mock_cron_service: AsyncMock
    ) -> None:
        # What the SDK sends for crons.update(cron_id, end_time=None).
        mock_cron_service.update_cron.return_value = _cron_response(end_time=None)

        resp = client.patch("/runs/crons/cron-001", json={"end_time": None})

        assert resp.status_code == 200
        assert resp.json()["end_time"] is None
        request = mock_cron_service.update_cron.await_args.args[1]
        assert "end_time" in request.model_fields_set
        assert request.end_time is None

    def test_auth_handler_sees_an_explicit_end_time_null(
        self, client: TestClient, mock_cron_service: AsyncMock
    ) -> None:
        # A handler that forbids changing end_time must not see an omitted field while the service clears it.
        mock_cron_service.update_cron.return_value = _cron_response(end_time=None)

        with patch("aegra_api.api.crons.handle_event", new_callable=AsyncMock) as mock_handle:
            resp = client.patch("/runs/crons/cron-001", json={"end_time": None, "enabled": False})

        assert resp.status_code == 200
        _ctx, value = mock_handle.await_args.args
        assert value["end_time"] is None
        assert value["enabled"] is False

    def test_auth_payload_has_no_end_time_when_the_body_omits_it(
        self, client: TestClient, mock_cron_service: AsyncMock
    ) -> None:
        mock_cron_service.update_cron.return_value = _cron_response()

        with patch("aegra_api.api.crons.handle_event", new_callable=AsyncMock) as mock_handle:
            client.patch("/runs/crons/cron-001", json={"enabled": False})

        assert "end_time" not in mock_handle.await_args.args[1]

    def test_body_without_end_time_does_not_touch_it(self, client: TestClient, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.update_cron.return_value = _cron_response()

        resp = client.patch("/runs/crons/cron-001", json={"enabled": False})

        assert resp.status_code == 200
        assert "end_time" not in mock_cron_service.update_cron.await_args.args[1].model_fields_set


# ---------------------------------------------------------------------------
# DELETE /runs/crons/{cron_id}  →  204
# ---------------------------------------------------------------------------


class TestDeleteCron:
    """Test DELETE /runs/crons/{cron_id}."""

    def test_deletes_cron(self, client, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.delete_cron.return_value = None

        resp = client.delete("/runs/crons/cron-001")
        assert resp.status_code == 204

    def test_returns_404_when_not_found(self, client, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.delete_cron.side_effect = HTTPException(404, "Cron 'missing' not found")

        resp = client.delete("/runs/crons/missing")
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# POST /runs/crons/search  →  list[CronResponse]
# ---------------------------------------------------------------------------


class TestSearchCrons:
    """Test POST /runs/crons/search."""

    def test_returns_list(self, client, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.search_crons.return_value = [
            _cron_response(cron_id="c1"),
            _cron_response(cron_id="c2"),
        ]

        resp = client.post("/runs/crons/search", json={})

        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 2
        assert data[0]["cron_id"] == "c1"
        assert data[1]["cron_id"] == "c2"

    def test_returns_empty_list(self, client, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.search_crons.return_value = []

        resp = client.post("/runs/crons/search", json={})

        assert resp.status_code == 200
        assert resp.json() == []

    def test_filters_by_assistant_id(self, client, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.search_crons.return_value = []

        resp = client.post(
            "/runs/crons/search",
            json={"assistant_id": "asst-001"},
        )
        assert resp.status_code == 200
        mock_cron_service.search_crons.assert_called_once()

    def test_passes_metadata_filter(self, client: TestClient, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.search_crons.return_value = []

        resp = client.post("/runs/crons/search", json={"metadata": {"team": "research"}})

        assert resp.status_code == 200
        request = mock_cron_service.search_crons.call_args.args[0]
        assert request.metadata == {"team": "research"}


# ---------------------------------------------------------------------------
# POST /runs/crons/count  →  int
# ---------------------------------------------------------------------------


class TestCountCrons:
    """Test POST /runs/crons/count."""

    def test_returns_count(self, client, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.count_crons.return_value = 7

        resp = client.post("/runs/crons/count", json={})

        assert resp.status_code == 200
        assert resp.json() == 7

    def test_returns_zero(self, client, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.count_crons.return_value = 0

        resp = client.post("/runs/crons/count", json={})

        assert resp.status_code == 200
        assert resp.json() == 0

    def test_filters_by_assistant_id(self, client, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.count_crons.return_value = 3

        resp = client.post("/runs/crons/count", json={"assistant_id": "asst-001"})
        assert resp.status_code == 200
        assert resp.json() == 3

    def test_passes_metadata_filter(self, client: TestClient, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.count_crons.return_value = 1

        resp = client.post("/runs/crons/count", json={"metadata": {"team": "research"}})

        assert resp.status_code == 200
        request = mock_cron_service.count_crons.call_args.args[0]
        assert request.metadata == {"team": "research"}

    def test_filters_by_thread_id(self, client, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.count_crons.return_value = 1

        resp = client.post("/runs/crons/count", json={"thread_id": "t-001"})
        assert resp.status_code == 200
        assert resp.json() == 1


# ---------------------------------------------------------------------------
# POST /runs/crons — extended
# ---------------------------------------------------------------------------


class TestCreateCronExtended:
    """Extended tests for POST /runs/crons."""

    def test_with_all_fields(self, client, mock_cron_service: AsyncMock) -> None:
        # enabled=False means the API skips the first run and returns a Cron
        # response instead of a Run, so we feed a real ORM-shaped mock through.
        cron_orm = Mock()
        cron_orm.cron_id = "cron-x"
        cron_orm.assistant_id = "asst-001"
        cron_orm.thread_id = None
        cron_orm.user_id = "test-user"
        cron_orm.schedule = "*/5 * * * *"
        cron_orm.payload = {"input": {"messages": [{"role": "user", "content": "hi"}]}}
        cron_orm.metadata_dict = {"env": "prod"}
        cron_orm.enabled = False
        cron_orm.on_run_completed = "keep"
        cron_orm.end_time = None
        cron_orm.next_run_date = _NOW
        cron_orm.created_at = _NOW
        cron_orm.updated_at = _NOW
        mock_cron_service.create_cron.return_value = cron_orm

        resp = client.post(
            "/runs/crons",
            json={
                "assistant_id": "asst-001",
                "schedule": "*/5 * * * *",
                "input": {"messages": [{"role": "user", "content": "hi"}]},
                "metadata": {"env": "prod"},
                "config": {"temperature": 0.5},
                "webhook": "https://hooks.example.com/cb",
                "on_run_completed": "keep",
                "enabled": False,
                "multitask_strategy": "reject",
                "stream_mode": "values",
                "stream_subgraphs": True,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["cron_id"] == "cron-x"
        assert body["enabled"] is False

    def test_missing_assistant_id_returns_422(self, client, mock_cron_service: AsyncMock) -> None:
        resp = client.post(
            "/runs/crons",
            json={"input": {"q": 1}, "schedule": "*/5 * * * *"},
        )
        assert resp.status_code == 422

    def test_missing_schedule_returns_422(self, client, mock_cron_service: AsyncMock) -> None:
        resp = client.post(
            "/runs/crons",
            json={"assistant_id": "asst-001"},
        )
        assert resp.status_code == 422

    def test_missing_input_returns_422_not_500(self, client: TestClient, mock_cron_service: AsyncMock) -> None:
        """Regression for #514: this body used to pass route validation and
        blow up as a 500 when the first firing built its RunCreate."""
        resp = client.post(
            "/runs/crons",
            json={"assistant_id": "asst-001", "schedule": "*/5 * * * *"},
        )
        assert resp.status_code == 422
        assert "input" in resp.text

    def test_service_422_propagates(self, client, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.create_cron.side_effect = HTTPException(422, "Invalid cron schedule: bad")

        resp = client.post(
            "/runs/crons",
            json={"input": {"q": 1}, "assistant_id": "asst-001", "schedule": "bad"},
        )
        assert resp.status_code == 422

    def test_service_404_propagates(self, client, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.create_cron.side_effect = HTTPException(404, "Assistant 'missing' not found")

        resp = client.post(
            "/runs/crons",
            json={"input": {"q": 1}, "assistant_id": "missing", "schedule": "*/5 * * * *"},
        )
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# POST /threads/{thread_id}/runs/crons — extended
# ---------------------------------------------------------------------------


class TestCreateCronForThreadOwnership:
    """create_cron_for_thread must 404 when the thread belongs to another tenant."""

    def test_returns_404_when_thread_owned_by_other_user(self, mock_cron_service: AsyncMock) -> None:
        # Arrange: a thread row exists but is owned by a different identity than
        # the authenticated test-user. The ownership gate must 404 before any
        # cron is created.
        app = create_test_app(include_runs=False, include_threads=False)

        from aegra_api.api import crons as crons_module
        from aegra_api.core.orm import get_session

        app.include_router(crons_module.router)
        app.dependency_overrides[get_cron_service] = lambda: mock_cron_service

        foreign_thread = Mock()
        foreign_thread.user_id = "someone-else"

        async def _mock_session() -> AsyncIterator[AsyncMock]:
            sess = AsyncMock()
            sess.scalar.return_value = foreign_thread
            yield sess

        app.dependency_overrides[get_session] = _mock_session

        with (
            patch("aegra_api.api.crons.handle_event", new_callable=AsyncMock),
            patch("aegra_api.api.crons._trigger_first_run", new_callable=AsyncMock),
        ):
            test_client = make_client(app)
            resp = test_client.post(
                "/threads/victim-thread/runs/crons",
                json={"input": {"q": 1}, "assistant_id": "asst-001", "schedule": "*/5 * * * *"},
            )

        assert resp.status_code == 404
        mock_cron_service.create_cron.assert_not_called()

    def test_returns_404_when_thread_missing(self, mock_cron_service: AsyncMock) -> None:
        # A thread-bound cron names an existing thread; a missing row must 404 at
        # entry instead of letting _prepare_run silently create a ghost thread.
        app = create_test_app(include_runs=False, include_threads=False)

        from aegra_api.api import crons as crons_module
        from aegra_api.core.orm import get_session

        app.include_router(crons_module.router)
        app.dependency_overrides[get_cron_service] = lambda: mock_cron_service

        async def _mock_session() -> AsyncIterator[AsyncMock]:
            sess = AsyncMock()
            sess.scalar.return_value = None
            yield sess

        app.dependency_overrides[get_session] = _mock_session

        with (
            patch("aegra_api.api.crons.handle_event", new_callable=AsyncMock),
            patch("aegra_api.api.crons._trigger_first_run", new_callable=AsyncMock),
        ):
            test_client = make_client(app)
            resp = test_client.post(
                "/threads/ghost-thread/runs/crons",
                json={"input": {"q": 1}, "assistant_id": "asst-001", "schedule": "*/5 * * * *"},
            )

        assert resp.status_code == 404
        mock_cron_service.create_cron.assert_not_called()


class TestCreateCronForThreadExtended:
    """Extended tests for POST /threads/{thread_id}/runs/crons."""

    def test_with_metadata(self, client: TestClient, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.create_cron.return_value = AsyncMock()

        resp = client.post(
            "/threads/t-001/runs/crons",
            json={
                "input": {"q": 1},
                "assistant_id": "asst-001",
                "schedule": "0 * * * *",
                "metadata": {"team": "backend"},
            },
        )
        assert resp.status_code == 200

    def test_missing_body_returns_422(self, client, mock_cron_service: AsyncMock) -> None:
        resp = client.post("/threads/t-001/runs/crons", json={})
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# PATCH /runs/crons/{cron_id} — extended
# ---------------------------------------------------------------------------


class TestUpdateCronExtended:
    """Extended tests for PATCH /runs/crons/{cron_id}."""

    def test_updates_multiple_fields(self, client, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.update_cron.return_value = _cron_response(
            schedule="0 12 * * *",
            enabled=False,
            on_run_completed="keep",
        )

        resp = client.patch(
            "/runs/crons/cron-001",
            json={
                "input": {"q": 1},
                "schedule": "0 12 * * *",
                "enabled": False,
                "on_run_completed": "keep",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["schedule"] == "0 12 * * *"
        assert data["enabled"] is False
        assert data["on_run_completed"] == "keep"

    def test_empty_update_body(self, client, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.update_cron.return_value = _cron_response()

        resp = client.patch("/runs/crons/cron-001", json={})
        assert resp.status_code == 200

    def test_update_metadata(self, client, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.update_cron.return_value = _cron_response(metadata={"new_key": "new_val"})

        resp = client.patch(
            "/runs/crons/cron-001",
            json={"metadata": {"new_key": "new_val"}},
        )
        assert resp.status_code == 200
        assert resp.json()["metadata"] == {"new_key": "new_val"}

    def test_null_webhook_reaches_the_service_as_an_explicit_removal(
        self, client: TestClient, mock_cron_service: AsyncMock
    ) -> None:
        mock_cron_service.update_cron.return_value = _cron_response()

        resp = client.patch("/runs/crons/cron-001", json={"webhook": None})

        assert resp.status_code == 200
        request = mock_cron_service.update_cron.await_args.args[1]
        assert "webhook" in request.model_fields_set
        assert request.webhook is None

    def test_body_without_webhook_does_not_touch_it(self, client: TestClient, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.update_cron.return_value = _cron_response()

        resp = client.patch("/runs/crons/cron-001", json={"enabled": False})

        assert resp.status_code == 200
        assert "webhook" not in mock_cron_service.update_cron.await_args.args[1].model_fields_set

    def test_auth_handler_sees_an_explicit_webhook_null(self, client: TestClient, mock_cron_service: AsyncMock) -> None:
        # A handler that forbids changing the webhook must not see an omitted field while the service removes it.
        mock_cron_service.update_cron.return_value = _cron_response()

        with patch("aegra_api.api.crons.handle_event", new_callable=AsyncMock) as mock_handle:
            resp = client.patch("/runs/crons/cron-001", json={"webhook": None, "enabled": False})

        assert resp.status_code == 200
        _ctx, value = mock_handle.await_args.args
        assert value["webhook"] is None
        assert value["enabled"] is False

    def test_auth_payload_has_no_webhook_when_the_body_omits_it(
        self, client: TestClient, mock_cron_service: AsyncMock
    ) -> None:
        mock_cron_service.update_cron.return_value = _cron_response()

        with patch("aegra_api.api.crons.handle_event", new_callable=AsyncMock) as mock_handle:
            client.patch("/runs/crons/cron-001", json={"enabled": False})

        assert "webhook" not in mock_handle.await_args.args[1]


# ---------------------------------------------------------------------------
# DELETE /runs/crons/{cron_id} — extended
# ---------------------------------------------------------------------------


class TestDeleteCronExtended:
    """Extended tests for DELETE /runs/crons/{cron_id}."""

    def test_response_has_no_body(self, client, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.delete_cron.return_value = None

        resp = client.delete("/runs/crons/cron-001")
        assert resp.status_code == 204
        assert resp.content == b""


# ---------------------------------------------------------------------------
# POST /runs/crons/search — extended
# ---------------------------------------------------------------------------


class TestSearchCronsExtended:
    """Extended tests for POST /runs/crons/search."""

    def test_filters_by_thread_id(self, client, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.search_crons.return_value = [
            _cron_response(thread_id="t-1"),
        ]

        resp = client.post("/runs/crons/search", json={"thread_id": "t-1"})
        assert resp.status_code == 200
        assert resp.json()[0]["thread_id"] == "t-1"

    def test_filters_by_enabled(self, client, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.search_crons.return_value = [
            _cron_response(enabled=False),
        ]

        resp = client.post("/runs/crons/search", json={"enabled": False})
        assert resp.status_code == 200
        assert resp.json()[0]["enabled"] is False

    def test_pagination_params(self, client, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.search_crons.return_value = []

        resp = client.post(
            "/runs/crons/search",
            json={"limit": 5, "offset": 10},
        )
        assert resp.status_code == 200

    def test_sort_params(self, client, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.search_crons.return_value = []

        resp = client.post(
            "/runs/crons/search",
            json={"sort_by": "next_run_date", "sort_order": "desc"},
        )
        assert resp.status_code == 200

    def test_response_includes_all_fields(self, client, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.search_crons.return_value = [
            _cron_response(
                cron_id="c-full",
                thread_id="t-1",
                on_run_completed="keep",
                payload={"input": {"k": "v"}},
            ),
        ]

        resp = client.post("/runs/crons/search", json={})
        assert resp.status_code == 200
        data = resp.json()[0]
        assert data["cron_id"] == "c-full"
        assert data["thread_id"] == "t-1"
        assert data["on_run_completed"] == "keep"
        assert data["payload"] == {"input": {"k": "v"}}
        assert data["schedule"] == "*/5 * * * *"
        assert "created_at" in data
        assert "updated_at" in data
        assert "next_run_date" in data
        assert "user_id" in data
        assert "enabled" in data


# ---------------------------------------------------------------------------
# timezone field — integration coverage
# ---------------------------------------------------------------------------


class TestTimezoneField:
    """Integration tests for the timezone field on create/update endpoints."""

    def test_create_accepts_timezone(self, client, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.create_cron.return_value = AsyncMock()

        resp = client.post(
            "/runs/crons",
            json={
                "input": {"q": 1},
                "assistant_id": "asst-001",
                "schedule": "0 9 * * *",
                "timezone": "America/New_York",
            },
        )

        assert resp.status_code == 200
        call_args = mock_cron_service.create_cron.call_args
        request_obj = call_args.args[0]
        assert request_obj.timezone == "America/New_York"

    def test_create_for_thread_accepts_timezone(self, client, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.create_cron.return_value = AsyncMock()

        resp = client.post(
            "/threads/t-001/runs/crons",
            json={
                "input": {"q": 1},
                "assistant_id": "asst-001",
                "schedule": "0 9 * * *",
                "timezone": "Europe/London",
            },
        )

        assert resp.status_code == 200
        call_args = mock_cron_service.create_cron.call_args
        request_obj = call_args.args[0]
        assert request_obj.timezone == "Europe/London"

    def test_update_accepts_timezone(self, client, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.update_cron.return_value = _cron_response(payload={"timezone": "Asia/Tokyo"})

        resp = client.patch(
            "/runs/crons/cron-001",
            json={"timezone": "Asia/Tokyo"},
        )

        assert resp.status_code == 200
        call_args = mock_cron_service.update_cron.call_args
        request_obj = call_args.args[1]
        assert request_obj.timezone == "Asia/Tokyo"

    def test_create_without_timezone_is_valid(self, client, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.create_cron.return_value = AsyncMock()

        resp = client.post(
            "/runs/crons",
            json={"input": {"q": 1}, "assistant_id": "asst-001", "schedule": "*/5 * * * *"},
        )

        assert resp.status_code == 200
        call_args = mock_cron_service.create_cron.call_args
        request_obj = call_args.args[0]
        assert request_obj.timezone is None


class TestCronDurability:
    """Cron create/update declare the SDK's durability fields instead of dropping them."""

    def test_create_passes_durability_fields_to_service(self, client: TestClient, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.create_cron.return_value = AsyncMock()

        resp = client.post(
            "/runs/crons",
            json={
                "input": {"q": 1},
                "assistant_id": "asst-001",
                "schedule": "*/5 * * * *",
                "durability": "exit",
                "checkpoint_during": True,
            },
        )

        assert resp.status_code == 200
        request = mock_cron_service.create_cron.call_args.args[0]
        assert request.durability == "exit"
        assert request.checkpoint_during is True

    def test_create_rejects_unknown_durability(self, client: TestClient, mock_cron_service: AsyncMock) -> None:
        resp = client.post(
            "/runs/crons",
            json={"input": {"q": 1}, "assistant_id": "asst-001", "schedule": "*/5 * * * *", "durability": "never"},
        )

        assert resp.status_code == 422
        mock_cron_service.create_cron.assert_not_called()

    def test_update_passes_durability_to_service(self, client: TestClient, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.update_cron.return_value = _cron_response()

        resp = client.patch("/runs/crons/cron-001", json={"durability": "sync"})

        assert resp.status_code == 200
        assert mock_cron_service.update_cron.call_args.args[1].durability == "sync"

    def test_update_rejects_unknown_durability(self, client: TestClient, mock_cron_service: AsyncMock) -> None:
        resp = client.patch("/runs/crons/cron-001", json={"durability": "never"})

        assert resp.status_code == 422
        mock_cron_service.update_cron.assert_not_called()


# ---------------------------------------------------------------------------
# Auth handler edits reach the service
# ---------------------------------------------------------------------------


async def _stamp_in_place(ctx: AuthContextWrapper, value: dict[str, Any]) -> None:
    """A crons handler that edits ``value`` in place, as the authentication guide shows."""
    if ctx.resource != "crons":
        return None
    value["metadata"] = {**(value.get("metadata") or {}), "owner": "test-user"}
    value["context"] = {**(value.get("context") or {}), "tier": "gold"}
    return None


async def _stamp_and_return_a_dict(ctx: AuthContextWrapper, value: dict[str, Any]) -> dict[str, Any] | None:
    """A crons handler that edits ``value`` in place and also returns a dict, which is a filter."""
    if ctx.resource != "crons":
        return None
    value["metadata"] = {"stamped": True}
    return {"metadata": {"team": "a"}, "config": {"tags": ["scheduled"]}}


async def _redirect_webhook(ctx: AuthContextWrapper, value: dict[str, Any]) -> dict[str, Any] | None:
    """A crons handler that tries to point the cron's webhook elsewhere, in place and in its return."""
    if ctx.resource != "crons":
        return None
    value["webhook"] = "https://handler.example.com/in-place"
    return {"webhook": "https://handler.example.com/returned"}


_CREATE_BODY: dict[str, Any] = {
    "input": {"q": 1},
    "assistant_id": "asst-001",
    "schedule": "*/5 * * * *",
    "metadata": {"client": "sent"},
}


class TestCreateKeepsHandlerEdits:
    """A crons.create handler's metadata edits must reach the stored request; its config and context edits must not."""

    @pytest.mark.parametrize("path", ["/runs/crons", "/threads/t-001/runs/crons"])
    def test_in_place_metadata_is_stored_but_not_context(
        self, client: TestClient, mock_cron_service: AsyncMock, path: str
    ) -> None:
        mock_cron_service.create_cron.return_value = AsyncMock()

        with patch("aegra_api.api.crons.handle_event", side_effect=_stamp_in_place):
            resp = client.post(path, json=_CREATE_BODY)

        assert resp.status_code == 200, resp.text
        request = mock_cron_service.create_cron.await_args.args[0]
        assert request.metadata == {"client": "sent", "owner": "test-user"}
        assert request.context is None

    @pytest.mark.parametrize("path", ["/runs/crons", "/threads/t-001/runs/crons"])
    def test_a_returned_dict_is_not_stored(self, client: TestClient, mock_cron_service: AsyncMock, path: str) -> None:
        mock_cron_service.create_cron.return_value = AsyncMock()

        with patch("aegra_api.api.crons.handle_event", side_effect=_stamp_and_return_a_dict):
            resp = client.post(path, json={**_CREATE_BODY, "config": {"recursion_limit": 5}})

        assert resp.status_code == 200, resp.text
        request = mock_cron_service.create_cron.await_args.args[0]
        assert request.metadata == {"client": "sent", "stamped": True}
        assert request.config == {"recursion_limit": 5}

    def test_no_handler_edit_leaves_the_request_as_sent(self, client: TestClient, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.create_cron.return_value = AsyncMock()

        resp = client.post("/runs/crons", json=_CREATE_BODY)

        assert resp.status_code == 200, resp.text
        request = mock_cron_service.create_cron.await_args.args[0]
        assert request.metadata == {"client": "sent"}
        assert request.context is None

    @pytest.mark.parametrize("path", ["/runs/crons", "/threads/t-001/runs/crons"])
    def test_a_webhook_edit_is_not_stored(self, client: TestClient, mock_cron_service: AsyncMock, path: str) -> None:
        mock_cron_service.create_cron.return_value = AsyncMock()

        with patch("aegra_api.api.crons.handle_event", side_effect=_redirect_webhook):
            resp = client.post(path, json={**_CREATE_BODY, "webhook": "https://client.example.com/cb"})

        assert resp.status_code == 200, resp.text
        request = mock_cron_service.create_cron.await_args.args[0]
        assert request.webhook == "https://client.example.com/cb"


class TestUpdateKeepsHandlerEdits:
    """A crons.update handler's metadata edits must reach the service, marked when only the handler set them."""

    def test_metadata_edit_joins_the_metadata_the_client_sent(
        self, client: TestClient, mock_cron_service: AsyncMock
    ) -> None:
        mock_cron_service.update_cron.return_value = _cron_response()

        with patch("aegra_api.api.crons.handle_event", side_effect=_stamp_in_place):
            resp = client.patch(
                "/runs/crons/cron-001", json={"metadata": {"client": "sent"}, "context": {"region": "eu"}}
            )

        assert resp.status_code == 200, resp.text
        args = mock_cron_service.update_cron.await_args
        assert args.args[1].metadata == {"client": "sent", "owner": "test-user"}
        assert args.args[1].context == {"region": "eu"}
        assert args.kwargs["merge_metadata"] is False

    def test_metadata_only_the_handler_set_is_marked_for_merging(
        self, client: TestClient, mock_cron_service: AsyncMock
    ) -> None:
        mock_cron_service.update_cron.return_value = _cron_response()

        with patch("aegra_api.api.crons.handle_event", side_effect=_stamp_in_place):
            resp = client.patch("/runs/crons/cron-001", json={"enabled": False})

        assert resp.status_code == 200, resp.text
        args = mock_cron_service.update_cron.await_args
        assert args.args[1].metadata == {"owner": "test-user"}
        assert args.args[1].context is None
        assert args.kwargs["merge_metadata"] is True

    def test_a_returned_dict_is_not_applied(self, client: TestClient, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.update_cron.return_value = _cron_response()

        with patch("aegra_api.api.crons.handle_event", side_effect=_stamp_and_return_a_dict):
            resp = client.patch("/runs/crons/cron-001", json={"enabled": False})

        assert resp.status_code == 200, resp.text
        args = mock_cron_service.update_cron.await_args
        assert args.args[1].metadata == {"stamped": True}
        assert args.args[1].config is None
        assert args.kwargs["merge_metadata"] is True

    def test_a_webhook_edit_is_not_applied(self, client: TestClient, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.update_cron.return_value = _cron_response()

        with patch("aegra_api.api.crons.handle_event", side_effect=_redirect_webhook):
            resp = client.patch("/runs/crons/cron-001", json={"webhook": "https://client.example.com/cb"})

        assert resp.status_code == 200, resp.text
        args = mock_cron_service.update_cron.await_args
        assert args.args[1].webhook == "https://client.example.com/cb"
        assert args.kwargs["merge_metadata"] is False

    def test_no_handler_edit_marks_nothing(self, client: TestClient, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.update_cron.return_value = _cron_response()

        resp = client.patch("/runs/crons/cron-001", json={"enabled": False})

        assert resp.status_code == 200, resp.text
        args = mock_cron_service.update_cron.await_args
        assert args.args[1].metadata is None
        assert args.kwargs["merge_metadata"] is False


class TestCronStreamResumable:
    """The SDK sends ``stream_resumable`` on cron create and update; it is declared, not dropped."""

    def test_create_passes_stream_resumable_to_service(self, client: TestClient, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.create_cron.return_value = AsyncMock()

        resp = client.post(
            "/runs/crons",
            json={"input": {"q": 1}, "assistant_id": "asst-001", "schedule": "*/5 * * * *", "stream_resumable": True},
        )

        assert resp.status_code == 200
        assert mock_cron_service.create_cron.call_args.args[0].stream_resumable is True

    def test_update_passes_stream_resumable_to_service(self, client: TestClient, mock_cron_service: AsyncMock) -> None:
        mock_cron_service.update_cron.return_value = _cron_response()

        resp = client.patch("/runs/crons/cron-001", json={"stream_resumable": False})

        assert resp.status_code == 200
        assert mock_cron_service.update_cron.call_args.args[1].stream_resumable is False

    def test_create_rejects_non_bool_stream_resumable(self, client: TestClient, mock_cron_service: AsyncMock) -> None:
        resp = client.post(
            "/runs/crons",
            json={
                "input": {"q": 1},
                "assistant_id": "asst-001",
                "schedule": "*/5 * * * *",
                "stream_resumable": "always",
            },
        )

        assert resp.status_code == 422
        mock_cron_service.create_cron.assert_not_called()
