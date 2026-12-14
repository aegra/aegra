"""Unit tests for run-completion webhook delivery."""

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest
from langchain_core.messages import AIMessage

from aegra_api.core.active_runs import RunAttempt
from aegra_api.core.orm import Run as RunORM
from aegra_api.models.auth import User
from aegra_api.models.run_job import RunBehavior, RunExecution, RunIdentity, RunJob
from aegra_api.services import webhook_delivery, webhook_policy
from aegra_api.services.webhook_delivery import (
    RunOutcome,
    WebhookDispatcher,
    _PinnedAddressTransport,
    build_run_payload,
    finish_executing,
    job_for_run,
    notify_run_finished,
    redact_webhook_url,
    report_run,
)
from aegra_api.services.webhook_policy import WebhookDNSError, WebhookUrlError, get_webhook_settings, webhooks_enabled

_WEBHOOK = "https://hooks.example.com/aegra?token=secret"
_CREATED_AT = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)
_STARTED_AT = datetime(2026, 10, 1, 12, 0, 1, tzinfo=UTC)
_ENDED_AT = datetime(2026, 10, 1, 12, 0, 5, tzinfo=UTC)


def _job(webhook: str | None = _WEBHOOK) -> RunJob:
    return RunJob(
        identity=RunIdentity(
            run_id="run-1",
            thread_id="thread-1",
            graph_id="graph-1",
            assistant_id="assistant-1",
            created_at=_CREATED_AT,
        ),
        user=User(identity="user-1"),
        execution=RunExecution(
            input_data={"messages": [{"role": "user", "content": "hi"}]},
            config={"configurable": {"model": "m"}},
            context={"tenant": "acme"},
            stream_mode=["values"],
            durability="exit",
        ),
        behavior=RunBehavior(interrupt_before=["review"], multitask_strategy="enqueue", webhook=webhook),
        run_metadata={"source": "cron"},
    )


def _outcome(**overrides: Any) -> RunOutcome:
    fields: dict[str, Any] = {
        "status": "success",
        "values": {"step_count": 2},
        "run_started_at": _STARTED_AT,
        "run_ended_at": _ENDED_AT,
    }
    fields.update(overrides)
    return RunOutcome(**fields)


def _use_webhooks_config(monkeypatch: pytest.MonkeyPatch, webhooks: dict[str, Any]) -> None:
    monkeypatch.setattr(webhook_policy, "load_webhooks_config", lambda: webhooks)
    get_webhook_settings.cache_clear()


def _dispatcher_with(
    handler: Callable[[httpx.Request], httpx.Response] | Callable[[httpx.Request], Awaitable[httpx.Response]],
) -> WebhookDispatcher:
    """A dispatcher whose HTTP client answers from *handler* instead of the network."""
    return _dispatcher_with_transport(httpx.MockTransport(handler))


def _dispatcher_with_transport(transport: httpx.AsyncBaseTransport) -> WebhookDispatcher:
    dispatcher = WebhookDispatcher()
    dispatcher._client = httpx.AsyncClient(transport=transport)
    return dispatcher


class _ScriptedTransport(httpx.AsyncBaseTransport):
    """Raises or answers with the next scripted step on each request."""

    def __init__(self, *steps: Exception | int) -> None:
        self._steps = list(steps)
        self.calls = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        step = self._steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return httpx.Response(step)


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(webhook_delivery, "_backoff_seconds", lambda _attempt: 0)


class TestBuildRunPayload:
    def test_matches_the_langgraph_webhook_shape(self) -> None:
        payload = build_run_payload(_job(), _outcome())

        assert payload["run_id"] == "run-1"
        assert payload["thread_id"] == "thread-1"
        assert payload["assistant_id"] == "assistant-1"
        assert payload["created_at"] == _CREATED_AT.isoformat()
        assert payload["updated_at"] == _ENDED_AT.isoformat()
        assert payload["status"] == "success"
        assert payload["metadata"] == {"source": "cron"}
        assert payload["multitask_strategy"] == "enqueue"
        assert payload["run_started_at"] == _STARTED_AT.isoformat()
        assert payload["run_ended_at"] == _ENDED_AT.isoformat()
        assert datetime.fromisoformat(payload["webhook_sent_at"]) >= _ENDED_AT
        assert payload["values"] == {"step_count": 2}
        assert "error" not in payload

    def test_kwargs_carry_the_run_request(self) -> None:
        kwargs = build_run_payload(_job(), _outcome())["kwargs"]

        assert kwargs == {
            "input": {"messages": [{"role": "user", "content": "hi"}]},
            "command": None,
            "config": {"configurable": {"model": "m"}},
            "context": {"tenant": "acme"},
            "stream_mode": ["values"],
            "interrupt_before": ["review"],
            "interrupt_after": None,
            "webhook": _WEBHOOK,
            "subgraphs": False,
            "durability": "exit",
        }

    def test_error_is_reported_when_the_run_failed(self) -> None:
        error = {"error": "RuntimeError", "message": "boom"}

        payload = build_run_payload(_job(), _outcome(status="error", error=error))

        assert payload["status"] == "error"
        assert payload["error"] == error

    def test_values_are_null_only_when_no_state_was_seen(self) -> None:
        assert build_run_payload(_job(), _outcome(values=None))["values"] is None
        # An empty state is a real result, not a missing one.
        assert build_run_payload(_job(), _outcome(values={}))["values"] == {}

    def test_values_are_json_serialized(self) -> None:
        payload = build_run_payload(_job(), _outcome(values={"messages": [AIMessage(content="done")]}))

        message = payload["values"]["messages"][0]
        assert message["content"] == "done"
        assert message["type"] == "ai"
        json.dumps(payload)

    def test_unserializable_values_become_null(self) -> None:
        with patch.object(webhook_delivery._serializer, "serialize", side_effect=TypeError("nope")):
            payload = build_run_payload(_job(), _outcome())

        assert payload["values"] is None

    def test_unknown_start_time_is_null(self) -> None:
        assert build_run_payload(_job(), _outcome(run_started_at=None))["run_started_at"] is None

    def test_allowed_fields_trims_the_payload(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _use_webhooks_config(monkeypatch, {"allowed_fields": ["run_id", "status", "error"]})

        payload = build_run_payload(_job(), _outcome(status="error", error={"error": "E", "message": "m"}))

        assert payload == {"run_id": "run-1", "status": "error", "error": {"error": "E", "message": "m"}}


class TestRedactWebhookUrl:
    @pytest.mark.parametrize(
        ("url", "expected"),
        [
            ("https://hooks.example.com/aegra?token=secret#frag", "https://hooks.example.com/aegra"),
            ("https://user:pass@hooks.example.com:8443/a/b", "https://hooks.example.com:8443/a/b"),
            ("http://[::1]:9000/x", "http://::1:9000/x"),
        ],
    )
    def test_drops_query_and_credentials(self, url: str, expected: str) -> None:
        assert redact_webhook_url(url) == expected

    def test_invalid_url(self) -> None:
        assert redact_webhook_url("http://hooks.example.com:abc/") == "<invalid url>"


class TestDelivery:
    async def test_posts_the_payload_as_json(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LG_WEBHOOK_TOKEN", "t0k3n")
        _use_webhooks_config(monkeypatch, {"headers": {"Authorization": "Bearer ${{ env.LG_WEBHOOK_TOKEN }}"}})
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200)

        await _dispatcher_with(handler)._deliver(_job(), _outcome())

        assert len(requests) == 1
        request = requests[0]
        assert request.method == "POST"
        assert str(request.url) == _WEBHOOK
        assert request.headers["content-type"] == "application/json"
        assert request.headers["authorization"] == "Bearer t0k3n"
        body = json.loads(request.content)
        assert body["run_id"] == "run-1"
        assert body["values"] == {"step_count": 2}

    @pytest.mark.parametrize("status", [429, 500, 502, 503])
    async def test_retries_transient_statuses(self, status: int) -> None:
        statuses = iter([status, 200])
        calls: list[int] = []

        def handler(_request: httpx.Request) -> httpx.Response:
            calls.append(1)
            return httpx.Response(next(statuses))

        with patch.object(webhook_delivery.logger, "info") as info:
            await _dispatcher_with(handler)._deliver(_job(), _outcome())

        assert len(calls) == 2
        assert info.call_args.kwargs["attempts"] == 2

    async def test_retries_network_errors(self) -> None:
        outcomes: list[Exception | int] = [httpx.ConnectError("refused"), httpx.ReadTimeout("slow"), 204]

        def handler(request: httpx.Request) -> httpx.Response:
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return httpx.Response(outcome)

        with patch.object(webhook_delivery.logger, "info") as info:
            await _dispatcher_with(handler)._deliver(_job(), _outcome())

        assert info.call_args.kwargs["attempts"] == 3

    async def test_gives_up_after_three_attempts(self) -> None:
        calls: list[int] = []

        def handler(_request: httpx.Request) -> httpx.Response:
            calls.append(1)
            return httpx.Response(503)

        with patch.object(webhook_delivery.logger, "warning") as warning:
            await _dispatcher_with(handler)._deliver(_job(), _outcome())

        assert len(calls) == 3
        assert warning.call_args.args[0] == "Webhook delivery failed"
        assert "503" in warning.call_args.kwargs["error"]

    @pytest.mark.parametrize("status", [301, 302, 400, 401, 404, 410])
    async def test_does_not_retry_or_follow_other_statuses(self, status: int) -> None:
        calls: list[int] = []

        def handler(_request: httpx.Request) -> httpx.Response:
            calls.append(1)
            return httpx.Response(status, headers={"Location": "http://169.254.169.254/"})

        with patch.object(webhook_delivery.logger, "warning") as warning:
            await _dispatcher_with(handler)._deliver(_job(), _outcome())

        assert len(calls) == 1
        assert warning.call_args.args[0] == "Webhook delivery failed"

    async def test_attempt_that_outlives_the_deadline_is_retried(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # httpx timeouts restart on each byte; the per-attempt deadline must cut a trickling receiver off.
        monkeypatch.setattr(webhook_delivery, "_REQUEST_TIMEOUT_SECONDS", 0.05)
        delays = iter([1.0, 0.0])

        async def handler(_request: httpx.Request) -> httpx.Response:
            await asyncio.sleep(next(delays))
            return httpx.Response(200)

        with patch.object(webhook_delivery.logger, "info") as info:
            await _dispatcher_with(handler)._deliver(_job(), _outcome())

        assert info.call_args.kwargs["attempts"] == 2

    async def test_receiver_that_never_answers_fails_after_three_attempts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(webhook_delivery, "_REQUEST_TIMEOUT_SECONDS", 0.05)
        calls: list[int] = []

        async def handler(_request: httpx.Request) -> httpx.Response:
            calls.append(1)
            await asyncio.sleep(1.0)
            return httpx.Response(200)

        with patch.object(webhook_delivery.logger, "warning") as warning:
            await _dispatcher_with(handler)._deliver(_job(), _outcome())

        assert len(calls) == 3
        assert warning.call_args.args[0] == "Webhook delivery failed"
        assert warning.call_args.kwargs["error"] == "TimeoutError"

    async def test_dns_failure_is_retried(self) -> None:
        transport = _ScriptedTransport(WebhookDNSError("Webhook host blocked: DNS resolution failed"), 200)

        with patch.object(webhook_delivery.logger, "info") as info:
            await _dispatcher_with_transport(transport)._deliver(_job(), _outcome())

        assert info.call_args.kwargs["attempts"] == 2

    async def test_lasting_dns_failure_is_a_delivery_failure_not_a_policy_block(self) -> None:
        dns_error = WebhookDNSError("Webhook host blocked: DNS resolution failed")
        transport = _ScriptedTransport(dns_error, dns_error, dns_error)

        with patch.object(webhook_delivery.logger, "warning") as warning:
            await _dispatcher_with_transport(transport)._deliver(_job(), _outcome())

        assert transport.calls == 3
        assert warning.call_args.args[0] == "Webhook delivery failed"

    async def test_address_blocked_at_send_time_is_not_retried(self) -> None:
        transport = _ScriptedTransport(WebhookUrlError("Webhook host blocked: loopback IP range"), 200)

        with patch.object(webhook_delivery.logger, "warning") as warning:
            await _dispatcher_with_transport(transport)._deliver(_job(), _outcome())

        assert transport.calls == 1
        assert warning.call_args.args[0] == "Webhook blocked by the URL policy"

    async def test_url_rejected_by_the_current_policy_is_not_called(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _use_webhooks_config(monkeypatch, {"url": {"allowed_domains": ["other.example.com"]}})
        calls: list[int] = []

        def handler(_request: httpx.Request) -> httpx.Response:
            calls.append(1)
            return httpx.Response(200)

        with patch.object(webhook_delivery.logger, "warning") as warning:
            await _dispatcher_with(handler)._deliver(_job(), _outcome())

        assert calls == []
        assert warning.call_args.args[0] == "Webhook blocked by the URL policy"
        assert warning.call_args.kwargs["reason"] == "Webhook domain not allowed"

    async def test_httpx_request_logs_hide_the_webhook_url_only_during_delivery(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200)

        dispatcher = _dispatcher_with(handler)
        with caplog.at_level(logging.INFO, logger="httpx"):
            dispatcher.submit(_job(), _outcome())
            await dispatcher.stop()
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as other:
                await other.get("https://api.example.com/other")

        messages = [record.getMessage() for record in caplog.records if record.name == "httpx"]
        assert not any("secret" in message for message in messages)
        assert any("api.example.com/other" in message for message in messages)

    async def test_logs_never_carry_the_webhook_secret(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(500)

        with patch.object(webhook_delivery.logger, "warning") as warning:
            await _dispatcher_with(handler)._deliver(_job(), _outcome())

        assert warning.call_args.kwargs["webhook"] == "https://hooks.example.com/aegra"
        assert "secret" not in repr(warning.call_args)

    async def test_unexpected_errors_are_logged_not_raised(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            raise RuntimeError("receiver exploded")

        with patch.object(webhook_delivery.logger, "exception") as exception:
            await _dispatcher_with(handler)._deliver(_job(), _outcome())

        exception.assert_called_once()


class _RecordingTransport(httpx.AsyncBaseTransport):
    def __init__(self, failures: dict[str, Exception] | None = None) -> None:
        self.requests: list[httpx.Request] = []
        self._failures = failures or {}

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        await request.aread()
        self.requests.append(request)
        failure = self._failures.get(request.url.host)
        if failure is not None:
            raise failure
        return httpx.Response(200)


class TestPinnedAddressTransport:
    @staticmethod
    def _transport(
        monkeypatch: pytest.MonkeyPatch,
        addresses: list[str] | None,
        failures: dict[str, Exception] | None = None,
    ) -> tuple[_PinnedAddressTransport, Any]:
        async def _resolve(host: str, port: int, policy: webhook_policy.WebhookUrlPolicy) -> list[str] | None:
            return addresses

        monkeypatch.setattr(webhook_delivery, "resolve_webhook_addresses", _resolve)
        transport = _PinnedAddressTransport()
        recorder = _RecordingTransport(failures)
        transport._inner = recorder  # type: ignore[assignment]
        return transport, recorder

    async def test_https_connects_to_the_checked_address_with_original_host_and_sni(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        transport, recorder = self._transport(monkeypatch, ["93.184.215.14"])

        async with httpx.AsyncClient(transport=transport) as client:
            await client.post("https://hooks.example.com/aegra?token=t", content=b"{}")

        sent = recorder.requests[0]
        assert sent.url.host == "93.184.215.14"
        assert sent.url.path == "/aegra"
        assert sent.url.query == b"token=t"
        assert sent.headers["host"] == "hooks.example.com"
        assert sent.extensions["sni_hostname"] == "hooks.example.com"
        assert sent.content == b"{}"

    async def test_http_pins_without_sni(self, monkeypatch: pytest.MonkeyPatch) -> None:
        transport, recorder = self._transport(monkeypatch, ["2606:2800::1"])

        async with httpx.AsyncClient(transport=transport) as client:
            await client.post("http://hooks.example.com:8080/x", content=b"{}")

        sent = recorder.requests[0]
        assert sent.url.host == "2606:2800::1"
        assert sent.url.port == 8080
        assert sent.headers["host"] == "hooks.example.com:8080"
        assert "sni_hostname" not in sent.extensions

    async def test_unpinned_hosts_pass_through(self, monkeypatch: pytest.MonkeyPatch) -> None:
        transport, recorder = self._transport(monkeypatch, None)

        async with httpx.AsyncClient(transport=transport) as client:
            await client.post("http://10.0.0.5/x", content=b"{}")

        assert recorder.requests[0].url.host == "10.0.0.5"

    @pytest.mark.parametrize(
        "failure", [httpx.ConnectError("Network is unreachable"), httpx.ConnectTimeout("timed out")]
    )
    async def test_unreachable_address_falls_back_to_the_next(
        self, monkeypatch: pytest.MonkeyPatch, failure: Exception
    ) -> None:
        # IPv6 listed first on a host with no IPv6 route must not fail the delivery.
        transport, recorder = self._transport(monkeypatch, ["2606:2800::1", "93.184.215.14"], {"2606:2800::1": failure})

        async with httpx.AsyncClient(transport=transport) as client:
            response = await client.post("https://hooks.example.com/aegra", content=b"{}")

        assert response.status_code == 200
        assert [sent.url.host for sent in recorder.requests] == ["2606:2800::1", "93.184.215.14"]
        assert recorder.requests[1].headers["host"] == "hooks.example.com"
        assert recorder.requests[1].extensions["sni_hostname"] == "hooks.example.com"
        assert recorder.requests[1].content == b"{}"

    async def test_raises_the_last_error_when_every_address_is_unreachable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        failures: dict[str, Exception] = {
            "2606:2800::1": httpx.ConnectError("Network is unreachable"),
            "93.184.215.14": httpx.ConnectError("Connection refused"),
        }
        transport, recorder = self._transport(monkeypatch, ["2606:2800::1", "93.184.215.14"], failures)

        async with httpx.AsyncClient(transport=transport) as client:
            with pytest.raises(httpx.ConnectError, match="Connection refused"):
                await client.post("https://hooks.example.com/aegra", content=b"{}")

        assert len(recorder.requests) == 2

    async def test_does_not_resend_to_another_address_after_connecting(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Past the connect the receiver may already have the body; a second address would deliver it twice.
        failures: dict[str, Exception] = {"2606:2800::1": httpx.ReadTimeout("timed out")}
        transport, recorder = self._transport(monkeypatch, ["2606:2800::1", "93.184.215.14"], failures)

        async with httpx.AsyncClient(transport=transport) as client:
            with pytest.raises(httpx.ReadTimeout):
                await client.post("https://hooks.example.com/aegra", content=b"{}")

        assert [sent.url.host for sent in recorder.requests] == ["2606:2800::1"]

    async def test_blocked_hosts_raise_before_connecting(self) -> None:
        transport = _PinnedAddressTransport()
        recorder = _RecordingTransport()
        transport._inner = recorder  # type: ignore[assignment]

        async with httpx.AsyncClient(transport=transport) as client:
            with pytest.raises(WebhookUrlError, match="cloud metadata endpoint"):
                await client.post("http://169.254.169.254/latest", content=b"{}")

        assert recorder.requests == []


class TestDispatcher:
    async def test_submit_delivers_in_the_background(self) -> None:
        delivered = asyncio.Event()

        def handler(_request: httpx.Request) -> httpx.Response:
            delivered.set()
            return httpx.Response(200)

        dispatcher = _dispatcher_with(handler)
        dispatcher.submit(_job(), _outcome())

        await asyncio.wait_for(delivered.wait(), timeout=1)
        await dispatcher.stop()

    async def test_stop_waits_for_in_flight_deliveries(self) -> None:
        dispatcher = WebhookDispatcher()
        finished: list[str] = []

        async def _deliver(job: RunJob, _outcome: RunOutcome) -> None:
            await asyncio.sleep(0.01)
            finished.append(job.identity.run_id)

        dispatcher._deliver = _deliver  # type: ignore[method-assign]
        dispatcher.submit(_job(), _outcome())
        await dispatcher.stop()

        assert finished == ["run-1"]

    async def test_stop_cancels_deliveries_that_outlive_the_grace_period(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(webhook_delivery, "_DRAIN_TIMEOUT_SECONDS", 0.01)
        dispatcher = WebhookDispatcher()
        cancelled = asyncio.Event()

        async def _deliver(_job: RunJob, _outcome: RunOutcome) -> None:
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                cancelled.set()
                raise

        dispatcher._deliver = _deliver  # type: ignore[method-assign]
        dispatcher.submit(_job(), _outcome())
        await dispatcher.stop()

        assert cancelled.is_set()
        assert dispatcher._tasks == set()

    async def test_submit_drops_deliveries_beyond_the_backlog_cap(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(webhook_delivery, "_MAX_PENDING_DELIVERIES", 1)
        dispatcher = WebhookDispatcher()
        release = asyncio.Event()

        async def _deliver(_job: RunJob, _outcome: RunOutcome) -> None:
            await release.wait()

        dispatcher._deliver = _deliver  # type: ignore[method-assign]
        with patch.object(webhook_delivery.logger, "warning") as warning:
            dispatcher.submit(_job(), _outcome())
            dispatcher.submit(_job(), _outcome())

        assert len(dispatcher._tasks) == 1
        assert warning.call_args.args[0] == "Too many webhook deliveries pending, dropping this one"
        release.set()
        await dispatcher.stop()

    async def test_stop_closes_the_client(self) -> None:
        dispatcher = WebhookDispatcher()
        client = dispatcher._get_client()

        await dispatcher.stop()

        assert client.is_closed
        assert dispatcher._client is None

    async def test_client_skips_proxies_and_redirects(self) -> None:
        dispatcher = WebhookDispatcher()
        client = dispatcher._get_client()

        assert client.trust_env is False
        assert client.follow_redirects is False
        assert isinstance(client._transport, _PinnedAddressTransport)
        await dispatcher.stop()


class TestNotifyRunFinished:
    def test_skips_runs_without_a_webhook(self) -> None:
        with patch.object(webhook_delivery, "webhook_dispatcher") as dispatcher:
            notify_run_finished(_job(webhook=None), _outcome())

        dispatcher.submit.assert_not_called()

    def test_skips_when_webhooks_are_disabled(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(webhook_policy, "load_http_config", lambda: {"disable_webhooks": True})
        webhooks_enabled.cache_clear()

        with patch.object(webhook_delivery, "webhook_dispatcher") as dispatcher:
            notify_run_finished(_job(), _outcome())

        dispatcher.submit.assert_not_called()

    def test_submits_runs_with_a_webhook(self) -> None:
        job = _job()
        outcome = _outcome()

        with patch.object(webhook_delivery, "webhook_dispatcher") as dispatcher:
            notify_run_finished(job, outcome)

        dispatcher.submit.assert_called_once_with(job, outcome)

    def test_never_raises_without_an_event_loop(self) -> None:
        dispatcher = MagicMock()
        dispatcher.submit.side_effect = RuntimeError("no running event loop")

        with patch.object(webhook_delivery, "webhook_dispatcher", dispatcher):
            notify_run_finished(_job(), _outcome())

        dispatcher.submit.assert_called_once()


class TestJobForRun:
    def test_rebuilds_the_stored_runs_job(self) -> None:
        run = RunORM(
            run_id="run-1",
            thread_id="thread-1",
            assistant_id="assistant-1",
            user_id="user-1",
            execution_params=_job().to_execution_params(),
            created_at=_CREATED_AT,
        )

        job = job_for_run(run)

        assert job is not None
        assert job.identity.run_id == "run-1"
        assert job.identity.assistant_id == "assistant-1"
        assert job.identity.created_at == _CREATED_AT
        assert job.behavior.webhook == _WEBHOOK

    def test_returns_none_for_a_run_without_a_webhook(self) -> None:
        run = RunORM(run_id="run-1", thread_id="thread-1", execution_params=_job(webhook=None).to_execution_params())

        assert job_for_run(run) is None


@pytest.fixture
def kept_reports(monkeypatch: pytest.MonkeyPatch) -> tuple[set[str], dict[str, RunOutcome]]:
    """Isolated ``executing_runs`` and kept reports, shared by report_run and finish_executing."""
    executing: set[str] = set()
    kept: dict[str, RunOutcome] = {}
    monkeypatch.setattr(webhook_delivery, "executing_runs", executing)
    monkeypatch.setattr(webhook_delivery, "_reports_for_executor", kept)
    return executing, kept


class TestReportRun:
    """Decides who sends a run's webhook once a conditional update has made the run terminal."""

    def test_run_not_executing_here_is_reported_now(self, kept_reports: tuple[set[str], dict[str, RunOutcome]]) -> None:
        _executing, kept = kept_reports
        job = _job()
        outcome = RunOutcome(status="interrupted")

        with patch.object(webhook_delivery, "notify_run_finished") as mock_notify:
            report_run(job, outcome, run_id="run-1")

        mock_notify.assert_called_once_with(job, outcome)
        assert kept == {}

    def test_run_executing_here_is_kept_for_its_executor(
        self, kept_reports: tuple[set[str], dict[str, RunOutcome]]
    ) -> None:
        # The executor has the streamed values and start time; the caller has neither.
        executing, kept = kept_reports
        executing.add("run-1")
        outcome = RunOutcome(status="interrupted")

        with patch.object(webhook_delivery, "notify_run_finished") as mock_notify:
            report_run(_job(), outcome, run_id="run-1")

        mock_notify.assert_not_called()
        assert kept == {"run-1": outcome}

    def test_interrupt_of_a_local_worker_attempt_is_kept_for_that_attempt(
        self, kept_reports: tuple[set[str], dict[str, RunOutcome]]
    ) -> None:
        # Workers register under their claim; an API interrupt knows the claim it displaced, not the attempt.
        executing, kept = kept_reports
        attempt = RunAttempt("run-1", "worker")
        executing.add(attempt.claim_id)
        outcome = RunOutcome(status="interrupted")

        with patch.object(webhook_delivery, "notify_run_finished") as mock_notify:
            report_run(_job(), outcome, run_id="run-1", claim_id=attempt.claim_id)

        mock_notify.assert_not_called()
        assert kept == {attempt.claim_id: outcome}

    def test_interrupt_of_another_attempt_is_not_kept_for_the_local_one(
        self, kept_reports: tuple[set[str], dict[str, RunOutcome]]
    ) -> None:
        executing, kept = kept_reports
        local = RunAttempt("run-1", "worker")
        executing.add(local.claim_id)
        job = _job()
        outcome = RunOutcome(status="interrupted")

        with patch.object(webhook_delivery, "notify_run_finished") as mock_notify:
            report_run(job, outcome, run_id="run-1", claim_id="claim-from-another-process")

        mock_notify.assert_called_once_with(job, outcome)
        assert kept == {}

    def test_run_without_a_webhook_job_reports_nothing(
        self, kept_reports: tuple[set[str], dict[str, RunOutcome]]
    ) -> None:
        with patch.object(webhook_delivery, "notify_run_finished") as mock_notify:
            report_run(None, RunOutcome(status="interrupted"), run_id="run-1")

        mock_notify.assert_not_called()


class TestFinishExecuting:
    def test_late_attempt_cannot_consume_a_replacements_webhook(
        self, kept_reports: tuple[set[str], dict[str, RunOutcome]]
    ) -> None:
        executing, kept = kept_reports
        first, second = RunAttempt("run-1", "worker"), RunAttempt("run-1", "worker")
        executing.update([first.claim_id, second.claim_id])
        job = _job()
        with patch.object(webhook_delivery, "notify_run_finished") as notify:
            report_run(job, RunOutcome(status="success"), run_id="run-1", claim_id=second.claim_id)
            finish_executing(job, values={"step": "stale"}, run_started_at=None, attempt=first)
            notify.assert_not_called()
            finish_executing(job, values={"step": "winner"}, run_started_at=_STARTED_AT, attempt=second)
        notify.assert_called_once()
        _, outcome = notify.call_args.args
        assert outcome.values == {"step": "winner"}
        assert outcome.run_started_at == _STARTED_AT
        assert not kept and not executing

    def test_sends_the_kept_report_with_the_streamed_values_and_start_time(
        self, kept_reports: tuple[set[str], dict[str, RunOutcome]]
    ) -> None:
        executing, kept = kept_reports
        executing.add("run-1")
        kept["run-1"] = RunOutcome(status="interrupted", run_ended_at=_ENDED_AT)

        with patch.object(webhook_delivery, "notify_run_finished") as mock_notify:
            finish_executing(_job(), values={"step_count": 1}, run_started_at=_STARTED_AT)

        job, outcome = mock_notify.call_args.args
        assert job.identity.run_id == "run-1"
        assert outcome == RunOutcome(
            status="interrupted", values={"step_count": 1}, run_started_at=_STARTED_AT, run_ended_at=_ENDED_AT
        )
        assert executing == set()
        assert kept == {}

    def test_run_with_no_kept_report_sends_nothing(self, kept_reports: tuple[set[str], dict[str, RunOutcome]]) -> None:
        executing, _kept = kept_reports
        executing.add("run-1")

        with patch.object(webhook_delivery, "notify_run_finished") as mock_notify:
            finish_executing(_job(), values={"step_count": 1}, run_started_at=_STARTED_AT)

        mock_notify.assert_not_called()
        assert executing == set()

    def test_report_committed_after_the_run_finished_executing_is_sent_by_its_committer(
        self, kept_reports: tuple[set[str], dict[str, RunOutcome]]
    ) -> None:
        executing, kept = kept_reports
        executing.add("run-1")
        job = _job()
        outcome = RunOutcome(status="interrupted")

        with patch.object(webhook_delivery, "notify_run_finished") as mock_notify:
            finish_executing(job, values=None, run_started_at=None)
            report_run(job, outcome, run_id="run-1")

        mock_notify.assert_called_once_with(job, outcome)
        assert kept == {}
