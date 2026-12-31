"""Validation tests for cron Pydantic models.

Covers reviewer-requested guards: webhook scheme, payload size, end_time
must be in the future, max_length on string fields, on_run_completed
literal restriction.
"""

from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import pytest
from pydantic import ValidationError

from aegra_api.models import runs as runs_models
from aegra_api.models.crons import CronCreate, CronUpdate
from aegra_api.models.runs import Durability


class TestWebhookValidation:
    @pytest.mark.parametrize(
        "url",
        [
            "ftp://example.com/hook",
            "javascript:alert(1)",
            "file:///etc/passwd",
            "//example.com/hook",
            "://no-scheme.example",
            "http:///no-host",
        ],
    )
    def test_rejects_non_http_or_malformed_scheme(self, url: str) -> None:
        with pytest.raises(ValidationError):
            CronCreate(input={"q": 1}, assistant_id="a", schedule="* * * * *", webhook=url)

    @pytest.mark.parametrize("url", ["http://example.com/hook", "https://example.com/hook"])
    def test_accepts_http_https(self, url: str) -> None:
        req = CronCreate(input={"q": 1}, assistant_id="a", schedule="* * * * *", webhook=url)
        assert req.webhook == url

    def test_update_rejects_non_http_scheme(self) -> None:
        with pytest.raises(ValidationError):
            CronUpdate(webhook="ftp://example.com/hook")

    def test_update_marks_an_explicit_null_webhook_as_set(self) -> None:
        req = CronUpdate.model_validate({"webhook": None})

        assert "webhook" in req.model_fields_set
        assert req.webhook is None

    def test_update_leaves_an_omitted_webhook_unset(self) -> None:
        req = CronUpdate.model_validate({"enabled": False})

        assert "webhook" not in req.model_fields_set


class TestEndTimeMustBeFuture:
    def test_rejects_past_end_time_on_create(self) -> None:
        with pytest.raises(ValidationError, match="future"):
            CronCreate(
                input={"q": 1},
                assistant_id="a",
                schedule="* * * * *",
                end_time=datetime.now(UTC) - timedelta(seconds=1),
            )

    def test_accepts_future_end_time_on_create(self) -> None:
        end = datetime.now(UTC) + timedelta(days=1)
        req = CronCreate(input={"q": 1}, assistant_id="a", schedule="* * * * *", end_time=end)
        assert req.end_time == end

    def test_rejects_past_end_time_on_update(self) -> None:
        with pytest.raises(ValidationError, match="future"):
            CronUpdate(end_time=datetime.now(UTC) - timedelta(days=365))

    @pytest.mark.parametrize("tz", [None, timezone(timedelta(hours=5, minutes=30))])
    def test_uses_utc_only_when_end_time_has_no_offset(self, tz: timezone | None) -> None:
        end = (datetime.now(UTC) + timedelta(days=1)).replace(tzinfo=tz)
        expected = end if tz is not None else end.replace(tzinfo=UTC)

        create = CronCreate(input={"q": 1}, assistant_id="a", schedule="* * * * *", end_time=end)
        update = CronUpdate(end_time=end)

        assert create.end_time == expected
        assert update.end_time == expected

    def test_update_accepts_null_end_time_and_marks_it_set(self) -> None:
        req = CronUpdate.model_validate({"end_time": None})

        assert req.end_time is None
        assert "end_time" in req.model_fields_set

    def test_update_leaves_an_omitted_end_time_unset(self) -> None:
        req = CronUpdate.model_validate({"enabled": False})

        assert "end_time" not in req.model_fields_set


class TestPayloadSizeCap:
    def test_rejects_oversized_input(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from aegra_api.models import crons as crons_mod

        monkeypatch.setattr(crons_mod.settings.cron, "CRON_MAX_PAYLOAD_BYTES", 256)
        with pytest.raises(ValidationError, match="payload"):
            CronCreate(
                assistant_id="a",
                schedule="* * * * *",
                input={"messages": [{"role": "user", "content": "x" * 1024}]},
            )


class TestOnRunCompletedLiteral:
    def test_rejects_unknown_value(self) -> None:
        with pytest.raises(ValidationError):
            CronCreate(
                input={"q": 1},
                assistant_id="a",
                schedule="* * * * *",
                on_run_completed="create_new",  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize("value", ["delete", "keep"])
    def test_accepts_allowed_values(self, value: str) -> None:
        req = CronCreate(
            input={"q": 1},
            assistant_id="a",
            schedule="* * * * *",
            on_run_completed=value,  # type: ignore[arg-type]
        )
        assert req.on_run_completed == value


class TestMaxLengthGuards:
    def test_rejects_oversized_schedule(self) -> None:
        with pytest.raises(ValidationError):
            CronCreate(input={"q": 1}, assistant_id="a", schedule="*" * 1024)

    def test_rejects_oversized_timezone(self) -> None:
        with pytest.raises(ValidationError):
            CronCreate(input={"q": 1}, assistant_id="a", schedule="* * * * *", timezone="X" * 256)

    def test_rejects_oversized_webhook(self) -> None:
        with pytest.raises(ValidationError):
            CronCreate(
                input={"q": 1},
                assistant_id="a",
                schedule="* * * * *",
                webhook="https://example.com/" + ("x" * 4096),
            )


class TestInputRequired:
    """Regression for #514: a cron without input 500ed at first-firing validation."""

    def test_rejects_missing_input(self) -> None:
        with pytest.raises(ValidationError, match="input"):
            CronCreate(assistant_id="a", schedule="* * * * *")

    def test_rejects_explicit_none_input(self) -> None:
        with pytest.raises(ValidationError, match="input"):
            CronCreate(assistant_id="a", schedule="* * * * *", input=None)  # type: ignore[arg-type]

    def test_accepts_empty_dict_input(self) -> None:
        req = CronCreate(assistant_id="a", schedule="* * * * *", input={})
        assert req.input == {}


class TestDurability:
    """Crons declare the SDK's durability fields so each fired run gets them."""

    @pytest.mark.parametrize("mode", ["sync", "async", "exit"])
    def test_create_accepts_every_mode(self, mode: Durability) -> None:
        req = CronCreate(input={"q": 1}, assistant_id="a", schedule="* * * * *", durability=mode)
        assert req.durability == mode

    def test_create_rejects_unknown_mode(self) -> None:
        with pytest.raises(ValidationError, match="durability"):
            CronCreate.model_validate(
                {"input": {"q": 1}, "assistant_id": "a", "schedule": "* * * * *", "durability": "eventually"}
            )

    def test_create_accepts_checkpoint_during(self) -> None:
        req = CronCreate(input={"q": 1}, assistant_id="a", schedule="* * * * *", checkpoint_during=False)
        assert req.checkpoint_during is False

    def test_update_accepts_durability(self) -> None:
        assert CronUpdate(durability="sync").durability == "sync"

    def test_update_rejects_unknown_mode(self) -> None:
        with pytest.raises(ValidationError, match="durability"):
            CronUpdate.model_validate({"durability": "eventually"})


class TestStreamResumable:
    """The SDK sends ``stream_resumable`` on cron create and update; replay is always on."""

    def test_create_accepts_stream_resumable(self) -> None:
        req = CronCreate(input={"q": 1}, assistant_id="a", schedule="* * * * *", stream_resumable=True)

        assert req.stream_resumable is True

    def test_update_accepts_stream_resumable(self) -> None:
        assert CronUpdate(stream_resumable=False).stream_resumable is False

    def test_update_leaves_an_omitted_stream_resumable_unset(self) -> None:
        assert "stream_resumable" not in CronUpdate.model_validate({"enabled": False}).model_fields_set


class TestUnknownKeys:
    """An undeclared key is still dropped, but the drop is logged with its name."""

    @pytest.fixture
    def logged_warnings(self, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
        recorded: list[dict[str, Any]] = []

        def record(event: str, **fields: Any) -> None:
            recorded.append({"event": event, **fields})

        monkeypatch.setattr(runs_models.logger, "warning", record)
        return recorded

    def test_create_logs_the_unknown_key_names(self, logged_warnings: list[dict[str, Any]]) -> None:
        CronCreate.model_validate({"input": {"q": 1}, "assistant_id": "a", "schedule": "* * * * *", "after_seconds": 5})

        assert logged_warnings == [
            {"event": "Ignoring unknown request fields", "model": "CronCreate", "keys": ["after_seconds"], "count": 1}
        ]

    def test_update_logs_the_unknown_key_names(self, logged_warnings: list[dict[str, Any]]) -> None:
        CronUpdate.model_validate({"enabled": False, "assistant_id": "a"})

        assert logged_warnings == [
            {"event": "Ignoring unknown request fields", "model": "CronUpdate", "keys": ["assistant_id"], "count": 1}
        ]

    def test_declared_keys_log_nothing(self, logged_warnings: list[dict[str, Any]]) -> None:
        CronCreate.model_validate(
            {"input": {"q": 1}, "assistant_id": "a", "schedule": "* * * * *", "stream_resumable": False}
        )

        assert logged_warnings == []
