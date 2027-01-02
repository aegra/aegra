"""Tests for RunJob Pydantic model and serialization."""

from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from aegra_api.models.auth import User
from aegra_api.models.run_job import CronTrigger, RunBehavior, RunExecution, RunIdentity, RunJob


class TestRunIdentity:
    def test_frozen(self) -> None:
        identity = RunIdentity(run_id="r1", thread_id="t1", graph_id="g1")
        with pytest.raises(ValidationError):
            identity.run_id = "r2"  # type: ignore[misc]

    def test_fields(self) -> None:
        identity = RunIdentity(run_id="r1", thread_id="t1", graph_id="g1")
        assert identity.run_id == "r1"
        assert identity.thread_id == "t1"
        assert identity.graph_id == "g1"


class TestCronTrigger:
    def test_frozen(self) -> None:
        trigger = CronTrigger(cron_id="c1", scheduled_time=datetime(2026, 1, 1, 9, 0, tzinfo=UTC))
        with pytest.raises(ValidationError):
            trigger.cron_id = "c2"  # type: ignore[misc]

    def test_pinned_keys_render_the_occurrence_as_iso_8601_utc(self) -> None:
        trigger = CronTrigger(cron_id="c1", scheduled_time=datetime(2026, 1, 1, 9, 0, 30, tzinfo=UTC))

        assert trigger.pinned_keys() == {"cron_id": "c1", "cron_scheduled_time": "2026-01-01T09:00:30+00:00"}

    def test_cron_metadata_defaults_to_empty(self) -> None:
        trigger = CronTrigger(cron_id="c1", scheduled_time=datetime(2026, 1, 1, 9, 0, tzinfo=UTC))

        assert trigger.cron_metadata == {}


class TestRunExecution:
    def test_defaults(self) -> None:
        execution = RunExecution()
        assert execution.input_data is None
        assert execution.config == {}
        assert execution.context == {}
        assert execution.stream_mode is None
        assert execution.checkpoint is None
        assert execution.command is None

    def test_with_values(self) -> None:
        execution = RunExecution(
            input_data={"key": "value"},
            config={"configurable": {}},
            stream_mode=["values", "updates"],
            command={"resume": True},
        )
        assert execution.input_data == {"key": "value"}
        assert execution.stream_mode == ["values", "updates"]
        assert execution.command == {"resume": True}

    def test_durability_defaults_to_none(self) -> None:
        assert RunExecution().durability is None

    def test_rejects_unknown_durability(self) -> None:
        with pytest.raises(ValidationError):
            RunExecution.model_validate({"durability": "eventually"})


class TestRunBehavior:
    def test_defaults(self) -> None:
        behavior = RunBehavior()
        assert behavior.interrupt_before is None
        assert behavior.interrupt_after is None
        assert behavior.multitask_strategy is None
        assert behavior.subgraphs is False


class TestRunJob:
    @pytest.fixture()
    def sample_job(self) -> RunJob:
        return RunJob(
            identity=RunIdentity(run_id="run-1", thread_id="thread-1", graph_id="graph-1"),
            user=User(identity="user-1", is_authenticated=True, permissions=["read"]),
            execution=RunExecution(
                input_data={"message": "hello"},
                config={"configurable": {"model": "gpt-4"}},
                context={"tenant": "acme"},
                stream_mode="values",
                checkpoint={"thread_ts": "123"},
                command=None,
            ),
            behavior=RunBehavior(
                interrupt_before=["review"],
                interrupt_after=None,
                subgraphs=True,
            ),
        )

    def test_roundtrip_model_dump_validate(self, sample_job: RunJob) -> None:
        """model_dump -> model_validate produces identical job."""
        data = sample_job.model_dump()
        restored = RunJob.model_validate(data)
        assert restored == sample_job

    def test_execution_params_roundtrip(self, sample_job: RunJob) -> None:
        """to_execution_params -> from_run_orm produces identical job."""

        class FakeORM:
            run_id = "run-1"
            thread_id = "thread-1"
            assistant_id = None
            created_at = None
            execution_params = sample_job.to_execution_params()

        restored = RunJob.from_run_orm(FakeORM())
        assert restored.identity == sample_job.identity
        assert restored.user.identity == sample_job.user.identity
        assert restored.execution == sample_job.execution
        assert restored.behavior == sample_job.behavior

    def test_execution_params_includes_graph_id(self, sample_job: RunJob) -> None:
        params = sample_job.to_execution_params()
        assert params["graph_id"] == "graph-1"
        assert "run_id" not in params
        assert "thread_id" not in params

    def test_extra_user_fields_preserved(self) -> None:
        """User model allows extra fields (ConfigDict extra='allow')."""
        job = RunJob(
            identity=RunIdentity(run_id="r1", thread_id="t1", graph_id="g1"),
            user=User(identity="u1", is_authenticated=True, permissions=[], team_id="team-42"),
        )
        params = job.to_execution_params()
        assert params["user"]["team_id"] == "team-42"

        class FakeORM:
            run_id = "r1"
            thread_id = "t1"
            assistant_id = None
            created_at = None
            execution_params = params

        restored = RunJob.from_run_orm(FakeORM())
        assert restored.user.model_extra.get("team_id") == "team-42"

    def test_trigger_roundtrip_keeps_the_same_pinned_keys(self) -> None:
        """A worker rebuilt from execution_params pins the same values the API process would."""
        job = RunJob(
            identity=RunIdentity(run_id="r1", thread_id="t1", graph_id="g1"),
            user=User(identity="u1"),
            trigger=CronTrigger(
                cron_id="c1", scheduled_time=datetime(2026, 1, 1, 9, 0, tzinfo=UTC), cron_metadata={"team": "ops"}
            ),
        )
        params = job.to_execution_params()
        assert params["trigger"] == {
            "cron_id": "c1",
            "scheduled_time": "2026-01-01T09:00:00Z",
            "cron_metadata": {"team": "ops"},
        }

        class FakeORM:
            run_id = "r1"
            thread_id = "t1"
            assistant_id = None
            created_at = None
            execution_params = params

        restored = RunJob.from_run_orm(FakeORM())
        assert restored.trigger == job.trigger
        assert restored.trigger is not None
        assert restored.trigger.pinned_keys() == job.trigger.pinned_keys()

    def test_request_created_run_has_no_trigger(self) -> None:
        job = RunJob(
            identity=RunIdentity(run_id="r1", thread_id="t1", graph_id="g1"),
            user=User(identity="u1"),
        )
        params = job.to_execution_params()
        assert params["trigger"] is None

        class FakeORM:
            run_id = "r1"
            thread_id = "t1"
            assistant_id = None
            created_at = None
            execution_params = params

        assert RunJob.from_run_orm(FakeORM()).trigger is None

    def test_defaults_when_optional_fields_missing(self) -> None:
        """RunJob with minimal required fields."""
        job = RunJob(
            identity=RunIdentity(run_id="r1", thread_id="t1", graph_id="g1"),
            user=User(identity="u1"),
        )
        assert job.execution.input_data is None
        assert job.behavior.subgraphs is False
        assert job.run_metadata == {}

    def test_run_metadata_roundtrip(self) -> None:
        """run_metadata round-trips through to_execution_params / from_run_orm."""
        job = RunJob(
            identity=RunIdentity(run_id="r1", thread_id="t1", graph_id="g1"),
            user=User(identity="u1"),
            run_metadata={"tenant": "acme", "feature_flag": True, "retry_count": 2},
        )
        params = job.to_execution_params()
        assert params["run_metadata"] == {"tenant": "acme", "feature_flag": True, "retry_count": 2}

        class FakeORM:
            run_id = "r1"
            thread_id = "t1"
            assistant_id = None
            created_at = None
            execution_params = params

        restored = RunJob.from_run_orm(FakeORM())
        assert restored.run_metadata == job.run_metadata

    def test_from_run_orm_legacy_row_without_run_metadata(self) -> None:
        """Rows persisted before run_metadata existed deserialize with an empty dict."""

        class LegacyORM:
            run_id = "r1"
            thread_id = "t1"
            assistant_id = None
            created_at = None
            execution_params = {
                "graph_id": "g1",
                "user": {"identity": "u1", "is_authenticated": True, "permissions": []},
                "execution": {
                    "input_data": {},
                    "config": {},
                    "context": {},
                    "stream_mode": None,
                    "checkpoint": None,
                    "command": None,
                },
                "behavior": {
                    "interrupt_before": None,
                    "interrupt_after": None,
                    "multitask_strategy": None,
                    "subgraphs": False,
                },
                # No "run_metadata" key — pre-PR row.
            }

        restored = RunJob.from_run_orm(LegacyORM())
        assert restored.run_metadata == {}
        # Queued before durability existed: the worker keeps LangGraph's default.
        assert restored.execution.durability is None

    def test_durability_survives_the_worker_round_trip(self) -> None:
        """Redis workers rebuild the job from execution_params, so the mode must be in them."""
        job = RunJob(
            identity=RunIdentity(run_id="r1", thread_id="t1", graph_id="g1"),
            user=User(identity="u1"),
            execution=RunExecution(input_data={"x": 1}, durability="exit"),
        )
        params = job.to_execution_params()
        assert params["execution"]["durability"] == "exit"

        class FakeORM:
            run_id = "r1"
            thread_id = "t1"
            assistant_id = None
            created_at = None
            execution_params = params

        assert RunJob.from_run_orm(FakeORM()).execution.durability == "exit"

    @pytest.mark.parametrize("input_data", [["a", "b"], "hello", 7, False])
    def test_non_dict_input_survives_the_worker_round_trip(self, input_data: Any) -> None:
        """Run input is any JSON value, and Redis workers rebuild it from execution_params."""
        job = RunJob(
            identity=RunIdentity(run_id="r1", thread_id="t1", graph_id="g1"),
            user=User(identity="u1"),
            execution=RunExecution(input_data=input_data),
        )

        class FakeORM:
            run_id = "r1"
            thread_id = "t1"
            assistant_id = None
            created_at = None
            execution_params = job.to_execution_params()

        restored = RunJob.from_run_orm(FakeORM()).execution.input_data

        assert restored == input_data
        assert type(restored) is type(input_data)

    def test_webhook_survives_the_worker_round_trip(self) -> None:
        """Redis workers deliver the completion webhook, so the URL must be in execution_params."""
        created_at = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)
        job = RunJob(
            identity=RunIdentity(run_id="r1", thread_id="t1", graph_id="g1"),
            user=User(identity="u1"),
            behavior=RunBehavior(webhook="https://hooks.example.com/runs?token=t"),
        )
        params = job.to_execution_params()

        class FakeORM:
            run_id = "r1"
            thread_id = "t1"
            assistant_id = "a1"
            created_at = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)
            execution_params = params

        restored = RunJob.from_run_orm(FakeORM())

        assert params["behavior"]["webhook"] == "https://hooks.example.com/runs?token=t"
        assert restored.behavior.webhook == "https://hooks.example.com/runs?token=t"
        # Row columns, not copies in the JSONB.
        assert restored.identity.assistant_id == "a1"
        assert restored.identity.created_at == created_at
        assert "assistant_id" not in params
        assert "created_at" not in params

    def test_rows_queued_before_webhooks_have_none(self) -> None:
        behavior = RunBehavior.model_validate(
            {"interrupt_before": None, "interrupt_after": None, "multitask_strategy": None, "subgraphs": False}
        )

        assert behavior.webhook is None
