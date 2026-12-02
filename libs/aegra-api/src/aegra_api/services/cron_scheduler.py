"""Background scheduler that fires due cron jobs.

Wakes up every ``CRON_POLL_INTERVAL_SECONDS`` (default 60 s), claims any
enabled crons whose ``next_run_date`` has passed, and triggers a run for
each one via the existing run-preparation pipeline. Once a run is created
the cron is advanced to its next occurrence (or disabled when ``end_time``
has passed). The claim window itself is governed by
``CRON_CLAIM_DURATION_SECONDS`` so a slow ``_fire_cron`` cannot race the
next tick.

Follows the same ``start()/stop()`` lifecycle pattern used by
:class:`aegra_api.services.lease_reaper.LeaseReaper`.
"""

import asyncio
import contextlib
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import structlog
from fastapi import HTTPException
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from aegra_api.core.orm import Cron as CronORM
from aegra_api.core.orm import _get_session_maker
from aegra_api.models import RunCreate, User
from aegra_api.models.enums import MULTITASK_STRATEGIES
from aegra_api.services.cron_service import (
    CronService,
    should_delete_stateless_thread,
)
from aegra_api.services.run_cleanup import delete_thread_by_id, schedule_background_cleanup
from aegra_api.services.run_preparation import _prepare_run
from aegra_api.settings import settings

logger = structlog.getLogger(__name__)


# Backwards-compat re-export. ``cron_scheduler.py`` previously exposed this
# helper at module scope and a few tests / callers may still import it from
# here. Kept thin; the canonical home is now ``cron_service``.
def _should_delete_stateless_thread(cron: CronORM) -> bool:
    """Proxy to :func:`aegra_api.services.cron_service.should_delete_stateless_thread`."""
    return should_delete_stateless_thread(cron)


def _build_run_create(cron: CronORM) -> RunCreate:
    """Build a ``RunCreate`` from the cron's stored payload.

    Shared between :func:`_fire_cron` and the API's first-run trigger so the
    two code paths can never drift.
    """
    return run_create_from_payload(cron.assistant_id, cron.payload or {})


def run_create_from_payload(assistant_id: str, payload: Mapping[str, Any]) -> RunCreate:
    """The run a cron with this payload fires. Cron create and update authorize exactly this run."""
    # Coerce a legacy/invalid stored strategy to None (-> default) so building the
    # RunCreate can never raise mid-fire and wedge the cron in a claim/expire loop.
    strategy = payload.get("multitask_strategy")
    if strategy not in MULTITASK_STRATEGIES:
        strategy = None
    return RunCreate(
        assistant_id=assistant_id,
        input=payload.get("input"),
        config=payload.get("config"),
        context=payload.get("context"),
        checkpoint=payload.get("checkpoint"),
        interrupt_before=payload.get("interrupt_before"),
        interrupt_after=payload.get("interrupt_after"),
        stream_subgraphs=payload.get("stream_subgraphs"),
        stream_mode=payload.get("stream_mode"),
        multitask_strategy=strategy,
        durability=payload.get("durability"),
        checkpoint_during=payload.get("checkpoint_during"),
        webhook=payload.get("webhook"),
        # Cron metadata_dict is stored on the cron record for search/filter, not
        # forwarded onto fired runs. Re-wire here if run-level tagging is needed.
        metadata=None,
    )


async def _validate_cron_user(user_id: str) -> bool:
    """Liveness check called before constructing a forged ``User`` for a fire.

    Default implementation accepts any non-empty user id. Operators that
    integrate a real identity store can monkey-patch this symbol to
    deactivate or revoke firing for users that no longer exist. Returning
    False from this hook causes the scheduler to log a warning, disable the
    cron, and skip the firing.
    """
    return bool(user_id)


class CronScheduler:
    """Periodically fires due cron jobs by creating runs."""

    def __init__(self) -> None:
        """Initialize the scheduler state for the background polling loop."""
        self._task: asyncio.Task[None] | None = None
        self._running = False

    async def start(self) -> None:
        """Start the background polling task if the scheduler is enabled."""
        self._running = True
        self._task = asyncio.create_task(self._loop())
        logger.info(
            "Cron scheduler started",
            interval_seconds=settings.cron.CRON_POLL_INTERVAL_SECONDS,
            claim_seconds=settings.cron.CRON_CLAIM_DURATION_SECONDS,
        )

    async def stop(self) -> None:
        """Stop the background polling task and wait for cancellation to finish."""
        self._running = False
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        logger.info("Cron scheduler stopped")

    async def _loop(self) -> None:
        """Tick then sleep so overdue crons are claimed on the very first iteration.

        Sleep-before-tick would delay post-restart recovery by the full poll
        interval (default 60s) for any cron that was due during downtime. The
        sleep is in a ``finally`` block so a persistent _tick failure (DB down,
        session factory not initialised) cannot spin the loop at CPU speed.
        """
        interval = settings.cron.CRON_POLL_INTERVAL_SECONDS
        while self._running:
            try:
                await self._tick()
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("Error in cron scheduler tick")
            try:
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                break

    async def _tick(self) -> None:
        """Find all due crons and fire a run for each one.

        Each cron runs in its own session so a SQL failure on one cron
        cannot put the shared transaction into ``InFailedSqlTransaction`` and
        silently kill the rest of the batch.
        """
        now = datetime.now(UTC)
        maker = _get_session_maker()

        async with maker() as claim_session:
            due_crons = await self._find_due_crons(claim_session, now)

        if not due_crons:
            logger.debug("Cron tick: no jobs due")
            return

        logger.info("Cron tick: found due jobs", count=len(due_crons))

        for cron in due_crons:
            async with maker() as cron_session:
                try:
                    await self._fire_cron(cron_session, cron)
                except Exception:
                    logger.exception("Failed to fire cron job", cron_id=cron.cron_id)
                    with contextlib.suppress(Exception):
                        await cron_session.rollback()

    @staticmethod
    async def _find_due_crons(session: AsyncSession, now: datetime) -> list[CronORM]:
        """Return enabled crons whose next_run_date has passed."""
        return await CronService(session).get_due_crons(now)

    @staticmethod
    async def _fire_cron(session: AsyncSession, cron: CronORM) -> None:
        """Create a run from the cron's payload and advance next_run_date."""
        now = datetime.now(UTC)
        should_delete_thread = should_delete_stateless_thread(cron)
        run_created = False
        skipped = False

        # Liveness check: refuse to forge a User for a deleted/revoked identity.
        if not await _validate_cron_user(cron.user_id):
            logger.warning(
                "Disabling cron because the owning user failed liveness check",
                cron_id=cron.cron_id,
                user_id=cron.user_id,
            )
            await session.execute(
                update(CronORM)
                .where(CronORM.cron_id == cron.cron_id)
                .values(enabled=False, claimed_until=None, updated_at=now)
            )
            await session.commit()
            return

        run_request = _build_run_create(cron)
        thread_id = cron.thread_id or str(uuid4())
        user = User(
            identity=cron.user_id,
            display_name="cron-scheduler",
            is_authenticated=True,
        )

        try:
            _run_id, _run, _job = await _prepare_run(
                session,
                thread_id,
                run_request,
                user,
                initial_status="pending",
                validate_webhook=False,
            )
            run_created = True
            logger.info("Cron fired run", cron_id=cron.cron_id, run_id=_run_id, thread_id=thread_id)
            if should_delete_thread:
                schedule_background_cleanup(_run_id, thread_id, cron.user_id)
        except HTTPException as exc:
            # Drop the thread writes _prepare_run made before the gate refused the run; the
            # claim/advance commit below must not carry them along.
            await session.rollback()
            if exc.status_code == 409:
                # Busy thread under `reject`, or a HITL pause: that is this occurrence's answer.
                # Re-firing every tick until the thread frees would be `enqueue` in disguise.
                skipped = True
                logger.info(
                    "Cron occurrence skipped: thread busy",
                    cron_id=cron.cron_id,
                    thread_id=thread_id,
                    detail=exc.detail,
                )
            else:
                logger.error(
                    "Cron run creation failed",
                    cron_id=cron.cron_id,
                    status_code=exc.status_code,
                    detail=exc.detail,
                )
            if should_delete_thread:
                await CronScheduler._cleanup_failed_stateless_thread(thread_id, cron)
        except Exception:
            await session.rollback()
            logger.exception("Cron run creation failed unexpectedly", cron_id=cron.cron_id)
            if should_delete_thread:
                await CronScheduler._cleanup_failed_stateless_thread(thread_id, cron)

        if run_created or skipped:
            # Delegate advance/disable to CronService so the rule lives in one place.
            await CronService(session).advance_next_run(cron)
        else:
            # Run setup failed: release the claim so the next tick retries,
            # but leave next_run_date unchanged.
            await session.execute(
                update(CronORM).where(CronORM.cron_id == cron.cron_id).values(claimed_until=None, updated_at=now)
            )
            await session.commit()

    @staticmethod
    async def _cleanup_failed_stateless_thread(thread_id: str, cron: CronORM) -> None:
        """Delete a stateless cron thread when run preparation fails mid-flight."""
        try:
            await delete_thread_by_id(thread_id, cron.user_id)
        except Exception:
            logger.exception(
                "Failed to delete stateless cron thread after run setup error",
                thread_id=thread_id,
                cron_id=cron.cron_id,
            )


# Module-level singleton (matches executor / lease_reaper pattern)
cron_scheduler = CronScheduler()
