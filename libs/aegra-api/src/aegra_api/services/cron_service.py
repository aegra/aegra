"""Service layer for cron job business logic.

Handles CRUD operations on cron records and delegates run creation
to the existing run preparation pipeline.
"""

from datetime import UTC, datetime, timedelta
from typing import Any, cast
from urllib.parse import urlparse, urlunparse
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import structlog
from croniter import croniter
from fastapi import Depends, HTTPException
from sqlalchemy import CursorResult, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from aegra_api.constants import SYSTEM_USER_ID
from aegra_api.core.auth_filters import build_metadata_filter
from aegra_api.core.orm import Assistant as AssistantORM
from aegra_api.core.orm import Cron as CronORM
from aegra_api.core.orm import get_session
from aegra_api.models.crons import (
    CronCountRequest,
    CronCreate,
    CronResponse,
    CronSearchRequest,
    CronUpdate,
    OnRunCompleted,
)
from aegra_api.services.langgraph_service import LangGraphService, get_langgraph_service
from aegra_api.services.webhook_policy import ensure_webhook_allowed
from aegra_api.settings import settings
from aegra_api.utils.assistants import resolve_assistant_id
from aegra_api.utils.jsonb import jsonb_patch, jsonb_shallow_merge

logger = structlog.getLogger(__name__)


def _build_payload(request: CronCreate | CronUpdate) -> dict[str, Any]:
    """Extract run-related fields into the payload JSONB blob.

    Keep this list in sync with the fields _build_run_create maps onto
    RunCreate — accepting a field here without forwarding it there means
    every scheduled run silently drops the user's value.
    """
    payload: dict[str, Any] = {}
    for field in (
        "input",
        "config",
        "context",
        "interrupt_before",
        "interrupt_after",
        "webhook",
        "multitask_strategy",
        "stream_mode",
        "stream_subgraphs",
        "timezone",
        "durability",
        "checkpoint_during",
    ):
        value = getattr(request, field, None)
        if value is not None:
            payload[field] = value
    return payload


def _is_seconds_cron(schedule: str) -> bool:
    """Return True when schedule uses 6 fields (seconds as first field)."""
    return len(schedule.split()) == 6


def _is_valid_schedule(schedule: str) -> bool:
    """Validate a cron expression by parsing AND iterating once.

    Some malformed expressions (out-of-range step values, impossible day
    combinations) only raise on iteration, not construction.
    """
    seconds = _is_seconds_cron(schedule)
    try:
        it = croniter(schedule, datetime.now(UTC), second_at_beginning=seconds)
        it.get_next(datetime)
        return True
    except (ValueError, KeyError):
        return False


def _resolve_timezone(timezone: str | None) -> ZoneInfo | None:
    """Return a ZoneInfo for *timezone* or ``None`` when invalid/absent.

    The scheduler tolerates stored timezones that became invalid (tzdata
    upgrade, OS update) by falling back to UTC and logging a warning so a
    cron is never permanently stuck.
    """
    if timezone is None:
        return None
    try:
        return ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, KeyError):
        logger.warning("Invalid stored timezone, falling back to UTC", timezone=timezone)
        return None


def _compute_next_run(
    schedule: str,
    *,
    now: datetime | None = None,
    timezone: str | None = None,
) -> datetime:
    """Compute the next run date from a cron schedule expression, returned in UTC.

    When *timezone* is an IANA timezone string (e.g. ``"America/New_York"``),
    the schedule is evaluated in that timezone so wall-clock expressions like
    ``0 9 * * *`` fire at 09:00 local time instead of 09:00 UTC.

    Supports both standard 5-field expressions and 6-field seconds-first
    expressions (e.g. ``*/30 * * * * *`` = every 30 seconds).
    """
    base = now or datetime.now(UTC)
    tz = _resolve_timezone(timezone)
    if tz is not None:
        base = base.astimezone(tz)
    second_at_beginning = _is_seconds_cron(schedule)
    result = croniter(schedule, base, second_at_beginning=second_at_beginning).get_next(datetime)
    # Normalise to UTC for storage regardless of what timezone croniter used.
    if result.tzinfo is None:
        return result.replace(tzinfo=UTC)
    return result.astimezone(UTC)


def _mask_webhook_credentials(url: str) -> str:
    """Strip userinfo from a webhook URL before surfacing it back to clients.

    Webhooks like ``https://user:token@host/path`` leak the credential on
    every read of the cron. We retain the host/path so callers can still
    audit destination, but the secret never round-trips.
    """
    try:
        parsed = urlparse(url)
    except ValueError:
        return url
    if not parsed.hostname:
        return url
    netloc = parsed.hostname
    if parsed.port is not None:
        netloc = f"{netloc}:{parsed.port}"
    return urlunparse(parsed._replace(netloc=netloc))


def _redact_payload(payload: dict[str, Any] | None) -> dict[str, Any]:
    """Return a copy of *payload* with webhook credentials masked."""
    if not payload:
        return {}
    masked = dict(payload)
    webhook = masked.get("webhook")
    if isinstance(webhook, str) and webhook:
        masked["webhook"] = _mask_webhook_credentials(webhook)
    return masked


def _cron_to_response(row: CronORM) -> CronResponse:
    """Convert ORM row to Pydantic response, mapping ``metadata_dict`` → ``metadata``."""
    return CronResponse(
        cron_id=str(row.cron_id),
        assistant_id=str(row.assistant_id),
        thread_id=row.thread_id,
        on_run_completed=cast(OnRunCompleted | None, row.on_run_completed),
        end_time=row.end_time,
        schedule=row.schedule,
        created_at=row.created_at,
        updated_at=row.updated_at,
        payload=_redact_payload(row.payload),
        user_id=row.user_id,
        next_run_date=row.next_run_date,
        metadata=row.metadata_dict or {},
        enabled=row.enabled,
    )


def should_delete_stateless_thread(cron: CronORM) -> bool:
    """Return True when a stateless cron should drop its ephemeral thread.

    Stateless = the cron is not bound to a thread. ``on_run_completed``
    defaults to ``"delete"`` and only ``"keep"`` opts out.
    """
    return cron.thread_id is None and cron.on_run_completed != "keep"


class CronService:
    """CRUD service for cron jobs."""

    def __init__(self, session: AsyncSession, langgraph_service: LangGraphService | None = None) -> None:
        """Store the database session and optional LangGraph dependency."""
        self.session = session
        self.langgraph_service = langgraph_service

    def _get_available_graphs(self) -> dict[str, Any]:
        """Return the configured graphs, requiring LangGraphService when needed."""
        if self.langgraph_service is None:
            raise RuntimeError("LangGraphService is required for graph-aware cron operations")
        return self.langgraph_service.list_graphs()

    def _resolve_assistant_identifier(self, requested_id: str) -> str:
        """Resolve graph IDs to their canonical assistant IDs for cron operations."""
        available_graphs = self._get_available_graphs()
        return resolve_assistant_id(requested_id, available_graphs)

    async def create_cron(
        self,
        request: CronCreate,
        user_identity: str,
        *,
        thread_id: str | None = None,
    ) -> CronORM:
        """Create a new cron job record.

        Returns the ORM row so the caller (API layer) can also trigger
        the first run and return the ``Run`` response.
        """
        # Schedule: validate format AND seconds-feature gate.
        if _is_seconds_cron(request.schedule) and not settings.cron.CRON_ALLOW_SECONDS_SCHEDULE:
            raise HTTPException(
                422,
                "6-field (seconds) cron schedules are disabled. Enable CRON_ALLOW_SECONDS_SCHEDULE to allow them.",
            )
        if not _is_valid_schedule(request.schedule):
            raise HTTPException(422, f"Invalid cron schedule: {request.schedule}")

        # Validate timezone when provided. We refuse invalid TZs at create
        # time even though the scheduler now falls back to UTC at run time.
        if request.timezone is not None:
            try:
                ZoneInfo(request.timezone)
            except (ZoneInfoNotFoundError, KeyError):
                raise HTTPException(422, f"Invalid timezone: {request.timezone}")

        await ensure_webhook_allowed(request.webhook)

        # Per-user cap to prevent one tenant from exhausting the scheduler.
        max_per_user = settings.cron.CRON_MAX_PER_USER
        if max_per_user > 0:
            existing = await self.session.scalar(
                select(func.count()).select_from(CronORM).where(CronORM.user_id == user_identity)
            )
            if (existing or 0) >= max_per_user:
                raise HTTPException(
                    429,
                    f"Cron limit reached: a single user may own at most {max_per_user} crons.",
                )

        available_graphs = self._get_available_graphs()
        requested_assistant_id = str(request.assistant_id)
        resolved_assistant_id = resolve_assistant_id(requested_assistant_id, available_graphs)

        # Scope to caller (or system): without it, a user could pin another
        # user's assistant — and its private config — onto a cron.
        assistant = await self.session.scalar(
            select(AssistantORM).where(
                AssistantORM.assistant_id == resolved_assistant_id,
                or_(AssistantORM.user_id == user_identity, AssistantORM.user_id == SYSTEM_USER_ID),
            )
        )
        if not assistant:
            raise HTTPException(404, f"Assistant '{request.assistant_id}' not found")

        # Validate the assistant's graph exists
        if assistant.graph_id not in available_graphs:
            raise HTTPException(404, f"Graph '{assistant.graph_id}' not found for assistant")

        payload = _build_payload(request)
        now = datetime.now(UTC)
        # Advance past the immediate first occurrence since _trigger_first_run
        # fires a run right away when ``enabled`` is not False. We skip to the
        # second occurrence so the scheduler does not fire a duplicate run
        # seconds after creation. When the caller suppresses the first run
        # (enabled=False) the scheduler picks up the regular first occurrence.
        first_occ = _compute_next_run(request.schedule, now=now, timezone=request.timezone)
        will_fire_immediately = request.enabled is not False
        next_run = (
            _compute_next_run(request.schedule, now=first_occ, timezone=request.timezone)
            if will_fire_immediately
            else first_occ
        )

        cron_orm = CronORM(
            cron_id=str(uuid4()),
            assistant_id=resolved_assistant_id,
            thread_id=thread_id,
            user_id=user_identity,
            schedule=request.schedule,
            payload=payload,
            metadata_dict=request.metadata or {},
            on_run_completed=request.on_run_completed,
            enabled=request.enabled if request.enabled is not None else True,
            end_time=request.end_time,
            next_run_date=next_run,
            created_at=now,
            updated_at=now,
        )
        self.session.add(cron_orm)
        await self.session.commit()
        await self.session.refresh(cron_orm)

        logger.info("Created cron job", cron_id=cron_orm.cron_id, schedule=request.schedule)
        return cron_orm

    async def update_cron(
        self,
        cron_id: str,
        request: CronUpdate,
        user_identity: str,
        *,
        merge_metadata: bool = False,
    ) -> CronResponse:
        """Update an existing cron job and return the updated ``CronResponse``.

        ``merge_metadata`` means an auth handler set the metadata without the client
        sending any, so it merges onto the stored metadata instead of replacing it.
        """
        # Before the row lock: the check can wait on DNS.
        await ensure_webhook_allowed(request.webhook)
        cron = await self._get_cron_or_404(cron_id, user_identity, lock=True)

        values: dict[str, Any] = {"updated_at": datetime.now(UTC)}
        existing_payload = dict(cron.payload or {})

        if request.timezone is not None:
            try:
                ZoneInfo(request.timezone)
            except (ZoneInfoNotFoundError, KeyError):
                raise HTTPException(422, f"Invalid timezone: {request.timezone}")

        # Schedule
        if request.schedule is not None:
            if _is_seconds_cron(request.schedule) and not settings.cron.CRON_ALLOW_SECONDS_SCHEDULE:
                raise HTTPException(
                    422,
                    "6-field (seconds) cron schedules are disabled. Enable CRON_ALLOW_SECONDS_SCHEDULE to allow them.",
                )
            if not _is_valid_schedule(request.schedule):
                raise HTTPException(422, f"Invalid cron schedule: {request.schedule}")
            values["schedule"] = request.schedule

        # Simple scalar fields
        # The SDK sends an explicit null for end_time=None to clear the end time; omitting it keeps it.
        if "end_time" in request.model_fields_set:
            values["end_time"] = request.end_time
        if request.on_run_completed is not None:
            values["on_run_completed"] = request.on_run_completed
        if request.enabled is not None:
            values["enabled"] = request.enabled

        # Client-sent metadata replaces the stored dict (SDK behavior). Handler-only metadata merges in the
        # UPDATE itself: ``cron`` may still hold the route's read from before the row lock.
        if request.metadata is not None:
            values["metadata_dict"] = (
                jsonb_shallow_merge(CronORM.metadata_dict, jsonb_patch(request.metadata, "metadata_patch"))
                if merge_metadata
                else request.metadata
            )

        # Merge payload fields into existing payload
        new_payload = _build_payload(request)
        if new_payload:
            existing_payload.update(new_payload)
            values["payload"] = existing_payload
        # An explicit null stops the cron calling its webhook; an omitted field leaves it as is.
        if "webhook" in request.model_fields_set and request.webhook is None:
            existing_payload.pop("webhook", None)
            values["payload"] = existing_payload

        # Recompute next_run when schedule/timezone changes OR when re-enabling
        # a cron whose stored next_run_date is already in the past — otherwise
        # the scheduler fires immediately on the next tick.
        needs_recompute = (
            request.schedule is not None
            or request.timezone is not None
            or (request.enabled is True and cron.next_run_date is not None and cron.next_run_date <= datetime.now(UTC))
        )
        if needs_recompute:
            schedule = request.schedule if request.schedule is not None else cron.schedule
            timezone = existing_payload.get("timezone")
            values["next_run_date"] = _compute_next_run(schedule, timezone=timezone)

        result: CursorResult[Any] = await self.session.execute(
            update(CronORM).where(CronORM.cron_id == cron_id, CronORM.user_id == user_identity).values(**values)
        )
        # DML execute() returns CursorResult; the explicit annotation makes
        # ``.rowcount`` reachable without a type: ignore.
        if result.rowcount == 0:
            raise HTTPException(404, f"Cron '{cron_id}' not found")
        await self.session.commit()

        updated = await self.session.scalar(
            select(CronORM).where(CronORM.cron_id == cron_id, CronORM.user_id == user_identity)
        )
        if not updated:
            raise HTTPException(404, f"Cron '{cron_id}' not found")

        logger.info("Updated cron job", cron_id=cron_id)
        return _cron_to_response(updated)

    async def delete_cron(self, cron_id: str, user_identity: str, *, filters: dict[str, Any] | None = None) -> None:
        """Delete a cron job. A crons.delete handler filter that excludes it makes it a 404."""
        cron = await self._get_cron_or_404(cron_id, user_identity, lock=True, filters=filters)
        await self.session.delete(cron)
        await self.session.commit()
        logger.info("Deleted cron job", cron_id=cron_id)

    async def search_crons(
        self,
        request: CronSearchRequest,
        user_identity: str,
        *,
        filters: dict[str, Any] | None = None,
    ) -> list[CronResponse]:
        """Search cron jobs with filters, pagination, and sorting."""
        stmt = select(CronORM).where(CronORM.user_id == user_identity)
        if (auth_filter := build_metadata_filter(CronORM.metadata_dict, filters)) is not None:
            stmt = stmt.where(auth_filter)

        if request.assistant_id is not None:
            resolved_assistant_id = self._resolve_assistant_identifier(request.assistant_id)
            stmt = stmt.where(CronORM.assistant_id == resolved_assistant_id)
        if request.thread_id is not None:
            stmt = stmt.where(CronORM.thread_id == request.thread_id)
        if request.metadata:
            stmt = stmt.where(CronORM.metadata_dict.op("@>")(request.metadata))
        if request.enabled is not None:
            stmt = stmt.where(CronORM.enabled == request.enabled)

        # Sorting
        sort_column = CronORM.created_at
        if request.sort_by == "next_run_date":
            sort_column = CronORM.next_run_date
        elif request.sort_by == "updated_at":
            sort_column = CronORM.updated_at

        if request.sort_order == "desc":
            stmt = stmt.order_by(sort_column.desc())
        else:
            stmt = stmt.order_by(sort_column.asc())

        stmt = stmt.offset(request.offset).limit(request.limit)

        result = await self.session.scalars(stmt)
        return [_cron_to_response(row) for row in result.all()]

    async def count_crons(
        self,
        request: CronCountRequest,
        user_identity: str,
        *,
        filters: dict[str, Any] | None = None,
    ) -> int:
        """Count cron jobs matching filters."""
        stmt = select(func.count()).select_from(CronORM).where(CronORM.user_id == user_identity)
        if (auth_filter := build_metadata_filter(CronORM.metadata_dict, filters)) is not None:
            stmt = stmt.where(auth_filter)

        if request.assistant_id is not None:
            resolved_assistant_id = self._resolve_assistant_identifier(request.assistant_id)
            stmt = stmt.where(CronORM.assistant_id == resolved_assistant_id)
        if request.thread_id is not None:
            stmt = stmt.where(CronORM.thread_id == request.thread_id)
        if request.metadata:
            stmt = stmt.where(CronORM.metadata_dict.op("@>")(request.metadata))

        total = await self.session.scalar(stmt)
        return total or 0

    async def get_due_crons(self, now: datetime | None = None) -> list[CronORM]:
        """Atomically claim enabled cron jobs whose ``next_run_date`` is in the past.

        The claim writes ``claimed_until = now + CRON_CLAIM_DURATION_SECONDS``
        and only matches rows that are not currently claimed. This decouples
        the claim window from the poll interval, so a slow ``_fire_cron`` no
        longer races against the next tick.

        Capped by ``CRON_TICK_BATCH_SIZE`` so a single instance never tries
        to fan out unbounded work in one tick.

        Note on at-least-once semantics: if a worker claims a cron, fires the
        run, and crashes before persisting the next ``next_run_date``, the
        claim eventually expires and the cron is re-claimed. This means runs
        can fire more than once per occurrence under crash conditions.
        Idempotency at the agent level is the operator's responsibility.
        """
        now = now or datetime.now(UTC)
        claim_seconds = settings.cron.CRON_CLAIM_DURATION_SECONDS
        claimed_until = now + timedelta(seconds=claim_seconds)
        batch = settings.cron.CRON_TICK_BATCH_SIZE

        # Phase 1: pick up to N claimable cron_ids in a SELECT ... FOR UPDATE
        # SKIP LOCKED so concurrent pollers across instances see disjoint
        # claims. This avoids racing UPDATE ... RETURNING which has no LIMIT.
        select_stmt = (
            select(CronORM.cron_id)
            .where(
                CronORM.enabled.is_(True),
                CronORM.next_run_date <= now,
                (CronORM.claimed_until.is_(None)) | (CronORM.claimed_until <= now),
            )
            .order_by(CronORM.next_run_date.asc())
            .limit(batch)
            .with_for_update(skip_locked=True)
        )
        ids_result = await self.session.execute(select_stmt)
        cron_ids = [row[0] for row in ids_result.all()]
        if not cron_ids:
            await self.session.commit()
            return []

        update_stmt = (
            update(CronORM)
            .where(CronORM.cron_id.in_(cron_ids))
            .values(claimed_until=claimed_until, updated_at=now)
            .returning(CronORM)
        )
        result = await self.session.execute(update_stmt)
        await self.session.commit()
        return list(result.scalars().all())

    async def advance_next_run(self, cron: CronORM) -> None:
        """Advance ``next_run_date`` to the next occurrence after *now*.

        If the cron has an ``end_time`` that has passed, disable it instead.
        Releases the in-flight claim by clearing ``claimed_until``.
        """
        now = datetime.now(UTC)
        if cron.end_time and now >= cron.end_time:
            await self.session.execute(
                update(CronORM)
                .where(CronORM.cron_id == cron.cron_id)
                .values(enabled=False, claimed_until=None, updated_at=now)
            )
        else:
            timezone = (cron.payload or {}).get("timezone")
            next_run = _compute_next_run(cron.schedule, now=now, timezone=timezone)
            await self.session.execute(
                update(CronORM)
                .where(CronORM.cron_id == cron.cron_id)
                .values(next_run_date=next_run, claimed_until=None, updated_at=now)
            )
        await self.session.commit()

    async def get_owned_cron(self, cron_id: str, user_identity: str) -> CronORM:
        """The caller's cron, or 404."""
        return await self._get_cron_or_404(cron_id, user_identity)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _get_cron_or_404(
        self,
        cron_id: str,
        user_identity: str,
        *,
        lock: bool = False,
        filters: dict[str, Any] | None = None,
    ) -> CronORM:
        """Return the user's cron row or raise a 404 when it does not exist or *filters* excludes it.

        When *lock* is True the row is selected ``FOR UPDATE`` so concurrent
        scheduler ticks cannot race the API write.
        """
        stmt = select(CronORM).where(CronORM.cron_id == cron_id, CronORM.user_id == user_identity)
        if (auth_filter := build_metadata_filter(CronORM.metadata_dict, filters)) is not None:
            stmt = stmt.where(auth_filter)
        if lock:
            stmt = stmt.with_for_update()
        cron = await self.session.scalar(stmt)
        if not cron:
            raise HTTPException(404, f"Cron '{cron_id}' not found")
        return cron


def get_cron_service(
    session: AsyncSession = Depends(get_session),
    langgraph_service: LangGraphService = Depends(get_langgraph_service),
) -> CronService:
    """FastAPI dependency injection for CronService."""
    return CronService(session, langgraph_service)
