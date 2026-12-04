from fastapi import HTTPException
from redis.exceptions import RedisError
from sqlalchemy import text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from aegra_api.core.orm import RunIdReservation
from aegra_api.services.broker import broker_manager


async def validate_client_run_id(session: AsyncSession, run_id: str) -> None:
    ready = await session.scalar(
        text(
            "SELECT EXISTS (SELECT 1 FROM pg_trigger "
            "WHERE tgrelid = to_regclass('runs') AND tgname = 'reserve_run_id' "
            "AND NOT tgisinternal AND tgenabled IN ('O', 'A'))"
        )
    )
    if ready is not True:
        raise HTTPException(status_code=503, detail="Apply run-ID reservation migrations before using client run IDs")
    try:
        retained = await broker_manager.has_retained_run_state(run_id)
    except (RedisError, OSError):
        raise HTTPException(status_code=503, detail="Cannot validate retained run state") from None
    if retained:
        # Retired IDs predating the migration may survive only in runtime state.
        await session.execute(insert(RunIdReservation).values(run_id=run_id).on_conflict_do_nothing())
        await session.commit()
        raise HTTPException(status_code=409, detail="Run ID already exists")
