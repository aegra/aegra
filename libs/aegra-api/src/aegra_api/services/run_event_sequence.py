"""Durable handoff for event IDs issued while the Redis counter is unavailable."""

from sqlalchemy import func, select, update

from aegra_api.core.orm import Run, _get_session_maker


async def read_event_sequence(run_id: str, user_id: str) -> int:
    async with _get_session_maker()() as session:
        query = select(Run.event_sequence_high_water).where(Run.run_id == run_id, Run.user_id == user_id)
        return int(await session.scalar(query) or 0)


async def reserve_event_sequence(run_id: str, user_id: str, minimum: int) -> int | None:
    async with _get_session_maker()() as session:
        query = (
            update(Run)
            .where(Run.run_id == run_id, Run.user_id == user_id)
            .values(event_sequence_high_water=func.greatest(Run.event_sequence_high_water + 1, minimum))
            .returning(Run.event_sequence_high_water)
        )
        sequence = await session.scalar(query)
        await session.commit()
        return sequence
