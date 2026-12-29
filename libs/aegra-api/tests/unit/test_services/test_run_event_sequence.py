"""Unit tests for durable run event sequence helpers."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from unittest.mock import AsyncMock, patch

import pytest

from aegra_api.services.run_event_sequence import (
    read_event_sequence,
    record_event_sequence,
    reserve_event_sequence,
)


def _session_maker(session: AsyncMock) -> Callable[[], AbstractAsyncContextManager[AsyncMock]]:
    @asynccontextmanager
    async def _ctx() -> AsyncIterator[AsyncMock]:
        yield session

    return _ctx


@pytest.mark.asyncio
async def test_read_event_sequence_returns_high_water_or_zero() -> None:
    session = AsyncMock()
    session.scalar = AsyncMock(side_effect=[42, None])

    with patch("aegra_api.services.run_event_sequence._get_session_maker", return_value=_session_maker(session)):
        assert await read_event_sequence("run-1", "user-1") == 42
        assert await read_event_sequence("run-1", "user-1") == 0


@pytest.mark.asyncio
async def test_reserve_event_sequence_commits_and_returns_scalar() -> None:
    session = AsyncMock()
    session.scalar = AsyncMock(return_value=100)
    session.commit = AsyncMock()

    with patch("aegra_api.services.run_event_sequence._get_session_maker", return_value=_session_maker(session)):
        assert await reserve_event_sequence("run-1", "user-1", 100) == 100

    session.scalar.assert_awaited_once()
    session.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_record_event_sequence_executes_update_and_commits() -> None:
    session = AsyncMock()
    session.execute = AsyncMock()
    session.commit = AsyncMock()

    with patch("aegra_api.services.run_event_sequence._get_session_maker", return_value=_session_maker(session)):
        await record_event_sequence("run-1", "user-1", 7)

    session.execute.assert_awaited_once()
    session.commit.assert_awaited_once()
