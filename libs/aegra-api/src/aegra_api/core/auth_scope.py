"""Scope queries the way auth decides: a handler's filter on threads, and who may read an assistant."""

from __future__ import annotations

from functools import cache
from typing import Any

from fastapi import HTTPException
from sqlalchemy import ColumnElement, Select, or_, select, true
from sqlalchemy.ext.asyncio import AsyncSession

from aegra_api.config import AssistantAccess, load_auth_config
from aegra_api.constants import SYSTEM_USER_ID
from aegra_api.core.auth_filters import build_metadata_filter
from aegra_api.core.orm import Assistant as AssistantORM
from aegra_api.core.orm import Thread as ThreadORM
from aegra_api.core.orm import get_session_maker
from aegra_api.models.auth import User


async def scalar_in_session(stmt: Select[Any], session: AsyncSession | None) -> Any:
    """Run on the caller's session when it has one: a second checkout per request can drain the pool."""
    if session is not None:
        return await session.scalar(stmt)
    async with get_session_maker()() as own:
        return await own.scalar(stmt)


async def ensure_thread_visible(
    thread_id: str, user: User, filters: dict[str, Any] | None, *, session: AsyncSession | None = None
) -> None:
    """404 unless the caller's thread matches the handler filter, the answer GET /threads/{id} gives.

    Without this, a filter that hides a thread from GET /threads/{id} still lets its state,
    history and runs be read by anyone who knows the id.
    """
    auth_filter = build_metadata_filter(ThreadORM.metadata_json, filters)
    if auth_filter is None:
        return
    stmt = select(ThreadORM.thread_id).where(
        ThreadORM.thread_id == thread_id, ThreadORM.user_id == user.identity, auth_filter
    )
    if await scalar_in_session(stmt, session) is None:
        raise HTTPException(404, f"Thread '{thread_id}' not found")


@cache
def get_assistant_access() -> AssistantAccess:
    """The configured ``auth.assistant_access``; read once, since every assistant query consults it."""
    auth_config = load_auth_config()
    return auth_config.get("assistant_access", "owner") if auth_config else "owner"


def assistant_read_scope(identity: str) -> ColumnElement[bool]:
    """The owner predicate for assistant reads and run lookups, or none when the auth handler decides."""
    if get_assistant_access() == "handler":
        return true()
    return or_(AssistantORM.user_id == identity, AssistantORM.user_id == SYSTEM_USER_ID)
