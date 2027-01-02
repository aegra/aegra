"""Team-shared assistants: every member of a team reads and runs the team's assistants.

Pair it with ``"assistant_access": "handler"``, which makes the assistants.read and
assistants.search handlers below the only boundary for assistant reads and runs:

{
  "auth": {
    "path": "./team_assistants_auth_example.py:auth",
    "assistant_access": "handler"
  }
}

Only the owner of an assistant can update or delete it. Token format, as in
jwt_mock_auth_example.py: mock-jwt-<user_id>-<role>-<team_id>
"""

from typing import cast

from langgraph_sdk import Auth
from langgraph_sdk.auth.types import (
    AssistantsCreate,
    AssistantsRead,
    AssistantsSearch,
    AssistantsUpdate,
    AuthContext,
    FilterType,
)

auth = Auth()


@auth.authenticate
async def authenticate(headers: dict[str, str]) -> dict[str, str | bool | list[str]]:
    token = headers.get("authorization", "").removeprefix("Bearer ")
    parts = token.split("-")
    if len(parts) != 5 or parts[:2] != ["mock", "jwt"]:
        raise Auth.exceptions.HTTPException(status_code=401, detail="Expected Bearer mock-jwt-<user>-<role>-<team>")
    user_id, role, team_id = parts[2:]
    return {"identity": user_id, "is_authenticated": True, "permissions": [role], "team_id": team_id}


def _team(ctx: AuthContext) -> str | None:
    # Aegra's user model exposes the extra fields authenticate returned as attributes.
    return getattr(ctx.user, "team_id", None)


def _stamp_team(ctx: AuthContext, value: AssistantsCreate | AssistantsUpdate) -> None:
    # The read filter keys on these, so the handler sets them on create and update, never the client.
    value["metadata"] = {**(value.get("metadata") or {}), "team_id": _team(ctx), "created_by": ctx.user.identity}


@auth.on.assistants.create
async def stamp_on_create(ctx: AuthContext, value: AssistantsCreate) -> None:
    _stamp_team(ctx, value)


@auth.on.assistants.update
async def stamp_on_update(ctx: AuthContext, value: AssistantsUpdate) -> None:
    _stamp_team(ctx, value)


def _team_or_built_in(ctx: AuthContext) -> FilterType:
    # Built-in assistants carry created_by "system". The SDK's FilterType has no "$or"; Aegra compiles it.
    return cast(FilterType, {"$or": [{"team_id": _team(ctx)}, {"created_by": "system"}]})


@auth.on.assistants.read
async def read_in_team(ctx: AuthContext, value: AssistantsRead) -> FilterType:
    return _team_or_built_in(ctx)


@auth.on.assistants.search
async def search_in_team(ctx: AuthContext, value: AssistantsSearch) -> FilterType:
    return _team_or_built_in(ctx)
