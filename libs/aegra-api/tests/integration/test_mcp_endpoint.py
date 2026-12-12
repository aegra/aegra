"""Integration tests for the MCP endpoint."""

import json
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from aegra_api.adapters.mcp_adapter import mcp_lifespan, mount_mcp
from aegra_api.models.auth import User

MCP_HEADERS: dict[str, str] = {
    "Content-Type": "application/json",
    "Accept": "application/json, text/event-stream",
}


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    async with mcp_lifespan():
        yield


def _make_mcp_app() -> FastAPI:
    app = FastAPI(lifespan=_lifespan)
    mount_mcp(app)
    return app


@pytest.fixture
def mcp_client() -> Iterator[TestClient]:
    app = _make_mcp_app()
    with TestClient(app) as client:
        yield client


def _parse_mcp_response(resp: Any) -> dict[str, Any]:
    content_type = resp.headers.get("content-type", "")
    if "text/event-stream" in content_type or resp.text.lstrip().startswith("event:") or "data: " in resp.text:
        for line in resp.text.strip().split("\n"):
            if line.startswith("data: "):
                return json.loads(line[6:])
        raise AssertionError(f"No SSE data line found: {resp.text!r}")
    return resp.json()


def test_unmounted_mcp_returns_404() -> None:
    app = FastAPI()
    with TestClient(app) as client:
        resp = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert resp.status_code == 404


def test_mcp_get_returns_405(mcp_client: TestClient) -> None:
    with patch(
        "aegra_api.adapters.mcp_adapter._authenticate_scope",
        new_callable=AsyncMock,
        return_value=User(identity="alice", is_authenticated=True, permissions=[]),
    ):
        resp = mcp_client.get("/mcp")
    assert resp.status_code == 405
    assert resp.headers.get("allow") == "POST"


def test_mcp_bad_origin_returns_403(mcp_client: TestClient) -> None:
    with (
        patch("aegra_api.adapters.mcp_adapter._cors_allowed_origins", return_value=["https://app.example"]),
        patch(
            "aegra_api.adapters.mcp_adapter._authenticate_scope",
            new_callable=AsyncMock,
            return_value=User(identity="alice", is_authenticated=True, permissions=[]),
        ),
    ):
        resp = mcp_client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            headers={"Origin": "https://evil.example", **MCP_HEADERS},
        )
    assert resp.status_code == 403


def test_mcp_auth_rejects_unauthenticated(mcp_client: TestClient) -> None:
    with patch(
        "aegra_api.adapters.mcp_adapter._authenticate_scope",
        new_callable=AsyncMock,
        side_effect=HTTPException(status_code=401, detail="Authentication required"),
    ):
        resp = mcp_client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "0.0.1"},
                },
            },
            headers=MCP_HEADERS,
        )
    assert resp.status_code == 401


def test_mcp_initialize_succeeds_when_authenticated(mcp_client: TestClient) -> None:
    with patch(
        "aegra_api.adapters.mcp_adapter._authenticate_scope",
        new_callable=AsyncMock,
        return_value=User(identity="alice", is_authenticated=True, permissions=[]),
    ):
        resp = mcp_client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "0.0.1"},
                },
            },
            headers=MCP_HEADERS,
        )
    assert resp.status_code == 200, resp.text
    data = _parse_mcp_response(resp)
    assert data.get("jsonrpc") == "2.0"
    assert "result" in data
