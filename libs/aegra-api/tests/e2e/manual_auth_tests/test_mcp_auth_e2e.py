"""Auth-only E2E coverage for the MCP endpoint.

Requires an auth-enabled server (see ``make e2e-auth``).
"""

import json
from typing import Any

import httpx
import pytest

from aegra_api.settings import settings
from tests.e2e._utils import elog
from tests.e2e.manual_auth_tests.test_auth_e2e import get_auth_headers

MCP_HEADERS: dict[str, str] = {
    "Content-Type": "application/json",
    "Accept": "application/json, text/event-stream",
}


def _server_url() -> str:
    return settings.app.SERVER_URL or f"http://localhost:{settings.app.PORT}"


def _parse_mcp_response(resp: httpx.Response) -> dict[str, Any]:
    content_type = resp.headers.get("content-type", "")
    if "text/event-stream" in content_type or resp.text.lstrip().startswith("event:") or "data: " in resp.text:
        for line in resp.text.strip().split("\n"):
            if line.startswith("data: "):
                return json.loads(line[6:])
        raise AssertionError(f"No SSE data line found: {resp.text!r}")
    return resp.json()


@pytest.mark.e2e
@pytest.mark.auth_only
def test_mcp_rejects_unauthenticated_with_401() -> None:
    """POST /mcp without credentials must return HTTP 401 (same auth stack as REST)."""
    url = f"{_server_url()}/mcp"
    response = httpx.post(
        url,
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "auth-e2e", "version": "0.0.1"},
            },
        },
        headers=MCP_HEADERS,
        timeout=10.0,
    )
    assert response.status_code == 401, f"Expected 401, got {response.status_code}: {response.text}"
    elog("MCP without auth", {"url": url, "status": response.status_code})


@pytest.mark.e2e
@pytest.mark.auth_only
def test_mcp_initialize_succeeds_with_auth_token() -> None:
    url = f"{_server_url()}/mcp"
    headers = {**MCP_HEADERS, **get_auth_headers()}
    response = httpx.post(
        url,
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "auth-e2e", "version": "0.0.1"},
            },
        },
        headers=headers,
        timeout=10.0,
    )
    assert response.status_code == 200, f"Expected 200, got {response.status_code}: {response.text}"
    data = _parse_mcp_response(response)
    assert "result" in data
    elog("MCP with auth", {"url": url, "status": response.status_code})
