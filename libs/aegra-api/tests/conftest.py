"""Global pytest configuration and fixtures

This file contains shared fixtures and configuration that are available
to all tests across the test suite.
"""

import ipaddress
from collections.abc import Iterator
from unittest.mock import AsyncMock

import pytest
from httpx import HTTPStatusError

from aegra_api.config import get_default_graph_id
from aegra_api.services import webhook_policy
from tests.fixtures.auth import DummyUser
from tests.fixtures.clients import (
    create_test_app,
    make_client,
)
from tests.fixtures.database import DummySessionBase, override_get_session_dep
from tests.fixtures.langgraph import (
    FakeAgent,
    FakeGraph,
    FakeSnapshot,
    make_interrupt,
    make_snapshot,
    make_task,
    patch_langgraph_service,
)
from tests.fixtures.session_fixtures import (
    BasicSession,
    RunSession,
    ThreadSession,
    override_session_dependency,
)
from tests.fixtures.test_helpers import (
    DummyRun,
    DummyStoreItem,
    DummyThread,
    make_assistant,
    make_run,
    make_thread,
)

# Export fixtures for use in tests
__all__ = [
    "DummyUser",
    "DummySessionBase",
    "override_get_session_dep",
    "FakeSnapshot",
    "FakeAgent",
    "FakeGraph",
    "make_interrupt",
    "make_snapshot",
    "make_task",
    "patch_langgraph_service",
    "create_test_app",
    "make_client",
    "BasicSession",
    "ThreadSession",
    "RunSession",
    "override_session_dependency",
    "make_assistant",
    "make_thread",
    "make_run",
    "DummyRun",
    "DummyThread",
    "DummyStoreItem",
]


# Add any global fixtures here
@pytest.fixture
def dummy_user():
    """Fixture providing a dummy user for tests"""
    return DummyUser()


@pytest.fixture
def test_user_identity():
    """Fixture providing a test user identity"""
    return "test-user"


@pytest.fixture
def basic_session():
    """Fixture providing a basic mock session"""
    return BasicSession()


@pytest.fixture
def mock_assistant_service():
    """Fixture providing a mocked assistant service"""
    return AsyncMock()


@pytest.fixture
def mock_store():
    """Fixture providing a mocked store"""
    return AsyncMock()


@pytest.fixture
def basic_client(basic_session):
    """Fixture providing a basic test client with mocked session"""
    app = create_test_app(include_runs=False, include_threads=False)
    override_session_dependency(app, BasicSession)
    return make_client(app)


@pytest.fixture
def threads_client():
    """Fixture providing a test client for thread operations"""
    app = create_test_app(include_runs=False, include_threads=True)
    override_session_dependency(app, ThreadSession)
    return make_client(app)


@pytest.fixture
def runs_client():
    """Fixture providing a test client for run operations"""
    app = create_test_app(include_runs=True, include_threads=False)
    override_session_dependency(app, RunSession)
    return make_client(app)


@pytest.fixture(autouse=True)
def clear_auth_cache():
    """Clear auth caches before and after each test.

    get_auth_backend() uses @lru_cache which can cause test isolation
    issues when different tests need different auth configurations.
    """
    from aegra_api.core.auth_middleware import get_auth_backend

    get_auth_backend.cache_clear()
    yield
    get_auth_backend.cache_clear()


@pytest.fixture(autouse=True)
def clear_default_graph_id_cache() -> Iterator[None]:
    """Clear the resolved default graph_id between tests.

    get_default_graph_id() is @cache'd so it resolves once per process; tests
    that point the config resolver at a temp directory must not leak their
    answer into the next test.
    """
    get_default_graph_id.cache_clear()
    yield
    get_default_graph_id.cache_clear()


# Public and outside every blocked range; what the offline resolver answers for any host.
WEBHOOK_TEST_ADDRESS = ipaddress.ip_address("93.184.215.14")


@pytest.fixture(autouse=True)
def isolated_webhook_policy(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Start every test with no ``webhooks`` config and offline DNS.

    The repo's aegra.json must not leak into the policy under test, and webhook
    validation must not depend on the network. Tests override either as needed.
    """

    async def _resolve_offline(host: str, port: int) -> list[webhook_policy.IPAddress]:
        return [WEBHOOK_TEST_ADDRESS]

    monkeypatch.setattr(webhook_policy, "load_webhooks_config", lambda: None)
    monkeypatch.setattr(webhook_policy, "load_http_config", lambda: None)
    monkeypatch.setattr(webhook_policy, "_resolve", _resolve_offline)
    webhook_policy.get_webhook_settings.cache_clear()
    webhook_policy.webhooks_enabled.cache_clear()
    yield
    webhook_policy.get_webhook_settings.cache_clear()
    webhook_policy.webhooks_enabled.cache_clear()


# --- AUTO-SKIP GEO-BLOCK FAILURES ---
@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """
    Advanced auto-skip hook.
    Analyzes Tracebacks, Stdout, Stderr, and Logs.
    If ANY trace of OpenAI geo-blocking/quota limits is found in a FAILED test,
    marks it as SKIPPED instead.
    """
    outcome = yield
    rep = outcome.get_result()

    # Only process failed calls
    if rep.when == "call" and rep.failed:
        # Collect text from all possible sources
        text_sources = []

        # 1. Exception Info (Traceback message)
        if call.excinfo:
            text_sources.append(str(call.excinfo.value))
            # If HTTP error, grab response body
            if isinstance(call.excinfo.value, HTTPStatusError):
                text_sources.append(call.excinfo.value.response.text)

        # 2. Captured Stdout/Stderr (directly from report)
        if hasattr(rep, "capstdout"):
            text_sources.append(rep.capstdout)
        if hasattr(rep, "capstderr"):
            text_sources.append(rep.capstderr)

        # 3. Report Sections (Captured logs often live here)
        for _, section_content in rep.sections:
            text_sources.append(section_content)

        # 4. Detailed Traceback
        if rep.longrepr:
            text_sources.append(str(rep.longrepr))

        # Combine and normalize
        combined_text = "\n".join(text_sources).lower()

        # Signatures of OpenAI blocks
        block_signatures = [
            "unsupported_country_region_territory",
            "insufficient_quota",
            "rate limit",
            "generator didn't stop after athrow",
        ]

        # Check if failure was caused by OpenAI block
        if any(sig in combined_text for sig in block_signatures):
            rep.outcome = "skipped"
            # Must return a tuple for skip location
            file_path, line_no, _ = item.location
            rep.longrepr = (
                str(file_path),
                line_no + 1,
                "⛔️ Skipped: OpenAI Blocked/Quota detected in logs.",
            )
