"""Example MCP auth provider configuration.

Export this as ``mcp.auth.path`` in aegra.json:

    {
      "mcp": {
        "auth": {
          "path": "./examples/mcp_auth_example.py:mcp_auth"
        }
      }
    }

This file shows a confidential-client OIDCProxy. For public PKCE clients or
custom token verifiers, see the alternatives in ``docs/mcp.md``.
"""

import os

from fastmcp.server.auth.oidc_proxy import OIDCProxy

mcp_auth = OIDCProxy(
    config_url="https://your-idp.com/.well-known/openid-configuration",
    client_id=os.environ.get("MCP_OIDC_CLIENT_ID", "your-client-id"),
    client_secret=os.environ.get("MCP_OIDC_CLIENT_SECRET", "your-client-secret"),
    audience="https://api.example.com",
    required_scopes=["openid", "profile", "email"],
    base_url=os.environ.get("SERVER_URL", "http://localhost:2026") + "/mcp",
)
