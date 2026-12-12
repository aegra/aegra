# MCP (Model Context Protocol) Support

Aegra exposes your assistants as [MCP](https://modelcontextprotocol.io/) tools at `POST /mcp` using the official MCP Python SDK (streamable HTTP, stateless JSON responses).

Each tool is one **assistant** the caller can see — the same set `POST /assistants/search` would return for that user. Listing and calling tools go through the existing assistant search and `POST /runs/wait` services, so auth handlers (`assistants` search/read, `threads.create_run`, etc.) apply the same way as REST.

## Quick Start

MCP is **enabled by default**. Start Aegra and connect any MCP client to:

```
http://localhost:2026/mcp
```

### Claude Desktop

Add to your Claude Desktop config (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "aegra": {
      "url": "http://localhost:2026/mcp"
    }
  }
}
```

### Cursor

Add to `.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "aegra": {
      "url": "http://localhost:2026/mcp"
    }
  }
}
```

### Python (MCP client)

```python
import asyncio
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

async def main() -> None:
    async with streamablehttp_client("http://localhost:2026/mcp") as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            print([t.name for t in tools.tools])
            if tools.tools:
                result = await session.call_tool(
                    tools.tools[0].name,
                    {"messages": [{"role": "user", "content": "Hello"}]},
                )
                print(result)

asyncio.run(main())
```

## How It Works

1. **`tools/list`** — runs assistant search as the authenticated user (paginated; cursor is a string offset). Tool names are assistant names cleaned to MCP’s allowed character set.
2. **`tools/call`** — resolves the tool name to an assistant the user can see, then runs it like `POST /runs/wait` (ephemeral thread, same auth chain, wait, cleanup).
3. **Auth** — `/mcp` uses the same Aegra auth backend as the Agent Protocol routes. Unauthenticated requests get `401`.
4. **Transport** — `POST` only (GET/DELETE → `405`). Origin must be absent, match `http.cors.allow_origins`, or be loopback; otherwise `403`.

Successful calls return the final graph state as JSON text. Failed runs return `isError: true` with the error message. Interrupted runs return `isError: true` with a short pause message and interrupt payload (resuming via MCP elicitation is a follow-up).

## Authentication

Configure Aegra auth as usual (`auth.path` in `aegra.json`). MCP does not have a separate auth provider or `mcp.*` config block — pass the same credentials your REST clients use (for example a `Authorization` bearer header).

## Disabling MCP

```json
{
  "http": {
    "disable_mcp": true
  }
}
```

| Setting | Default | Description |
|---------|---------|-------------|
| `http.disable_mcp` | `false` | Disable the MCP endpoint at `/mcp` |

## Security Notes

- MCP is on by default; disable it if you do not need it.
- Tool visibility follows assistant search auth filters for the current user.
- Tool execution runs the same `threads.create_run` / assistants read auth path as REST wait.
- Origin checks follow the streamable HTTP guidance (CORS allow-list + loopback).
