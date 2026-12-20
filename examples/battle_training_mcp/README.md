# Battle Training Streamable HTTP MCP Example

This example demonstrates how to connect an Aegra graph factory (`@asynccontextmanager` with `ServerRuntime[BattleTrainingContext]`) to a keyless, read-only Streamable HTTP MCP server:

- **Endpoint**: `https://api.battle.training/mcp`
- **Auth**: None required (keyless read-only)
- **Lifecycle**: Full MCP Streamable HTTP handshake (`initialize` → `notifications/initialized` → `tools/list` → `tools/call`)

## Configuration (`aegra.json`)

```json
{
  "graphs": {
    "battle_training_mcp": "./examples/battle_training_mcp/graph.py:graph"
  }
}
```

## Running Unit Tests

```bash
python -m unittest examples/battle_training_mcp/test_battle_training_mcp.py
```

## Live Verification

```bash
python -c "
import asyncio
from examples.battle_training_mcp import BattleTrainingMCPClient

async def main():
    async with BattleTrainingMCPClient() as client:
        tools = await client.list_tools()
        print('Discovered tools:', len(tools))
        ladder = await client.get_ladder(limit=5)
        print('get_ladder keys:', list(ladder.keys()))

asyncio.run(main())
"
```
