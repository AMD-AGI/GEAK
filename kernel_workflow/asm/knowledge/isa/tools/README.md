# Tools

Useful tools and MCP servers for the agent-driven kernel development workflow.

## MCP Servers

| Server | Description |
|--------|-------------|
| [`atlassian/`](mcp-servers/atlassian/) | Search and read AMD Jira issues and Confluence pages. Gives your agent access to internal specs, architecture docs, and issue trackers. |

### What's an MCP server?

[Model Context Protocol](https://modelcontextprotocol.io/) servers give your AI agent access to external data sources. Add them to your Claude Code `.mcp.json` and the agent can search Jira, read Confluence pages, etc. during kernel development.

## Scripts

| Script | Description |
|--------|-------------|
| [`vgpr_liveness.py`](scripts/vgpr_liveness.py) | VGPR liveness analyzer — parses AMDGCN assembly, computes per-register live intervals, finds dead windows, suggests remappings to reduce VGPR pressure and improve occupancy. Supports `--json` output for agent consumption. |

### vgpr_liveness.py

Parses `.s` assembly files (hand-written or llvm-objdump disassembly), classifies every instruction's def/use pattern (MFMA, stores, DS reads/writes, buffer_load_lds, etc.), and builds per-VGPR liveness intervals with conservative loop extension.

```bash
# Basic analysis — auto-targets next occupancy tier
python3 tools/scripts/vgpr_liveness.py kernel.s

# Target a specific VGPR count
python3 tools/scripts/vgpr_liveness.py kernel.s --target-vgprs 128

# JSON output for agent consumption
python3 tools/scripts/vgpr_liveness.py kernel.s --json

# Verbose — show per-instruction def/use classification
python3 tools/scripts/vgpr_liveness.py kernel.s --verbose
```

Output includes: register usage summary, peak simultaneously-live VGPRs, occupancy analysis, remapping suggestions (which high VGPR can move to which dead low VGPR), and occupancy impact.
