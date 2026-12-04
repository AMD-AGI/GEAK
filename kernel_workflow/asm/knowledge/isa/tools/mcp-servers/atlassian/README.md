# Atlassian MCP Server

MCP server for searching and reading AMD Jira issues and Confluence pages. Gives your agent access to internal documentation, specs, and issue trackers.

## Setup

1. Get an API token from [id.atlassian.net](https://id.atlassian.net/manage-profile/security/api-tokens)
2. Install dependencies: `pip install fastmcp httpx`
3. Add to your Claude Code `.mcp.json`:

```json
{
  "mcpServers": {
    "atlassian": {
      "command": "python3",
      "args": ["path/to/tools/mcp-servers/atlassian/server.py"],
      "env": {
        "ATLASSIAN_EMAIL": "your.email@amd.com",
        "ATLASSIAN_API_TOKEN": "your-token-here"
      }
    }
  }
}
```

## Available Tools

| Tool | Description |
|------|-------------|
| `jira_search` | Search Jira issues using JQL |
| `jira_get_issue` | Read a specific issue with comments |
| `jira_list_projects` | List accessible Jira projects |
| `jira_bulk_export` | Export issues as plain text (for corpus building) |
| `confluence_search` | Search Confluence pages using CQL |
| `confluence_get_page` | Read a Confluence page by ID |
| `confluence_list_spaces` | List accessible Confluence spaces |
| `confluence_get_children` | List child pages of a Confluence page |

## Instances

- **amd-hub** (`amd-hub.atlassian.net`): Engineering Jira
- **amd** (`amd.atlassian.net`): Corporate Jira + Confluence
