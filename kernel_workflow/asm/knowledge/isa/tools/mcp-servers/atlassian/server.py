"""MCP server for Atlassian (Jira + Confluence).

Provides search and read tools for Atlassian Cloud instances:
  - amd-hub.atlassian.net (Jira only — engineering projects)
  - amd.atlassian.net     (Jira + Confluence)

Auth: ATLASSIAN_EMAIL + ATLASSIAN_API_TOKEN env vars (API token from id.atlassian.net).
"""

import html
import os
import re
from typing import Optional

import httpx
from fastmcp import FastMCP

mcp = FastMCP("atlassian")

# --- Config ---

INSTANCES = {
    "amd-hub": "https://amd-hub.atlassian.net",
    "amd": "https://amd.atlassian.net",
}

DEFAULT_JIRA_INSTANCE = "amd-hub"
CONFLUENCE_INSTANCE = "amd"


def _auth() -> tuple[str, str]:
    email = os.environ.get("ATLASSIAN_EMAIL", "")
    token = os.environ.get("ATLASSIAN_API_TOKEN", "")
    if not email or not token:
        raise ValueError(
            "ATLASSIAN_EMAIL and ATLASSIAN_API_TOKEN must be set. "
            "Get a token at https://id.atlassian.net/manage-profile/security/api-tokens"
        )
    return (email, token)


def _client(instance: str = "amd-hub") -> httpx.Client:
    base = INSTANCES.get(instance, INSTANCES["amd-hub"])
    email, token = _auth()
    return httpx.Client(
        base_url=base,
        auth=(email, token),
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        timeout=30.0,
    )


# --- ADF (Atlassian Document Format) → plain text ---

def _adf_to_text(node) -> str:
    """Convert Atlassian Document Format JSON to plain text."""
    if isinstance(node, str):
        return node
    if not isinstance(node, dict):
        return ""
    text = node.get("text", "")
    for child in node.get("content", []):
        text += _adf_to_text(child)
    if node.get("type") in ("paragraph", "heading", "bulletList", "orderedList", "listItem"):
        text += "\n"
    if node.get("type") == "codeBlock":
        lang = node.get("attrs", {}).get("language", "")
        text = f"\n```{lang}\n{text}\n```\n"
    if node.get("type") == "table":
        text += "\n"
    return text


def _html_to_text(html_str: str) -> str:
    """Strip HTML tags from Confluence storage format."""
    text = re.sub(r"<[^>]+>", " ", html_str)
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# --- Jira tools ---

@mcp.tool()
def jira_search(
    jql: str,
    instance: str = "amd-hub",
    max_results: int = 20,
) -> str:
    """Search Jira issues using JQL (Jira Query Language).

    Args:
        jql: JQL query string. Examples:
            - 'text ~ "search term"' (full-text search)
            - 'project=MYPROJECT AND status="In Progress"'
            - 'assignee=currentUser() ORDER BY updated DESC'
            - 'issuetype=Bug AND status!=Done'
            - 'labels=my-label ORDER BY updated DESC'
        instance: Atlassian instance — "amd-hub" (engineering, default) or "amd" (corporate).
        max_results: Max issues to return (default 20, max 100).
    """
    with _client(instance) as client:
        resp = client.post(
            "/rest/api/3/search/jql",
            json={
                "jql": jql,
                "maxResults": min(max_results, 100),
                "fields": [
                    "summary", "status", "assignee", "priority",
                    "updated", "labels", "components", "issuetype",
                    "created", "reporter",
                ],
            },
        )
        if resp.status_code != 200:
            return f"Jira search failed ({resp.status_code}): {resp.text[:500]}"
        data = resp.json()

    issues = data.get("issues", [])
    total = data.get("total", len(issues))
    if not issues:
        return f"No results for JQL: {jql}"

    lines = [f"Found {total} issues (showing {len(issues)}):\n"]
    lines.append(f"{'Key':18s} {'Type':12s} {'Status':15s} {'Priority':10s} {'Updated':12s} Summary")
    lines.append("-" * 120)

    for issue in issues:
        f = issue["fields"]
        key = issue["key"]
        itype = f.get("issuetype", {}).get("name", "?")
        status = f.get("status", {}).get("name", "?")
        priority = f.get("priority", {}).get("name", "?")
        updated = f.get("updated", "?")[:10]
        summary = f.get("summary", "")[:60]
        lines.append(f"{key:18s} {itype:12s} {status:15s} {priority:10s} {updated:12s} {summary}")

    return "\n".join(lines)


@mcp.tool()
def jira_get_issue(
    issue_key: str,
    instance: str = "amd-hub",
    include_comments: bool = True,
    max_comments: int = 10,
) -> str:
    """Read a specific Jira issue with full details and comments.

    Args:
        issue_key: Issue key like "PROJECT-1234".
        instance: "amd-hub" (default) or "amd".
        include_comments: Include comments (default True).
        max_comments: Max comments to include (default 10).
    """
    with _client(instance) as client:
        resp = client.get(
            f"/rest/api/3/issue/{issue_key}",
            params={"fields": "summary,description,status,assignee,priority,labels,components,issuetype,created,updated,reporter,comment"},
        )
        if resp.status_code != 200:
            return f"Failed to get {issue_key} ({resp.status_code}): {resp.text[:500]}"
        data = resp.json()

    f = data["fields"]
    lines = [
        f"# {issue_key}: {f.get('summary', '')}",
        "",
        f"Type: {f.get('issuetype', {}).get('name', '?')}",
        f"Status: {f.get('status', {}).get('name', '?')}",
        f"Priority: {f.get('priority', {}).get('name', '?')}",
        f"Assignee: {f.get('assignee', {}).get('displayName', 'Unassigned') if f.get('assignee') else 'Unassigned'}",
        f"Reporter: {f.get('reporter', {}).get('displayName', '?') if f.get('reporter') else '?'}",
        f"Labels: {', '.join(f.get('labels', [])) or 'none'}",
        f"Components: {', '.join(c.get('name', '') for c in f.get('components', [])) or 'none'}",
        f"Created: {f.get('created', '?')[:10]}",
        f"Updated: {f.get('updated', '?')[:10]}",
        "",
    ]

    # Description
    desc = f.get("description")
    if desc:
        lines.append("## Description\n")
        lines.append(_adf_to_text(desc).strip())
        lines.append("")

    # Comments
    if include_comments:
        comments = f.get("comment", {}).get("comments", [])
        if comments:
            lines.append(f"## Comments ({len(comments)} total)\n")
            for c in comments[:max_comments]:
                author = c.get("author", {}).get("displayName", "?")
                created = c.get("created", "?")[:16].replace("T", " ")
                body = _adf_to_text(c.get("body", {})).strip()
                lines.append(f"**{author}** ({created}):")
                lines.append(body)
                lines.append("")

    return "\n".join(lines)


@mcp.tool()
def jira_list_projects(instance: str = "amd-hub", max_results: int = 50) -> str:
    """List Jira projects you have access to.

    Args:
        instance: "amd-hub" (default) or "amd".
        max_results: Max projects to return (default 50).
    """
    with _client(instance) as client:
        resp = client.get(
            "/rest/api/3/project/search",
            params={"maxResults": max_results},
        )
        if resp.status_code != 200:
            return f"Failed ({resp.status_code}): {resp.text[:500]}"
        data = resp.json()

    projects = data.get("values", [])
    if not projects:
        return "No projects found."

    lines = [f"{'Key':15s} {'Name'}"]
    lines.append("-" * 60)
    for p in projects:
        lines.append(f"{p['key']:15s} {p.get('name', '?')}")

    return "\n".join(lines)


# --- Confluence tools ---

@mcp.tool()
def confluence_search(
    cql: str,
    max_results: int = 20,
) -> str:
    """Search Confluence pages using CQL (Confluence Query Language).

    Confluence only exists on amd.atlassian.net.

    Args:
        cql: CQL query string. Examples:
            - 'text ~ "XGMI bandwidth"' (full-text search)
            - 'space=GPUOPEN AND text ~ "MI300X"'
            - 'label=rocm AND label=architecture'
            - 'title = "MI300X Architecture Overview"'
            - 'contributor=currentUser() AND lastModified > now("-30d")'
        max_results: Max results (default 20).
    """
    with _client(CONFLUENCE_INSTANCE) as client:
        resp = client.get(
            "/wiki/rest/api/content/search",
            params={"cql": cql, "limit": min(max_results, 50)},
        )
        if resp.status_code != 200:
            return f"Confluence search failed ({resp.status_code}): {resp.text[:500]}"
        data = resp.json()

    results = data.get("results", [])
    total = data.get("totalSize", data.get("size", len(results)))
    if not results:
        return f"No Confluence pages found for: {cql}"

    lines = [f"Found {total} pages (showing {len(results)}):\n"]
    lines.append(f"{'ID':12s} {'Space':10s} {'Type':8s} Title")
    lines.append("-" * 80)

    for r in results:
        page_id = r.get("id", "?")
        space = r.get("space", {}).get("key", "?") if "space" in r else "?"
        ptype = r.get("type", "?")
        title = r.get("title", "?")[:60]
        lines.append(f"{page_id:12s} {space:10s} {ptype:8s} {title}")

    return "\n".join(lines)


@mcp.tool()
def confluence_get_page(
    page_id: str,
    max_chars: int = 20000,
    offset: int = 0,
) -> str:
    """Read a Confluence page by its ID. Returns the page content as plain text.

    Args:
        page_id: Page ID (from search results).
        max_chars: Max characters to return (default 20000, 0 for unlimited).
        offset: Character offset for pagination (default 0).
    """
    with _client(CONFLUENCE_INSTANCE) as client:
        resp = client.get(
            f"/wiki/rest/api/content/{page_id}",
            params={"expand": "body.storage,version,space"},
        )
        if resp.status_code != 200:
            return f"Failed to get page {page_id} ({resp.status_code}): {resp.text[:500]}"
        data = resp.json()

    title = data.get("title", "?")
    space = data.get("space", {}).get("key", "?")
    version = data.get("version", {}).get("number", "?")
    body_html = data.get("body", {}).get("storage", {}).get("value", "")
    content = _html_to_text(body_html)
    total_len = len(content)

    header = f"# {title}\n\nSpace: {space} | Version: {version} | Total chars: {total_len:,}"

    if offset > 0:
        content = content[offset:]
        header += f"\nShowing from offset {offset:,}"

    if max_chars > 0 and len(content) > max_chars:
        content = content[:max_chars]
        next_offset = offset + max_chars
        content += f"\n\n[... truncated. Total: {total_len:,} chars. Next: confluence_get_page({page_id}, offset={next_offset})]"

    return f"{header}\n\n{content}"


@mcp.tool()
def confluence_list_spaces(max_results: int = 50) -> str:
    """List Confluence spaces you have access to.

    Args:
        max_results: Max spaces to return (default 50).
    """
    with _client(CONFLUENCE_INSTANCE) as client:
        resp = client.get(
            "/wiki/rest/api/space",
            params={"limit": max_results},
        )
        if resp.status_code != 200:
            return f"Failed ({resp.status_code}): {resp.text[:500]}"
        data = resp.json()

    spaces = data.get("results", [])
    if not spaces:
        return "No spaces found."

    lines = [f"{'Key':15s} {'Type':10s} Name"]
    lines.append("-" * 60)
    for s in spaces:
        lines.append(f"{s['key']:15s} {s.get('type', '?'):10s} {s.get('name', '?')}")

    return "\n".join(lines)


@mcp.tool()
def confluence_get_children(
    page_id: str,
    max_results: int = 50,
) -> str:
    """List child pages of a Confluence page.

    Args:
        page_id: Parent page ID.
        max_results: Max children to return (default 50).
    """
    with _client(CONFLUENCE_INSTANCE) as client:
        resp = client.get(
            f"/wiki/rest/api/content/{page_id}/child/page",
            params={"limit": max_results},
        )
        if resp.status_code != 200:
            return f"Failed ({resp.status_code}): {resp.text[:500]}"
        data = resp.json()

    children = data.get("results", [])
    if not children:
        return f"No child pages for {page_id}."

    lines = [f"{'ID':12s} Title"]
    lines.append("-" * 60)
    for c in children:
        lines.append(f"{c['id']:12s} {c.get('title', '?')}")

    return "\n".join(lines)


@mcp.tool()
def jira_bulk_export(
    jql: str,
    instance: str = "amd-hub",
    max_results: int = 100,
    include_comments: bool = True,
) -> str:
    """Export Jira issues as plain text. Returns concatenated issue text.

    Each issue includes summary, description, and comments as a single text block.

    Args:
        jql: JQL query string.
        instance: "amd-hub" (default) or "amd".
        max_results: Max issues to export (default 100, max 100).
        include_comments: Include comments in export (default True).
    """
    fields = ["summary", "description", "status", "labels", "components", "issuetype"]
    if include_comments:
        fields.append("comment")

    with _client(instance) as client:
        resp = client.post(
            "/rest/api/3/search/jql",
            json={
                "jql": jql,
                "maxResults": min(max_results, 100),
                "fields": fields,
            },
        )
        if resp.status_code != 200:
            return f"Export failed ({resp.status_code}): {resp.text[:500]}"
        data = resp.json()

    issues = data.get("issues", [])
    total = data.get("total", 0)
    if not issues:
        return f"No issues found for: {jql}"

    blocks = [f"Exported {len(issues)} of {total} total issues.\n"]

    for issue in issues:
        f = issue["fields"]
        parts = [
            f"--- {issue['key']}: {f.get('summary', '')} ---",
            f"Type: {f.get('issuetype', {}).get('name', '?')} | Status: {f.get('status', {}).get('name', '?')}",
            f"Labels: {', '.join(f.get('labels', []))}",
            f"Components: {', '.join(c.get('name', '') for c in f.get('components', []))}",
        ]

        desc = f.get("description")
        if desc:
            parts.append("")
            parts.append(_adf_to_text(desc).strip())

        if include_comments:
            comments = f.get("comment", {}).get("comments", [])
            for c in comments:
                author = c.get("author", {}).get("displayName", "?")
                body = _adf_to_text(c.get("body", {})).strip()
                if body:
                    parts.append(f"\n[{author}]: {body}")

        blocks.append("\n".join(parts))
        blocks.append("")

    return "\n".join(blocks)


def main():
    mcp.run()


if __name__ == "__main__":
    main()
