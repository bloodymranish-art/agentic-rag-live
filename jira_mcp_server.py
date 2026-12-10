"""
MCP server exposing Jira as tools for the agent.
Run with: python jira_mcp_server.py

All output is wrapped as untrusted data (see guardrails.py) because issue
text and comments are written by other people.
"""
import os

from fastmcp import FastMCP
from jira import JIRA

import config  # noqa: F401  (loads .env)
from guardrails import GuardrailError, clamp_days, clamp_results, validate_project_key, wrap_untrusted

mcp = FastMCP("jira")


def _get_client() -> JIRA:
    return JIRA(
        server=os.environ["JIRA_URL"],
        basic_auth=(os.environ["JIRA_EMAIL"], os.environ["JIRA_API_TOKEN"]),
    )


def _search(jql: str, max_results: int) -> str:
    client = _get_client()
    issues = client.search_issues(jql, maxResults=clamp_results(max_results, default=15))

    if not issues:
        return "No issues found matching that query."

    output = []
    for issue in issues:
        f = issue.fields
        assignee = f.assignee.displayName if f.assignee else "Unassigned"
        output.append(
            f"Key: {issue.key}\n"
            f"Summary: {f.summary}\n"
            f"Status: {f.status.name}\n"
            f"Assignee: {assignee}\n"
            f"Updated: {f.updated}\n"
        )

    return "\n---\n".join(output)


@mcp.tool()
def search_issues(jql: str, max_results: int = 15) -> str:
    """
    Search Jira issues using JQL (Jira Query Language).
    Examples: 'project = X AND status = "In Progress"',
              'project = X AND updated >= -7d',
              'assignee = currentUser() AND status != Done'.
    Returns key, summary, status, assignee, and last-updated date for each match.
    """
    return wrap_untrusted("jira", _search(jql, max_results))


@mcp.tool()
def get_issue_details(issue_key: str) -> str:
    """
    Fetch full details of one Jira issue by its key (e.g. 'PROJ-123'),
    including description and recent comments.
    """
    client = _get_client()
    issue = client.issue(issue_key)
    f = issue.fields

    comments = client.comments(issue)
    comment_text = "\n".join(
        f"  - {c.author.displayName} ({c.created}): {c.body[:300]}"
        for c in comments[-5:]  # last 5 comments
    ) or "  (no comments)"

    assignee = f.assignee.displayName if f.assignee else "Unassigned"
    description = f.description or "(no description)"

    details = (
        f"Key: {issue.key}\n"
        f"Summary: {f.summary}\n"
        f"Status: {f.status.name}\n"
        f"Assignee: {assignee}\n"
        f"Priority: {f.priority.name if f.priority else 'None'}\n"
        f"Created: {f.created}\n"
        f"Updated: {f.updated}\n"
        f"Description: {description[:1000]}\n"
        f"Recent comments:\n{comment_text}"
    )
    return wrap_untrusted(f"jira:{issue.key}", details)


@mcp.tool()
def get_recent_activity(project_key: str, days: int = 30) -> str:
    """
    Get issues updated in the last N days for a given project.
    Useful for 'what changed recently' type queries.
    project_key example: 'PROJ' (not the full project name).
    """
    try:
        key = validate_project_key(project_key)
    except GuardrailError as e:
        return str(e)
    jql = f"project = {key} AND updated >= -{clamp_days(days, default=30)}d ORDER BY updated DESC"
    return wrap_untrusted("jira", _search(jql, max_results=25))


if __name__ == "__main__":
    mcp.run(transport="stdio")
