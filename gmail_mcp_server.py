"""
MCP server exposing Gmail as tools for the agent.
Run with: python gmail_mcp_server.py

All output is wrapped as untrusted data (see guardrails.py) because email
content is written by third parties and may contain prompt-injection attempts.
"""
import base64

from fastmcp import FastMCP
from googleapiclient.discovery import build

from gmail_auth import GmailAuthError, get_gmail_credentials
from guardrails import clamp_days, clamp_results, wrap_untrusted

mcp = FastMCP("gmail")

MAX_BODY_CHARS = 8000  # long newsletters can blow up the context window


def _get_service():
    # Never open a browser from inside an agent run: fail fast with a clear message.
    creds = get_gmail_credentials(allow_browser=False)
    return build("gmail", "v1", credentials=creds)


def _search(query: str, max_results: int) -> str:
    try:
        service = _get_service()
    except GmailAuthError as e:
        return f"Gmail is unavailable: {e}"
    results = service.users().messages().list(
        userId="me", q=query, maxResults=clamp_results(max_results)
    ).execute()
    messages = results.get("messages", [])

    if not messages:
        return "No emails found matching that query."

    output = []
    for msg in messages:
        msg_data = service.users().messages().get(
            userId="me", id=msg["id"], format="metadata",
            metadataHeaders=["Subject", "From", "Date"]
        ).execute()
        headers = {h["name"]: h["value"] for h in msg_data["payload"]["headers"]}
        snippet = msg_data.get("snippet", "")
        output.append(
            f"ID: {msg['id']}\n"
            f"From: {headers.get('From', 'Unknown')}\n"
            f"Subject: {headers.get('Subject', 'No subject')}\n"
            f"Date: {headers.get('Date', 'Unknown')}\n"
            f"Snippet: {snippet}\n"
        )

    return "\n---\n".join(output)


@mcp.tool()
def search_emails(query: str, max_results: int = 10) -> str:
    """
    Search Gmail using Gmail's search syntax.
    Examples of query: "from:boss@company.com", "subject:project update",
    "after:2026/08/01", "is:unread".
    Returns a summary list of matching emails (id, subject, sender, date, snippet).
    """
    return wrap_untrusted("gmail", _search(query, max_results))


@mcp.tool()
def get_email_body(email_id: str) -> str:
    """
    Fetch the full plain-text body of a specific email by its ID.
    Use search_emails first to find the ID.
    """
    try:
        service = _get_service()
    except GmailAuthError as e:
        return f"Gmail is unavailable: {e}"
    msg = service.users().messages().get(
        userId="me", id=email_id, format="full"
    ).execute()

    def extract_text(payload):
        if payload.get("mimeType") == "text/plain":
            data = payload["body"].get("data", "")
            return base64.urlsafe_b64decode(data).decode("utf-8", errors="ignore")
        if "parts" in payload:
            for part in payload["parts"]:
                text = extract_text(part)
                if text:
                    return text
        return ""

    body = extract_text(msg["payload"])
    if not body:
        return "(No plain-text body found — email may be HTML-only.)"
    if len(body) > MAX_BODY_CHARS:
        body = body[:MAX_BODY_CHARS] + "\n...[truncated]"
    return wrap_untrusted(f"gmail:{email_id}", body)


@mcp.tool()
def get_recent_emails(days: int = 7, max_results: int = 15) -> str:
    """
    Get emails from the last N days. Useful for 'what changed recently' type queries.
    """
    query = f"newer_than:{clamp_days(days)}d"
    return wrap_untrusted("gmail", _search(query, max_results))


if __name__ == "__main__":
    mcp.run(transport="stdio")
