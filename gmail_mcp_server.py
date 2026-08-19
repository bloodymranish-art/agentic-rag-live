"""
MCP server exposing Gmail as tools for the agent.
Run with: python gmail_mcp_server.py
"""
import base64
from datetime import datetime
from fastmcp import FastMCP
from googleapiclient.discovery import build
from gmail_auth import get_gmail_credentials

mcp = FastMCP("gmail")


def _get_service():
    creds = get_gmail_credentials()
    return build("gmail", "v1", credentials=creds)


@mcp.tool()
def search_emails(query: str, max_results: int = 10) -> str:
    """
    Search Gmail using Gmail's search syntax.
    Examples of query: "from:boss@company.com", "subject:project update",
    "after:2026/08/01", "is:unread".
    Returns a summary list of matching emails (id, subject, sender, date, snippet).
    """
    service = _get_service()
    results = service.users().messages().list(
        userId="me", q=query, maxResults=max_results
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
def get_email_body(email_id: str) -> str:
    """
    Fetch the full plain-text body of a specific email by its ID.
    Use search_emails first to find the ID.
    """
    service = _get_service()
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
    return body if body else "(No plain-text body found — email may be HTML-only.)"


@mcp.tool()
def get_recent_emails(days: int = 7, max_results: int = 15) -> str:
    """
    Get emails from the last N days. Useful for 'what changed recently' type queries.
    """
    query = f"newer_than:{days}d"
    return search_emails(query=query, max_results=max_results)


if __name__ == "__main__":
    mcp.run(transport="stdio")