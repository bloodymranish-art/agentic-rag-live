"""
Builds a local Chroma vector index over historical Gmail + Jira data.

This is separate from the conversational memory in memory.py (which
remembers what was discussed) — this indexes the actual source data
(past emails, past issues) so the agent can semantically search history
without needing to construct the perfect Gmail/JQL query every time.

Run manually whenever you want to (re)index:
    uv run python build_historical_index.py

Safe to re-run — uses upsert, so existing entries get updated, not duplicated.
"""
import os
from datetime import datetime

import chromadb
from dotenv import load_dotenv
from googleapiclient.discovery import build as gbuild
from jira import JIRA

from gmail_auth import get_gmail_credentials

load_dotenv()

CHROMA_PATH = "./chroma_data"
COLLECTION_NAME = "historical_data"

GMAIL_LOOKBACK_DAYS = 180   # how far back to index emails
JIRA_LOOKBACK_DAYS = 180    # how far back to index issues
GMAIL_MAX = 200             # cap so indexing doesn't run forever
JIRA_MAX = 200


def get_collection():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_or_create_collection(COLLECTION_NAME)


def index_gmail(collection):
    creds = get_gmail_credentials()
    service = gbuild("gmail", "v1", credentials=creds)

    query = f"newer_than:{GMAIL_LOOKBACK_DAYS}d"
    results = service.users().messages().list(
        userId="me", q=query, maxResults=GMAIL_MAX
    ).execute()
    messages = results.get("messages", [])

    ids, docs, metadatas = [], [], []
    for msg in messages:
        msg_data = service.users().messages().get(
            userId="me", id=msg["id"], format="metadata",
            metadataHeaders=["Subject", "From", "Date"]
        ).execute()
        headers = {h["name"]: h["value"] for h in msg_data["payload"]["headers"]}
        snippet = msg_data.get("snippet", "")

        subject = headers.get("Subject", "No subject")
        sender = headers.get("From", "Unknown")
        date = headers.get("Date", "Unknown")

        doc_text = f"Email from {sender}, subject: {subject}. {snippet}"

        ids.append(f"gmail:{msg['id']}")
        docs.append(doc_text)
        metadatas.append({
            "source": "gmail",
            "id": msg["id"],
            "subject": subject,
            "sender": sender,
            "date": date,
        })

    if ids:
        collection.upsert(ids=ids, documents=docs, metadatas=metadatas)
    return len(ids)


def index_jira(collection):
    jira_url = os.environ["JIRA_URL"]
    jira_email = os.environ["JIRA_EMAIL"]
    jira_token = os.environ["JIRA_API_TOKEN"]

    client = JIRA(server=jira_url, basic_auth=(jira_email, jira_token))

    jql = f"updated >= -{JIRA_LOOKBACK_DAYS}d ORDER BY updated DESC"
    issues = client.search_issues(jql, maxResults=JIRA_MAX)

    ids, docs, metadatas = [], [], []
    for issue in issues:
        f = issue.fields
        assignee = f.assignee.displayName if f.assignee else "Unassigned"
        description = (f.description or "")[:500]

        doc_text = (
            f"Jira issue {issue.key}: {f.summary}. "
            f"Status: {f.status.name}. Assignee: {assignee}. {description}"
        )

        ids.append(f"jira:{issue.key}")
        docs.append(doc_text)
        metadatas.append({
            "source": "jira",
            "id": issue.key,
            "summary": f.summary,
            "status": f.status.name,
            "assignee": assignee,
            "updated": str(f.updated),
        })

    if ids:
        collection.upsert(ids=ids, documents=docs, metadatas=metadatas)
    return len(ids)


def main():
    collection = get_collection()

    print("Indexing Gmail...")
    gmail_count = index_gmail(collection)
    print(f"  Indexed {gmail_count} emails.")

    print("Indexing Jira...")
    jira_count = index_jira(collection)
    print(f"  Indexed {jira_count} issues.")

    print(f"\nTotal documents in collection: {collection.count()}")
    print(f"Indexed at: {datetime.now().isoformat()}")


if __name__ == "__main__":
    main()
