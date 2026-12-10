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
from googleapiclient.discovery import build as gbuild
from jira import JIRA

import config
from embeddings import embed_documents
from gmail_auth import get_gmail_credentials

GMAIL_LOOKBACK_DAYS = 180   # how far back to index emails
JIRA_LOOKBACK_DAYS = 180    # how far back to index issues
GMAIL_MAX = 200             # cap so indexing doesn't run forever
JIRA_MAX = 200


def get_collection():
    client = chromadb.PersistentClient(path=config.CHROMA_PATH)
    return client.get_or_create_collection(
        config.CHROMA_COLLECTION, metadata={"hnsw:space": "cosine"}
    )


def _upsert(collection, ids, docs, metadatas):
    """Embed with Gemini ourselves so indexing and querying use the same model."""
    if not ids:
        return
    print(f"  Embedding {len(docs)} documents (free tier: ~100 per minute)...", flush=True)
    vectors = [v.tolist() for v in embed_documents(docs)]
    collection.upsert(ids=ids, documents=docs, embeddings=vectors, metadatas=metadatas)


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

    _upsert(collection, ids, docs, metadatas)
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

    _upsert(collection, ids, docs, metadatas)
    return len(ids)


def main() -> list[str]:
    """Index Gmail, then Jira. A source that fails (e.g. an expired Gmail
    token) is reported and skipped so the other still gets indexed.
    Returns the problems, empty when everything worked."""
    collection = get_collection()
    problems = []

    for name, index, unit in (("Gmail", index_gmail, "emails"), ("Jira", index_jira, "issues")):
        print(f"Indexing {name}...", flush=True)
        try:
            print(f"  Indexed {index(collection)} {unit}.", flush=True)
        except Exception as e:
            problems.append(f"{name}: {e}")
            print(f"  Skipped {name}: {e}", flush=True)

    print(f"\nTotal documents in collection: {collection.count()}")
    print(f"Indexed at: {datetime.now().isoformat()}")
    return problems


if __name__ == "__main__":
    main()
