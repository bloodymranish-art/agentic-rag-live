# Agentic RAG over Live Memory and Data

A multi-node agentic RAG system that answers questions by reasoning over **live** data sources (Gmail, Jira, Notion) instead of a static document corpus — decomposing questions, gathering evidence across multiple tools, grading whether that evidence is actually sufficient, re-planning when it isn't, and persisting useful facts to memory across sessions.

Built to explore what separates a genuinely *agentic* system from a basic retrieve-then-generate pipeline: planning, reflection, tool orchestration, and state that survives beyond a single conversation.

---

## Why this exists

Most RAG demos answer questions against a fixed PDF or document set. Real work doesn't look like that — the data is scattered across inboxes, issue trackers, and docs, and it keeps changing. Answering "what changed in Project X this quarter, and what are the risks?" well requires:

1. Breaking the question into what evidence is actually needed
2. Deciding which live source(s) can supply that evidence
3. Judging whether what was found is actually enough — not just returning the first thing that looks relevant
4. Going back for more if it isn't
5. Remembering context across sessions without storing every sentence ever exchanged

This project builds that pipeline end to end, against real Gmail and Jira data.

---

## Architecture

```
                         USER QUESTION
                              │
                              ▼
                     ┌─────────────────┐
                     │  Query Decomposer│
                     └────────┬────────┘
                              │
                              ▼
                     ┌─────────────────┐
              ┌──────┤  Gather (Agent) ├──────┐
              │      └─────────────────┘      │
              ▼                                ▼
      ┌───────────────┐              ┌──────────────────┐
      │   MCP Tools    │              │  Vector Search     │
      │  Gmail / Jira   │              │  (Chroma — history) │
      └───────┬───────┘              └─────────┬─────────┘
              └───────────────┬────────────────┘
                              ▼
                      ┌───────────────┐
                      │ Evidence Pool  │
                      └───────┬───────┘
                              ▼
                      ┌───────────────┐
                      │ Evidence Grader│
                      └───────┬───────┘
                              │
                  sufficient? │  not sufficient?
                    ┌─────────┴─────────┐
                    ▼                   ▼
             ┌─────────────┐      Re-plan → back to Gather
             │  Synthesize  │      (max 3 rounds)
             │  + Citations │
             └──────┬──────┘
                     ▼
                  ANSWER
                     │
                     ▼
          Long-Term Memory (Redis)
       episodic → consolidated → semantic
```

**The loop that makes this "agentic" rather than basic RAG:** the Evidence Grader node explicitly judges sufficiency after every gather round. If evidence is thin, it generates targeted follow-up questions and the graph routes back to `gather` — up to 3 rounds — before forcing synthesis. This reflection step is what lets the agent recover from an incomplete first pass instead of confidently answering with partial information.

---

## Screenshots

**Chat interface** — decomposition, live tool calls, and cited answers, all visible in one view:

![Chat overview](screenshots/chat_overview.png)

**Answer with inline citations** — every claim traces back to a specific source (Gmail message ID shown here); the agent also explicitly flags when evidence was incomplete rather than glossing over it:

![Answer with citations](screenshots/answer_with_citations.png)

---

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| Orchestration | **LangGraph** | Explicit state machine, not a black-box agent loop — needed real conditional routing for the grade → re-plan cycle |
| LLM | **Google Gemini (`gemini-3.6-flash`)** via `langchain-google-genai` | Fast, strong tool-calling, generous free tier — swappable to Ollama for fully local/offline use |
| Live data connectors | **MCP (Model Context Protocol)** via `fastmcp` | Standardized tool-serving layer; connectors are portable across any MCP-compatible agent |
| Historical retrieval | **Chroma** | Local, zero-infra vector store for semantic search over archived emails/issues |
| Memory | **Redis** + `sentence-transformers` embeddings | Tiered episodic → semantic memory with similarity-based dedup, not a naive "store everything" log |
| UI | **Streamlit** | Chat interface with an inspectable reasoning trail (sub-questions, evidence, round count) |
| Observability | **LangSmith** + local JSONL logger | Cloud tracing for deep debugging, local log as an offline-safe backup |
| Scheduling | **Windows Task Scheduler** | Nightly memory consolidation (episodic → semantic) runs unattended |

---

## Data sources

| Source | Status | Tools exposed |
|---|---|---|
| 📧 **Gmail** | ✅ Live | `search_emails`, `get_email_body`, `get_recent_emails` |
| 🎫 **Jira** | ✅ Live | `search_issues`, `get_issue_details`, `get_recent_activity` |
| 📓 **Notion** | 🔜 Planned | Integration created; connector build-out in progress |

Each source is its own standalone MCP server (`gmail_mcp_server.py`, `jira_mcp_server.py`) — independently testable via [MCP Inspector](https://github.com/modelcontextprotocol/inspector) before being wired into the agent, and addable/removable from the graph without touching the other connectors.

---

## Memory design

Two genuinely different kinds of memory, on purpose:

- **Conversational memory** (`memory.py`, Redis) — what's been *discussed*. Tiered:
  - **Episodic**: raw, timestamped notes from each exchange, auto-expiring after 14 days
  - **Semantic**: durable facts distilled from episodic memory by an LLM, run nightly via a scheduled job (`consolidate_memory.py`) — not stored on every turn
  - **Dedup**: new memories are checked against existing ones via cosine similarity before being saved, so near-duplicate facts don't pile up
- **Historical data index** (`build_historical_index.py`, Chroma) — the actual *source data itself* (past emails, past issues), embedded for semantic search, separate from what was said about it in conversation

This split matters: a question like "has this come up before" needs the historical index; a question like "what did I tell you my priorities were" needs conversational memory. The agent has tools for both and decides which to use.

---

## Project structure

```
agentic-rag-live/
├── agent.py                    # LangGraph graph: decompose → gather → grade → synthesize
├── app.py                      # Streamlit UI
├── gmail_mcp_server.py         # MCP server: Gmail tools
├── jira_mcp_server.py          # MCP server: Jira tools
├── gmail_auth.py                # One-time OAuth2 setup for Gmail
├── memory.py                   # Tiered episodic/semantic memory (Redis)
├── consolidate_memory.py       # Episodic → semantic distillation (scheduled)
├── build_historical_index.py   # Builds the Chroma historical index
├── observability.py            # Local structured run logging
├── run_consolidation.bat       # Windows Task Scheduler entry point
├── .env                        # Secrets (not committed)
└── credentials.json            # Gmail OAuth client secret (not committed)
```

---

## Setup

### Prerequisites
- Python 3.11+
- [uv](https://astral.sh/uv) package manager
- Docker Desktop (for Redis)
- A Google Cloud project with the Gmail API enabled (OAuth client)
- A Jira Cloud site + API token
- A free [Google AI Studio](https://aistudio.google.com/apikey) key (Gemini)

### Install

```bash
uv venv
.venv\Scripts\Activate.ps1        # Windows
uv add langgraph langchain-community langchain-google-genai langchain-mcp-adapters \
       mcp fastmcp redis chromadb sentence-transformers fastapi uvicorn \
       streamlit python-dotenv google-auth-oauthlib google-auth-httplib2 \
       google-api-python-client jira langsmith
```

### Configure `.env`

```
GOOGLE_API_KEY=your_gemini_key
REDIS_URL=redis://localhost:6379
JIRA_URL=https://your-site.atlassian.net
JIRA_EMAIL=your_email@example.com
JIRA_API_TOKEN=your_jira_token
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_key
LANGSMITH_PROJECT=agentic-rag-live
```

### Start Redis
```bash
docker run -d -p 6379:6379 --name agentic-redis redis/redis-stack-server:latest
```

### One-time Gmail auth
```bash
uv run python gmail_auth.py
```

### (Optional) Build the historical vector index
```bash
uv run python build_historical_index.py
```

### Run
```bash
uv run streamlit run app.py
```

---

## Example query

> "Summarize what's changed in my inbox and Jira this week and flag anything urgent."

The agent will:
1. Decompose this into sub-questions (recent emails, recent Jira activity, anything flagged urgent)
2. Call `get_recent_emails`, `get_recent_activity`, and check `recall_memory` for relevant past context
3. Grade whether that's enough to answer confidently
4. If not, generate follow-up questions and search again (e.g., pull full details on a specific flagged issue)
5. Synthesize a final answer citing specific emails (sender/subject/date) and Jira issues (key/status)
6. Save a compact note of the exchange to episodic memory

---

## What's next
- Notion connector (integration created, MCP server pending)
- Basic eval suite for answer accuracy
- Deploy target (currently local-only)

---

## Author
Built by Harish (Anish Yadav) — [Codeforces](https://codeforces.com/profile/anishbabu) · [CodeChef](https://www.codechef.com/users/anishyadav08)
