# Agentic RAG over Live Memory and Data

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://agentic-rag-live.streamlit.app)

**Live demo:** [agentic-rag-live.streamlit.app](https://agentic-rag-live.streamlit.app). It's password-protected because it reads a real Gmail inbox and Jira site, so ask the author for access. If nobody has used it for a while it's asleep: click the button to wake it and give it about a minute.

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
| LLM | **Google Gemini** (`gemini-3.5-flash-lite`, set via `LLM_MODEL`) via `langchain-google-genai` | Fast, strong tool-calling, generous free tier; structured outputs (Pydantic) for planning and grading |
| Live data connectors | **MCP (Model Context Protocol)** via `fastmcp` | Standardized tool-serving layer; connectors are portable across any MCP-compatible agent |
| Historical retrieval | **Chroma** + Gemini embeddings | Local, zero-infra vector store for semantic search over archived emails/issues |
| Memory | **Redis** + Gemini embeddings (`gemini-embedding-001`) | Tiered episodic → semantic memory with similarity-based dedup, not a naive "store everything" log. API embeddings keep the Docker image free of PyTorch |
| UI | **Streamlit** | Chat interface with an inspectable reasoning trail (sub-questions, evidence, round count) |
| Observability | **LangSmith** + local JSONL logger | Cloud tracing for deep debugging, local log as an offline-safe backup |
| Guardrails | `guardrails.py` | Input validation, prompt-injection defense on all tool output, tool-call / time / result-size limits, JQL validation |
| Evaluation | `evals/` + `pytest` | Offline unit tests of the graph with fake LLMs; live eval suite for retrieval recall, citations and faithfulness |
| Deployment | **Streamlit Community Cloud** (free) · **Docker Compose** + Caddy on **AWS EC2** · **GitHub Actions** CI/CD | Free hosting that redeploys on every push; the same code runs in Docker on a VM (test → build → push to GHCR → deploy) |
| Scheduling | Windows Task Scheduler (local) / cron (server) | Nightly memory consolidation (episodic → semantic) runs unattended |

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

## Guardrails

The agent reads content written by other people (emails, tickets), so that content is treated as **untrusted**:

- **Prompt-injection defense** — every tool result is wrapped in `<untrusted_data>` tags, the agent's system prompt forbids following instructions inside them, delimiter-spoofing is neutralised, and text that looks like an injection attempt (*"ignore previous instructions…"*) is flagged inline so the agent reports it instead of obeying it.
- **Input validation** — empty, wordless or oversized questions are rejected before any tokens are spent.
- **Cost & runaway limits** — a cap on tool calls per gather round, a per-round timeout and a whole-run timeout. When a limit is hit, the partial evidence is kept and the user sees a warning instead of an error.
- **Clamped tool arguments** — the LLM can't request 10,000 results or a 50-year lookback; Jira project keys are validated before being spliced into JQL.
- **Visible degradation** — if planning, grading or memory fails, the answer still arrives with a warning, instead of the loop silently skipping steps.

The strongest guarantee is architectural: every tool is **read-only**, so even a successful injection can't send email or modify Jira.

---

## Testing & evaluation

```bash
uv run pytest -q                       # offline: graph logic + guardrails, no API keys needed
cp evals/questions.example.jsonl evals/questions.jsonl   # fill in real IDs from your demo data
uv run python evals/run_evals.py       # live: retrieval recall, citation recall, fact coverage, faithfulness, latency
```

The eval set includes multi-hop, unanswerable and prompt-injection cases.

---

## Project structure

```
agentic-rag-live/
├── agent.py                    # LangGraph graph: decompose → gather → grade → synthesize
├── app.py                      # Streamlit UI (optional password gate)
├── config.py                   # All settings, read from environment / .env
├── guardrails.py               # Input validation, injection defense, limits
├── llm.py / embeddings.py      # Gemini chat model + embeddings
├── evals/                      # Eval question set + runner
├── tests/                      # pytest unit tests (offline)
├── gmail_mcp_server.py         # MCP server: Gmail tools
├── jira_mcp_server.py          # MCP server: Jira tools
├── gmail_auth.py                # One-time OAuth2 setup for Gmail
├── memory.py                   # Tiered episodic/semantic memory (Redis)
├── consolidate_memory.py       # Episodic → semantic distillation (scheduled)
├── build_historical_index.py   # Builds the Chroma historical index
├── observability.py            # Local structured run logging
├── run_consolidation.bat       # Windows Task Scheduler entry point
├── make_streamlit_secrets.py   # Builds the Secrets text for Streamlit Community Cloud
├── Dockerfile / docker-compose.yml / Caddyfile   # Container + HTTPS setup
├── .github/workflows/ci-cd.yml # Tests → image → deploy
├── DEPLOY.md                   # Deployment guide: Streamlit Cloud (free) or AWS
├── .env.example                # Template for .env (secrets, not committed)
└── secrets/                    # credentials.json + token.json for Docker (not committed)
```

---

## Setup

### Prerequisites
- Python 3.13+
- [uv](https://astral.sh/uv) package manager
- Docker Desktop (for Redis)
- A Google Cloud project with the Gmail API enabled (OAuth client)
- A Jira Cloud site + API token
- A free [Google AI Studio](https://aistudio.google.com/apikey) key (Gemini)

### Install

```bash
uv sync              # installs exact versions from uv.lock
```

### Configure `.env`

Copy `.env.example` to `.env` and fill in your keys. All tunables (model, limits, timeouts, paths) are documented there and read by `config.py`.

### Start Redis
```bash
docker run -d -p 6379:6379 --name agentic-redis redis:7-alpine
```

### One-time Gmail auth
```bash
uv run python gmail_auth.py
```

### (Optional) Build the historical vector index
```bash
uv run python build_historical_index.py
```
> Upgrading from the old `sentence-transformers` version? Re-run this once: the index now uses Gemini embeddings (collection `historical_data_gemini`). Old Redis memories saved with the previous model are skipped automatically.

### Run
```bash
uv run streamlit run app.py
```

### Run with Docker
```bash
mkdir secrets && cp credentials.json token.json secrets/
docker compose up --build        # → http://localhost:8501
```

### Deploy for free (Streamlit Community Cloud)
No card needed: `uv run python make_streamlit_secrets.py`, then create the app on [share.streamlit.io](https://share.streamlit.io) from this repo (Python 3.13) and paste the generated secrets. Details in **[DEPLOY.md](DEPLOY.md#a-free-streamlit-community-cloud-no-card)**.

### Deploy to AWS
See **[DEPLOY.md](DEPLOY.md#b-aws-ec2--docker-compose--github-actions)**: EC2 + Docker Compose + Caddy (HTTPS), with automatic deploys from GitHub Actions.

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
- Fill the eval set with a demo dataset and publish baseline scores
- Verify citations in answers against gathered evidence
- Redis vector index (RediSearch) instead of scanning all memories
- ECR + OIDC + Secrets Manager for a more production-grade AWS setup

---

## Author
Built by Anish Yadav — [Codeforces](https://codeforces.com/profile/anishbabu) · [CodeChef](https://www.codechef.com/users/anishyadav08)
