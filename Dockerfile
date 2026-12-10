# --- Agentic RAG over live Gmail + Jira ------------------------------------
# Single image: Streamlit UI + agent. The Gmail/Jira MCP servers run as
# stdio subprocesses inside the same container.

FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /uvx /bin/

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Dependencies first (cached layer — only rebuilt when the lockfile changes).
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY . .

ENV PATH="/app/.venv/bin:$PATH" \
    CHROMA_PATH=/app/data/chroma \
    RUN_LOG_PATH=/app/data/run_logs.jsonl \
    GMAIL_CREDENTIALS_PATH=/app/secrets/credentials.json \
    GMAIL_TOKEN_PATH=/app/secrets/token.json \
    GMAIL_ALLOW_BROWSER_AUTH=false

# Run as an unprivileged user; /app/data is where volumes get mounted.
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /app/data /app/secrets \
    && chown -R appuser:appuser /app/data
USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

CMD ["streamlit", "run", "app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
