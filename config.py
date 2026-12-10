"""
Central configuration, read once from environment variables / .env.

Every tunable (model names, paths, limits) lives here so the same code runs
locally and inside Docker — only the environment changes.
"""
import os

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


# --- Models ---
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001")
EMBEDDING_DIM = _int("EMBEDDING_DIM", 768)
# Free tier: ~100 embedded texts/minute (each text in a batch counts).
EMBED_BATCH_SIZE = _int("EMBED_BATCH_SIZE", 50)
EMBED_MAX_RETRIES = _int("EMBED_MAX_RETRIES", 8)
LLM_TIMEOUT_SECONDS = _int("LLM_TIMEOUT_SECONDS", 60)
LLM_MAX_RETRIES = _int("LLM_MAX_RETRIES", 2)

# --- Storage ---
# "memory://" = in-process store instead of a Redis server (used on Streamlit
# Community Cloud, which has no Redis); memories then last until a restart.
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_data")
# New name on purpose: the old collection was embedded with a different model
# (384-dim MiniLM) and can't be queried with Gemini (768-dim) vectors.
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "historical_data_gemini")
RUN_LOG_PATH = os.getenv("RUN_LOG_PATH", "run_logs.jsonl")
# Hosts without a persistent disk (Streamlit Community Cloud): rebuild the
# historical index in the background when the app starts, if it's empty.
BUILD_INDEX_ON_START = _bool("BUILD_INDEX_ON_START", False)

# --- Gmail OAuth ---
GMAIL_CREDENTIALS_PATH = os.getenv("GMAIL_CREDENTIALS_PATH", "credentials.json")
GMAIL_TOKEN_PATH = os.getenv("GMAIL_TOKEN_PATH", "token.json")
# The token's JSON text, for hosts where secrets are settings, not files
# (Streamlit Community Cloud). Takes precedence over GMAIL_TOKEN_PATH.
GMAIL_TOKEN_JSON = os.getenv("GMAIL_TOKEN_JSON", "")
# Opening a browser for OAuth only works on your own machine. Set to false on
# servers/containers so a missing token fails fast with a clear message.
GMAIL_ALLOW_BROWSER_AUTH = _bool("GMAIL_ALLOW_BROWSER_AUTH", True)

# --- Agent loop ---
MAX_ITERATIONS = _int("MAX_ITERATIONS", 3)          # gather -> grade rounds
MAX_SUB_QUESTIONS = _int("MAX_SUB_QUESTIONS", 5)

# --- Memory ---
MEMORY_DEDUP_THRESHOLD = _float("MEMORY_DEDUP_THRESHOLD", 0.92)
EPISODIC_TTL_DAYS = _int("EPISODIC_TTL_DAYS", 14)

# --- Guardrails / cost limits ---
MAX_QUESTION_CHARS = _int("MAX_QUESTION_CHARS", 1000)
MAX_TOOL_CALLS_PER_ROUND = _int("MAX_TOOL_CALLS_PER_ROUND", 12)
GATHER_TIMEOUT_SECONDS = _int("GATHER_TIMEOUT_SECONDS", 120)
RUN_TIMEOUT_SECONDS = _int("RUN_TIMEOUT_SECONDS", 420)
MAX_TOOL_RESULTS = _int("MAX_TOOL_RESULTS", 25)     # cap on max_results the LLM may request
MAX_LOOKBACK_DAYS = _int("MAX_LOOKBACK_DAYS", 365)
PRIOR_EVIDENCE_CHARS = _int("PRIOR_EVIDENCE_CHARS", 6000)

# --- UI ---
# If set, the Streamlit app asks for this password before showing anything.
# Always set it when the app is reachable from the internet.
APP_PASSWORD = os.getenv("APP_PASSWORD", "")
