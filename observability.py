"""
Lightweight local observability layer.
Logs a structured JSON record for every full agent run — question,
sub-questions, iterations, grading verdicts, timing, final answer.

This complements LangSmith (cloud tracing) with a local, dependency-free
log you can inspect offline or show directly in a demo without needing
a browser dashboard.
"""
import json
import time
from datetime import datetime
from pathlib import Path

LOG_PATH = Path("run_logs.jsonl")


class RunLogger:
    """Call start() at the beginning of a graph run, log_node() after each
    node executes, and finish() at the end. Writes one JSON line per run."""

    def __init__(self, question: str):
        self.question = question
        self.started_at = time.time()
        self.node_events = []

    def log_node(self, node_name: str, state_snapshot: dict):
        self.node_events.append({
            "node": node_name,
            "timestamp": datetime.utcnow().isoformat(),
            "elapsed_seconds": round(time.time() - self.started_at, 2),
            # Keep snapshots compact — truncate long fields
            "snapshot": {
                k: (v[:300] + "..." if isinstance(v, str) and len(v) > 300 else v)
                for k, v in state_snapshot.items()
                if k != "question"
            },
        })

    def finish(self, final_answer: str):
        record = {
            "question": self.question,
            "started_at": datetime.utcnow().isoformat(),
            "total_seconds": round(time.time() - self.started_at, 2),
            "node_events": self.node_events,
            "final_answer": final_answer[:500],
        }
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        return record


def read_recent_runs(limit: int = 10) -> list[dict]:
    """Read the most recent N runs from the local log, newest first."""
    if not LOG_PATH.exists():
        return []
    lines = LOG_PATH.read_text(encoding="utf-8").strip().split("\n")
    lines = [l for l in lines if l.strip()]
    records = [json.loads(l) for l in lines[-limit:]]
    return list(reversed(records))
