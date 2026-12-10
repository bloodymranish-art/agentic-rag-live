"""
Streamlit UI for the Agentic RAG over Live Gmail + Jira Data agent.
Run with: streamlit run app.py
"""
import asyncio
import hmac
import os
import threading

import streamlit as st


def _export_streamlit_secrets() -> None:
    """Streamlit Community Cloud delivers settings as st.secrets (TOML).
    Copy the top-level values into os.environ before `config` is imported,
    so config.py and the Gmail/Jira MCP subprocesses see them like a .env."""
    try:
        secrets = st.secrets.to_dict()
    except Exception:  # no secrets.toml (local run): .env is used instead
        return
    for key, value in secrets.items():
        if isinstance(value, (str, int, float, bool)):
            os.environ.setdefault(key, str(value))


_export_streamlit_secrets()

import config  # noqa: E402  (must come after the secrets export)
from agent import ask, build_agent  # noqa: E402
from guardrails import GuardrailError  # noqa: E402
from observability import read_recent_runs  # noqa: E402

st.set_page_config(page_title="Agentic RAG — Live Data", page_icon="📊")


def _require_password() -> None:
    """Simple shared-password gate. Enabled when APP_PASSWORD is set — always
    set it when the app is on the internet, it reads a real inbox."""
    if not config.APP_PASSWORD or st.session_state.get("authed"):
        return
    st.title("🔒 Agentic RAG")
    pwd = st.text_input("Password", type="password")
    if pwd:
        if hmac.compare_digest(pwd.encode(), config.APP_PASSWORD.encode()):
            st.session_state.authed = True
            st.rerun()
        st.error("Wrong password.")
    st.stop()


_require_password()

st.title("📊 Agentic RAG over Live Gmail + Jira Data")
st.caption("Ask questions across your inbox and Jira projects. The agent decomposes, gathers evidence, and synthesizes an answer.")


@st.cache_resource
def get_agent():
    return asyncio.run(build_agent())


@st.cache_resource
def history_index_status() -> dict:
    """With BUILD_INDEX_ON_START (hosts without a persistent disk), build the
    historical index once per app process, in a background thread, if it is
    empty. The returned dict is updated by that thread for the sidebar."""
    status = {"state": "off"}
    if not config.BUILD_INDEX_ON_START:
        return status

    import build_historical_index

    if build_historical_index.get_collection().count() > 0:
        status["state"] = "ready"
        return status

    def worker():
        try:
            problems = build_historical_index.main()
            status["state"] = "ready" if not problems else "incomplete: " + "; ".join(problems)
        except Exception as e:  # the app keeps working without history
            status["state"] = f"failed: {e}"

    status["state"] = "building"
    threading.Thread(target=worker, name="history-index", daemon=True).start()
    return status


def _show_details(msg: dict) -> None:
    for w in msg.get("warnings") or []:
        st.warning(w, icon="⚠️")
    if msg.get("evidence"):
        with st.expander("🔍 How this answer was put together"):
            st.markdown(f"**Investigation rounds:** {msg.get('iterations', 1)}")
            st.markdown("**Evidence gathered:**")
            st.text(msg["evidence"])


if "messages" not in st.session_state:
    st.session_state.messages = []  # each item: {"role", "content", "evidence"?, "warnings"?}

agent = get_agent()
index_status = history_index_status()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            _show_details(msg)

if question := st.chat_input("Ask about your inbox or Jira projects...", max_chars=config.MAX_QUESTION_CHARS):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Decomposing, gathering evidence, and grading sufficiency..."):
                result = asyncio.run(ask(agent, question))
        except (GuardrailError, TimeoutError) as e:
            st.error(str(e))
            st.session_state.messages.pop()  # don't keep the rejected question
            st.stop()
        except Exception as e:
            st.error(f"Something went wrong while answering: {e}")
            st.stop()

        reply = {
            "role": "assistant",
            "content": result["answer"],
            "iterations": result["iterations"],
            "evidence": result["evidence"],
            "warnings": result.get("warnings", []),
        }
        st.markdown(reply["content"])
        _show_details(reply)

    st.session_state.messages.append(reply)

with st.sidebar:
    st.markdown("### About")
    st.markdown(
        "This agent decomposes your question, gathers evidence from "
        "Gmail and Jira (live + historical vector search), **grades "
        "whether the evidence is sufficient**, re-plans and searches "
        f"again if not (up to {config.MAX_ITERATIONS} rounds), then synthesizes a cited answer "
        "and stores useful facts in memory."
    )
    st.markdown("**Sources connected:**")
    memory_kind = (
        "in-app, resets on restart" if config.REDIS_URL.startswith("memory://") else "Redis"
    )
    st.markdown(
        "- 📧 Gmail (live + historical index)\n- 🎫 Jira (live + historical index)\n"
        f"- 🧠 Persistent memory ({memory_kind})"
    )
    if index_status["state"] == "building":
        st.caption("⏳ Historical index is being built in the background (a few minutes).")
    elif index_status["state"] not in ("ready", "off"):
        st.caption(f"⚠️ Historical index {index_status['state']}")
    st.markdown("**Guardrails:** input validation · prompt-injection defense · tool-call & time limits")

    st.markdown("---")
    st.markdown("### 📊 Recent runs (observability)")
    recent = read_recent_runs(limit=5)
    if not recent:
        st.caption("No runs logged yet.")
    else:
        for run in recent:
            with st.expander(f"{run['question'][:40]}... ({run['total_seconds']}s)"):
                st.markdown(f"**Total time:** {run['total_seconds']}s")
                st.markdown(f"**Nodes executed:** {len(run['node_events'])}")
                for event in run["node_events"]:
                    st.caption(f"→ {event['node']} @ {event['elapsed_seconds']}s")
