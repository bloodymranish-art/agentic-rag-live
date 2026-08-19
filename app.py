"""
Streamlit UI for the Agentic RAG over Live Gmail + Jira Data agent.
Run with: streamlit run app.py
"""
import asyncio
import streamlit as st
from agent import build_agent, ask

st.set_page_config(page_title="Agentic RAG — Live Data", page_icon="📊")
st.title("📊 Agentic RAG over Live Gmail + Jira Data")
st.caption("Ask questions across your inbox and Jira projects. The agent decomposes, gathers evidence, and synthesizes an answer.")


@st.cache_resource
def get_agent():
    return asyncio.run(build_agent())


if "messages" not in st.session_state:
    st.session_state.messages = []  # each item: {"role", "content", "sub_questions"?, "evidence"?}

agent = get_agent()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("evidence"):
            with st.expander("🔍 How this answer was put together"):
                st.markdown(f"**Investigation rounds:** {msg.get('iterations', 1)}")
                st.markdown("**Evidence gathered:**")
                st.text(msg["evidence"])

if question := st.chat_input("Ask about your inbox or Jira projects..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Decomposing, gathering evidence, and grading sufficiency..."):
            result = asyncio.run(ask(agent, question))
        st.markdown(result["answer"])
        with st.expander("🔍 How this answer was put together"):
            st.markdown(f"**Investigation rounds:** {result['iterations']}")
            st.markdown("**Evidence gathered:**")
            st.text(result["evidence"])

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "iterations": result["iterations"],
        "evidence": result["evidence"],
    })

with st.sidebar:
    st.markdown("### About")
    st.markdown(
        "This agent decomposes your question, gathers evidence from "
        "Gmail and Jira (live + historical vector search), **grades "
        "whether the evidence is sufficient**, re-plans and searches "
        "again if not (up to 3 rounds), then synthesizes a cited answer "
        "and stores useful facts in memory."
    )
    st.markdown("**Sources connected:**")
    st.markdown("- 📧 Gmail (live + historical index)\n- 🎫 Jira (live + historical index)\n- 🧠 Persistent memory (Redis)")

    st.markdown("---")
    st.markdown("### 📊 Recent runs (observability)")
    from observability import read_recent_runs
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