"""
LangGraph ReAct-style agent that connects to the Gmail MCP server
and answers questions by deciding which tools to call.
"""
import asyncio
import json
import os
from typing import TypedDict

import chromadb
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import create_react_agent

import memory as mem
from observability import RunLogger

load_dotenv()

CHROMA_PATH = "./chroma_data"
COLLECTION_NAME = "historical_data"

DECOMPOSE_PROMPT = """Break the user's question into 2-5 focused sub-questions
that together would fully answer it. Each sub-question should target a
specific, searchable piece of evidence (e.g. a Gmail search, a memory lookup).

If the question is already simple and single-part, still return it as one
sub-question — don't pad with unnecessary ones.

Return ONLY a JSON array of strings, nothing else. No markdown, no commentary.

User question: {question}
"""

GATHER_PROMPT = """You are an assistant that answers questions by gathering
evidence from the user's Gmail inbox and Jira projects.

You have access to tools:
Gmail:
- search_emails: search using Gmail query syntax (from:, subject:, after:, is:unread, etc.)
- get_email_body: get the full text of one email by its ID
- get_recent_emails: get emails from the last N days
Jira:
- search_issues: search using JQL (Jira Query Language)
- get_issue_details: get full details + comments for one issue by key
- get_recent_activity: get issues updated in the last N days for a project
Memory:
- recall_memory: look up relevant facts remembered from past conversations
- search_historical: semantically search indexed historical Gmail/Jira data
  (use for "has this come up before" type questions, or when you're not sure
  of exact search terms — this complements the live search tools above)

Gather evidence for EACH of these questions using the tools available:

{sub_questions}

Call whatever tools are needed. Once you have enough evidence, summarize your
findings with specific details (sender/subject/date for emails, issue
key/status/assignee for Jira) for each question. Don't skip any — if you find
nothing for one, say so explicitly.
"""

GRADE_PROMPT = """You are grading whether gathered evidence is sufficient to
fully and accurately answer the user's original question.

Original question: {question}

Evidence gathered so far:
{evidence}

Decide:
1. Is this evidence sufficient to answer the question completely and accurately?
2. If NOT sufficient, what specific follow-up questions would fill the gaps?
   (e.g. a detail that was mentioned but not looked up, a related issue/email
   that should be checked, a date range that wasn't covered)

Return ONLY a JSON object, nothing else, no markdown:
{{"sufficient": true or false, "missing": ["follow-up question 1", "..."]}}

If sufficient is true, "missing" should be an empty list.
"""

SYNTHESIZE_PROMPT = """You are writing the final answer to the user's original question.

Original question: {question}

All evidence gathered across the investigation:
{evidence}

Write a clear, concise final answer that:
1. Directly answers the original question.
2. Cites which source each claim comes from (sender/subject/date for emails,
   issue key/status for Jira).
3. Explicitly notes if any evidence was missing or inconclusive.
4. Has no filler — be direct.
"""


@tool
def recall_memory(query: str) -> str:
    """
    Look up relevant facts remembered from past conversations
    (both recent episodic notes and long-term distilled facts).
    Use this when the question might relate to something discussed before.
    """
    results = mem.recall(query, top_k=5)
    if not results:
        return "No relevant memories found."
    return "\n".join(f"- ({r['type']}) {r['content']}" for r in results)


@tool
def search_historical(query: str, top_k: int = 5) -> str:
    """
    Semantically search indexed historical Gmail + Jira data (past emails
    and issues, indexed via build_historical_index.py). Use this for
    'what happened before / has this come up historically' type questions,
    especially when you don't know the exact search terms for a live query.
    This searches PAST/ARCHIVED data — for the current state of something,
    prefer the live Gmail/Jira tools instead.
    """
    try:
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        collection = client.get_collection(COLLECTION_NAME)
    except Exception:
        return "Historical index not built yet. Run build_historical_index.py first."

    results = collection.query(query_texts=[query], n_results=top_k)

    docs = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    if not docs:
        return "No relevant historical data found."

    output = []
    for doc, meta in zip(docs, metadatas):
        source = meta.get("source", "unknown")
        if source == "gmail":
            output.append(f"[Gmail] {meta.get('subject')} — from {meta.get('sender')} ({meta.get('date')})\n{doc}")
        elif source == "jira":
            output.append(f"[Jira {meta.get('id')}] {meta.get('summary')} — status: {meta.get('status')}, updated: {meta.get('updated')}\n{doc}")
        else:
            output.append(doc)

    return "\n---\n".join(output)


class GraphState(TypedDict):
    question: str
    sub_questions: list[str]      # current round's questions to investigate
    evidence: str                  # accumulated evidence across all rounds
    iterations: int                # how many gather->grade rounds have run
    sufficient: bool               # grader's verdict
    answer: str


MAX_ITERATIONS = 3  # hard cap so re-planning can't loop forever


def _content_to_text(content) -> str:
    """Normalize a LangChain message's .content (str or list-of-blocks) to plain text."""
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return str(content)


async def build_agent():
    """
    Returns the compiled LangGraph graph. Callers use ask(agent, question).

    Graph shape:
        decompose -> gather -> grade -> (sufficient? synthesize : gather)
                                              |
                                              v (after MAX_ITERATIONS)
                                          synthesize (forced)
    """
    client = MultiServerMCPClient(
        {
            "gmail": {
                "command": "uv",
                "args": ["run", "python", "gmail_mcp_server.py"],
                "transport": "stdio",
            },
            "jira": {
                "command": "uv",
                "args": ["run", "python", "jira_mcp_server.py"],
                "transport": "stdio",
            },
        }
    )
    tools = await client.get_tools()
    tools.append(recall_memory)
    tools.append(search_historical)

    llm = ChatGoogleGenerativeAI(model="gemini-3.6-flash", temperature=0)

    gather_agent = create_react_agent(model=llm, tools=tools)

    def _parse_json_block(content, fallback):
        text = _content_to_text(content).strip()
        if text.startswith("```"):
            text = text.strip("`").lstrip("json").strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return fallback

    async def decompose_node(state: GraphState) -> dict:
        prompt = DECOMPOSE_PROMPT.format(question=state["question"])
        response = await llm.ainvoke(prompt)
        sub_questions = _parse_json_block(response.content, [state["question"]])
        if not isinstance(sub_questions, list) or not sub_questions:
            sub_questions = [state["question"]]
        return {"sub_questions": sub_questions, "evidence": "", "iterations": 0}

    async def gather_node(state: GraphState) -> dict:
        sub_q_text = "\n".join(f"- {q}" for q in state["sub_questions"])
        prompt = GATHER_PROMPT.format(sub_questions=sub_q_text)
        result = await gather_agent.ainvoke(
            {"messages": [{"role": "user", "content": prompt}]}
        )
        new_evidence = _content_to_text(result["messages"][-1].content)

        # Accumulate evidence across rounds rather than overwriting it
        combined = state.get("evidence", "")
        if combined:
            combined += f"\n\n--- Round {state['iterations'] + 1} findings ---\n{new_evidence}"
        else:
            combined = new_evidence

        return {"evidence": combined, "iterations": state["iterations"] + 1}

    async def grade_node(state: GraphState) -> dict:
        prompt = GRADE_PROMPT.format(
            question=state["question"], evidence=state["evidence"]
        )
        response = await llm.ainvoke(prompt)
        parsed = _parse_json_block(response.content, {"sufficient": True, "missing": []})

        sufficient = bool(parsed.get("sufficient", True))
        missing = parsed.get("missing", []) or []

        # Force-stop once we've hit the iteration cap, regardless of verdict
        if state["iterations"] >= MAX_ITERATIONS:
            sufficient = True

        return {"sufficient": sufficient, "sub_questions": missing}

    async def synthesize_node(state: GraphState) -> dict:
        prompt = SYNTHESIZE_PROMPT.format(
            question=state["question"], evidence=state["evidence"]
        )
        response = await llm.ainvoke(prompt)
        return {"answer": _content_to_text(response.content)}

    def route_after_grade(state: GraphState) -> str:
        return "synthesize" if state["sufficient"] else "gather"

    graph = StateGraph(GraphState)
    graph.add_node("decompose", decompose_node)
    graph.add_node("gather", gather_node)
    graph.add_node("grade", grade_node)
    graph.add_node("synthesize", synthesize_node)

    graph.set_entry_point("decompose")
    graph.add_edge("decompose", "gather")
    graph.add_edge("gather", "grade")
    graph.add_conditional_edges(
        "grade", route_after_grade, {"synthesize": "synthesize", "gather": "gather"}
    )
    graph.add_edge("synthesize", END)

    compiled = graph.compile()
    return compiled


async def ask(agent, question: str) -> dict:
    """
    Runs the graph via astream() so we can log each node's output as it
    executes (for observability), then returns the final accumulated state.
    """
    run_logger = RunLogger(question)

    state = {"question": question}
    async for step in agent.astream({"question": question}):
        # step is a dict like {"node_name": {partial state updates}}
        for node_name, node_output in step.items():
            run_logger.log_node(node_name, node_output)
            state.update(node_output)

    answer = state["answer"]
    run_logger.finish(answer)

    # Save a raw episodic note of this exchange (not the full transcript —
    # just a compact record). Consolidation into semantic memory happens
    # separately, not on every turn.
    mem.remember(f"User asked: '{question}' | Answer given: '{answer[:300]}'",
                 memory_type="episodic", importance=0.4)

    return state


async def _main():
    agent = await build_agent()
    print("Agent ready. Type a question (or 'quit').\n")
    while True:
        q = input("You: ")
        if q.strip().lower() in ("quit", "exit"):
            break
        result = await ask(agent, q)
        print(f"\nIterations (gather->grade rounds): {result['iterations']}")
        print(f"Agent: {result['answer']}\n")


if __name__ == "__main__":
    asyncio.run(_main())