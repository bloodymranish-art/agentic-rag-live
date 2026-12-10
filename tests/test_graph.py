"""
Tests for the decompose -> gather -> grade -> synthesize loop, using fake
LLM / gather agents so they run offline without API keys, MCP or Redis.
"""
import asyncio

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.errors import GraphRecursionError

import agent as agent_mod
import config
import observability
from agent import Grade, SubQuestions, ask, build_graph
from guardrails import GuardrailError


class _Structured:
    def __init__(self, producer):
        self.producer = producer

    async def ainvoke(self, prompt):
        result = self.producer(prompt)
        if isinstance(result, Exception):
            raise result
        return result


class FakeLLM:
    """grades: list of Grade objects / exceptions, consumed one per grade call."""

    def __init__(self, sub_questions=("q1",), grades=(), answer="final answer"):
        self.sub_questions = sub_questions
        self.grades = list(grades)
        self.answer = answer
        self.synth_prompt = None

    def with_structured_output(self, schema):
        if schema is SubQuestions:
            if isinstance(self.sub_questions, Exception):
                return _Structured(lambda p: self.sub_questions)
            return _Structured(lambda p: SubQuestions(sub_questions=list(self.sub_questions)))
        if schema is Grade:
            return _Structured(lambda p: self.grades.pop(0))
        raise AssertionError(schema)

    async def ainvoke(self, prompt):
        self.synth_prompt = prompt
        return AIMessage(content=self.answer)


class FakeGather:
    def __init__(self, fail_with=None):
        self.prompts = []
        self.fail_with = fail_with

    async def astream(self, inputs, config=None, stream_mode=None):
        prompt = inputs["messages"][0]["content"]
        self.prompts.append(prompt)
        n = len(self.prompts)
        if self.fail_with:
            yield {"messages": [ToolMessage(content=f"raw tool output {n}", tool_call_id="t1")]}
            raise self.fail_with
        yield {"messages": [AIMessage(content=f"evidence round {n}")]}


@pytest.fixture(autouse=True)
def _tmp_run_log(tmp_path, monkeypatch):
    monkeypatch.setattr(observability, "LOG_PATH", tmp_path / "runs.jsonl")


def _run(llm, gather, question="What changed this week?"):
    graph = build_graph(llm, gather)
    return asyncio.run(ask(graph, question, save_memory=False))


def test_sufficient_first_round():
    llm = FakeLLM(grades=[Grade(sufficient=True)])
    gather = FakeGather()
    result = _run(llm, gather)
    assert result["answer"] == "final answer"
    assert result["iterations"] == 1
    assert result["warnings"] == []
    assert "evidence round 1" in llm.synth_prompt


def test_replans_and_passes_prior_evidence():
    llm = FakeLLM(grades=[
        Grade(sufficient=False, missing=["check PROJ-7 details"]),
        Grade(sufficient=True),
    ])
    gather = FakeGather()
    result = _run(llm, gather)
    assert result["iterations"] == 2
    # Round 2 asks the follow-up AND sees round 1's findings.
    assert "check PROJ-7 details" in gather.prompts[1]
    assert "evidence round 1" in gather.prompts[1]
    assert "Round 2 findings" in result["evidence"]


def test_iteration_cap_forces_synthesis_with_warning():
    llm = FakeLLM(grades=[Grade(sufficient=False, missing=["more"])] * config.MAX_ITERATIONS)
    result = _run(llm, FakeGather())
    assert result["iterations"] == config.MAX_ITERATIONS
    assert any("Stopped after" in w for w in result["warnings"])
    assert result["answer"] == "final answer"


def test_grader_failure_is_visible_not_silent():
    llm = FakeLLM(grades=[ValueError("bad json")])
    result = _run(llm, FakeGather())
    assert result["iterations"] == 1
    assert any("grader failed" in w for w in result["warnings"])


def test_decompose_failure_falls_back_to_question():
    llm = FakeLLM(sub_questions=RuntimeError("boom"), grades=[Grade(sufficient=True)])
    gather = FakeGather()
    result = _run(llm, gather, question="Any urgent Jira issues?")
    assert result["sub_questions"] == []  # grader cleared them after round 1
    assert "Any urgent Jira issues?" in gather.prompts[0]
    assert any("as-is" in w for w in result["warnings"])


def test_tool_call_cap_keeps_partial_evidence():
    llm = FakeLLM(grades=[Grade(sufficient=True)])
    gather = FakeGather(fail_with=GraphRecursionError("limit"))
    result = _run(llm, gather)
    assert "raw tool output 1" in result["evidence"]
    assert any("limit" in w for w in result["warnings"])


def test_gather_timeout_keeps_partial_evidence(monkeypatch):
    monkeypatch.setattr(config, "GATHER_TIMEOUT_SECONDS", 0.05)

    class SlowGather(FakeGather):
        async def astream(self, inputs, config=None, stream_mode=None):
            yield {"messages": [ToolMessage(content="early result", tool_call_id="t1")]}
            await asyncio.sleep(5)

    result = _run(FakeLLM(grades=[Grade(sufficient=True)]), SlowGather())
    assert "early result" in result["evidence"]
    assert any("timed out" in w for w in result["warnings"])


def test_ask_rejects_bad_input_before_calling_llm():
    llm = FakeLLM()
    gather = FakeGather()
    with pytest.raises(GuardrailError):
        _run(llm, gather, question="   ")
    assert gather.prompts == []


def test_mcp_servers_get_environment(monkeypatch):
    monkeypatch.setenv("JIRA_URL", "https://example.atlassian.net")
    spec = agent_mod._mcp_server("jira_mcp_server.py")
    assert spec["env"]["JIRA_URL"] == "https://example.atlassian.net"
    assert spec["args"][0].endswith("jira_mcp_server.py")
