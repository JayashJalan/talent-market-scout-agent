# tests/test_graph.py
import uuid

from langgraph.types import Command

from src.agent import nodes
from src.agent.graph import build_graph
from src.agent.models import AnswerMerge, ClarityResult, ParsedRequest, PlanDraft


def _fake(clarity_script):
    it = iter(clarity_script)

    def fake(schema, messages, role="planner"):
        if schema is ParsedRequest:
            return ParsedRequest(role="Engineer", location="Texas")
        if schema is ClarityResult:
            return next(it)
        if schema is AnswerMerge:
            return AnswerMerge(parsed=ParsedRequest(role="Software Engineer", location="Texas", country="us"))
        if schema is PlanDraft:
            return PlanDraft(title_variants=["Software Engineer"], where="Texas", country="us", rationale="r")
        raise AssertionError(schema)

    return fake


def _cfg():
    return {"configurable": {"thread_id": str(uuid.uuid4())}}


def test_clear_request_skips_pause(monkeypatch):
    monkeypatch.setattr(nodes, "structured_call", _fake([ClarityResult(is_clear=True, reasoning="ok")]))
    g, cfg = build_graph(), _cfg()
    g.invoke({"raw_request": "Data Analyst, Bangalore"}, cfg)
    snap = g.get_state(cfg)
    assert not snap.next and snap.values["search_plan"].country == "us"


def test_ambiguous_request_pauses_and_resumes(monkeypatch):
    script = [
        ClarityResult(is_clear=False, reasoning="r", questions=["Which engineering field?"]),
        ClarityResult(is_clear=True, reasoning="ok"),
    ]
    monkeypatch.setattr(nodes, "structured_call", _fake(script))
    g, cfg = build_graph(), _cfg()
    g.invoke({"raw_request": "Engineer, Texas"}, cfg)

    snap = g.get_state(cfg)
    assert snap.next == ("ask_user",)
    assert snap.tasks[0].interrupts[0].value["questions"] == ["Which engineering field?"]

    g.invoke(Command(resume=["Software"]), cfg)
    snap = g.get_state(cfg)
    assert not snap.next
    assert snap.values["user_answers"] == {"Which engineering field?": "Software"}
    assert snap.values["search_plan"] is not None


def test_clarification_loop_is_bounded(monkeypatch):
    script = [
        ClarityResult(is_clear=False, reasoning="r", questions=["q1?"]),
        ClarityResult(is_clear=False, reasoning="r", questions=["q2?"]),
    ]
    monkeypatch.setattr(nodes, "structured_call", _fake(script))
    g, cfg = build_graph(), _cfg()
    g.invoke({"raw_request": "x"}, cfg)
    g.invoke(Command(resume=["a"]), cfg)
    assert g.get_state(cfg).next == ("ask_user",)   # follow-up round
    g.invoke(Command(resume=["b"]), cfg)
    snap = g.get_state(cfg)
    assert not snap.next and snap.values["search_plan"] is not None  # 3rd pause nahi aaya