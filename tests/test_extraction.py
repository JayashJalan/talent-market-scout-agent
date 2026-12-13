import re

from src.agent import analysis_nodes
from src.agent.models import (
    BatchExtraction, ParsedRequest, Posting, PostingExtraction, PostingSkills, SkillDecision, SkillDecisions,
)


def _batch(n):
    return [Posting(id=str(i), title="Data Analyst", snippet=f"text {i}") for i in range(n)]


def _listed(messages):
    return [ln.split(" | ")[0] for ln in messages[-1].content.splitlines()[1:]]


def test_omitted_postings_are_re_extracted(monkeypatch):
    calls = []

    def fake(schema, messages, role="planner", **kw):
        nos = [int(x) for x in re.findall(r"^\[(\d+)\]", messages[-1].content, re.M)]
        calls.append(len(nos))
        if len(calls) == 1:
            nos = nos[:-2]                      # model 2 postings chhod deta hai
        return BatchExtraction(items=[PostingSkills(no=n, skills=["sql"]) for n in nos])

    monkeypatch.setattr(analysis_nodes, "structured_call", fake)
    out = analysis_nodes.extract_batch({"batch": _batch(5), "role": "Data Analyst"})
    assert {e.posting_id for e in out["extractions"]} == {"0", "1", "2", "3", "4"}
    assert calls == [5, 2]                      # missing 2 postings ek chhote batch me dobara
    assert any("re-extracted" in n for n in out["run_notes"])


def test_extraction_failure_is_bounded_and_reported(monkeypatch):
    def boom(schema, messages, role="planner", **kw):
        raise RuntimeError("LLM call failed: m#1:RateLimitError")

    monkeypatch.setattr(analysis_nodes, "structured_call", boom)
    out = analysis_nodes.extract_batch({"batch": _batch(5), "role": "x"})
    assert out["extractions"] == []
    assert any("could not process 5" in n and "RateLimitError" in n for n in out["run_notes"])


def test_normalize_lists_what_it_dropped(monkeypatch):
    plan = {"sql": ("SQL", False), "data analytics": ("data analytics", True)}

    def fake(schema, messages, role="planner", **kw):
        return SkillDecisions(items=[
            SkillDecision(raw=r, name=plan[r][0], drop=plan[r][1]) for r in _listed(messages)
        ])

    monkeypatch.setattr(analysis_nodes, "structured_call", fake)
    state = {
        "parsed_request": ParsedRequest(role="Data Analyst"),
        "extractions": [
            PostingExtraction(posting_id="1", skills=["sql", "data analytics"]),
            PostingExtraction(posting_id="2", skills=["data analytics"]),
            PostingExtraction(posting_id="3", skills=[]),
        ],
    }
    out = analysis_nodes.normalize_skills(state)
    assert out["skill_map"]["data analytics"] == "" and out["skill_map"]["sql"] == "SQL"
    notes = " ".join(out["run_notes"])
    assert "data analytics (2)" in notes          # kya drop hua, kitni postings me
    assert "2 of 3 postings" in notes             # cleanup se pehle coverage


def test_skills_the_model_skipped_are_asked_again(monkeypatch):
    calls = []

    def fake(schema, messages, role="planner", **kw):
        raws = _listed(messages)
        calls.append(raws)
        if len(calls) == 1:
            raws = raws[:2]                       # model aadhi skills skip kar deta hai
        return SkillDecisions(items=[SkillDecision(raw=r, name=r.upper()) for r in raws])

    monkeypatch.setattr(analysis_nodes, "structured_call", fake)
    state = {
        "parsed_request": ParsedRequest(role="Data Analyst"),
        "extractions": [
            PostingExtraction(posting_id="1", skills=["a", "b", "c", "d"]),
        ],
    }
    out = analysis_nodes.normalize_skills(state)
    assert calls == [["a", "b", "c", "d"], ["c", "d"]]        # sirf skipped wali dobara poochi
    assert out["skill_map"] == {"a": "A", "b": "B", "c": "C", "d": "D"}
    assert not any("left unchanged" in n for n in out["run_notes"])