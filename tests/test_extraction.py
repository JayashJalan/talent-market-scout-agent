import re

from src.agent import analysis_nodes
from src.agent.models import BatchExtraction, Posting, PostingSkills


def _batch(n):
    return [Posting(id=str(i), title="Data Analyst", snippet=f"text {i}") for i in range(n)]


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