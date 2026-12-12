from datetime import datetime, timezone

from src.agent import analysis_nodes
from src.agent.aggregate import build_aggregates
from src.agent.config import get_settings
from src.agent.models import BriefDraft, InsightText, ParsedRequest, Posting

CFG = get_settings()
NOW = datetime(2026, 12, 12, tzinfo=timezone.utc)


def _state(n):
    rel = [Posting(id=str(i), title="Data Analyst", company=f"C{i % 2}") for i in range(n)]
    return {
        "parsed_request": ParsedRequest(role="Data Analyst", location="Bangalore"),
        "aggregates": build_aggregates(rel, [], {}, "INR", 30, CFG, NOW),
        "postings": rel, "relevance": {p.id: True for p in rel}, "user_answers": {}, "run_notes": [],
    }


def test_zero_relevant_skips_llm_and_still_returns_a_brief(monkeypatch):
    def nope(*a, **k):
        raise AssertionError("LLM must not be called without postings")

    monkeypatch.setattr(analysis_nodes, "structured_call", nope)
    b = analysis_nodes.write_brief(_state(0))["brief"]
    assert b["run_notes"]["postings_relevant"] == 0
    assert "No relevant postings" in b["summary"]
    assert b["hiring_outlook"]["label"] in {"Favourable", "Competitive", "Hard to fill"}


def test_number_guard_replaces_invented_figures(monkeypatch):
    def liar(schema, messages, role="planner", **kw):
        return BriefDraft(
            summary="Fine.",
            insights=[InsightText(fact_key="demand_volume", finding="There are 999 postings")],
            job_title="Data Analyst", outlook="Competitive", outlook_reason="ok",
        )

    monkeypatch.setattr(analysis_nodes, "structured_call", liar)
    b = analysis_nodes.write_brief(_state(5))["brief"]
    demand = next(i for i in b["insights"] if i["topic"] == "demand_volume")
    assert "999" not in demand["finding"] and "5 relevant postings" in demand["finding"]
    assert any("Number check" in n for n in b["run_notes"]["notes"])
    assert any("demand-side proxy" in n for n in b["run_notes"]["notes"])


def test_writer_failure_falls_back_to_computed_statements(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("LLM call failed: m#1:RateLimitError")

    monkeypatch.setattr(analysis_nodes, "structured_call", boom)
    b = analysis_nodes.write_brief(_state(5))["brief"]
    assert b["insights"] and b["recommendations"]["job_title"] == "Data Analyst"
    assert any("unavailable" in n for n in b["run_notes"]["notes"])