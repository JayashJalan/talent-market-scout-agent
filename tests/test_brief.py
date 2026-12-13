from datetime import datetime, timezone

from src.agent import analysis_nodes
from src.agent.aggregate import build_aggregates
from src.agent.config import get_settings
from src.agent.models import BriefDraft, InsightText, ParsedRequest, Posting

CFG = get_settings()
NOW = datetime(2026, 12, 12, tzinfo=timezone.utc)


def _state(n, paid=0):
    rel = [
        Posting(
            id=str(i), title="Data Analyst", company=f"C{i % 2}",
            salary_min=900000 if i < paid else None, salary_max=900000 if i < paid else None,
            salary_disclosed=i < paid,
        )
        for i in range(n)
    ]
    return {
        "parsed_request": ParsedRequest(role="Data Analyst", location="Bangalore"),
        "aggregates": build_aggregates(rel, [], {}, "INR", 30, CFG, NOW),
        "postings": rel, "relevance": {p.id: True for p in rel}, "user_answers": {}, "run_notes": [],
    }


def _writer(summary="ok.", insights=None, reason="ok"):
    def fake(schema, messages, role="planner", **kw):
        return BriefDraft(
            summary=summary, insights=insights or [], job_title="Data Analyst", outlook_reason=reason,
        )
    return fake


def test_zero_relevant_skips_llm_and_still_returns_a_brief(monkeypatch):
    def nope(*a, **k):
        raise AssertionError("LLM must not be called without postings")

    monkeypatch.setattr(analysis_nodes, "structured_call", nope)
    b = analysis_nodes.write_brief(_state(0))["brief"]
    assert b["run_notes"]["postings_relevant"] == 0
    assert "No relevant postings" in b["summary"]
    assert b["hiring_outlook"]["label"] == "Competitive"
    assert b["hiring_outlook"]["confidence"] == "Low"


def test_number_guard_replaces_invented_figures(monkeypatch):
    fake = _writer(insights=[InsightText(fact_key="demand_volume", finding="There are 999 postings")])
    monkeypatch.setattr(analysis_nodes, "structured_call", fake)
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
    assert b["hiring_outlook"]["reason"] == b["stats"]["outlook"]["rule"]      # grounded reason
    assert any("unavailable" in n for n in b["run_notes"]["notes"])


def test_coverage_guard_restores_omitted_employer_names(monkeypatch):
    fake = _writer(insights=[InsightText(fact_key="top_employers", finding="Hiring is spread across many employers.")])
    monkeypatch.setattr(analysis_nodes, "structured_call", fake)
    b = analysis_nodes.write_brief(_state(5))["brief"]
    emp = next(i for i in b["insights"] if i["topic"] == "top_employers")
    assert "C0" in emp["finding"] and "C1" in emp["finding"]
    assert any("Coverage check" in n for n in b["run_notes"]["notes"])


def test_low_confidence_figures_stay_out_of_the_summary(monkeypatch):
    fake = _writer(summary="The median salary is INR 900000 for this role.")
    monkeypatch.setattr(analysis_nodes, "structured_call", fake)
    b = analysis_nodes.write_brief(_state(12, paid=4))["brief"]
    band = next(i for i in b["insights"] if i["topic"] == "salary_band")
    assert band["confidence"] == "Low"
    assert "900000" not in b["summary"].replace(",", "")
    assert b["recommendations"]["salary_band"]["confidence"] == "Low"
    assert any("Number check" in n and "summary" in n for n in b["run_notes"]["notes"])


def test_outlook_label_comes_from_the_rule_and_confidence_is_capped(monkeypatch):
    monkeypatch.setattr(analysis_nodes, "structured_call", _writer(reason="Many employers compete."))
    b = analysis_nodes.write_brief(_state(45))["brief"]
    assert b["hiring_outlook"]["label"] == b["stats"]["outlook"]["label"] == "Competitive"
    assert b["hiring_outlook"]["confidence"] == "Medium"      # 45 postings High hota, par cap Medium


def test_outlook_reason_with_invented_figures_is_replaced_by_the_rule(monkeypatch):
    monkeypatch.setattr(analysis_nodes, "structured_call", _writer(reason="There are 999 openings."))
    b = analysis_nodes.write_brief(_state(5))["brief"]
    assert b["hiring_outlook"]["reason"] == b["stats"]["outlook"]["rule"]
    assert any("Number check" in n and "outlook" in n for n in b["run_notes"]["notes"])