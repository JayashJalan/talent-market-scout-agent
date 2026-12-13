from datetime import datetime, timezone

from src.agent.aggregate import (
    build_aggregates, build_skill_map, confidence_for, ungrounded_numbers,
)
from src.agent.config import get_settings
from src.agent.models import Posting, PostingExtraction

CFG = get_settings()
NOW = datetime(2026, 12, 12, tzinfo=timezone.utc)


def _p(i, pay=None, predicted=False, company="A"):
    return Posting(
        id=str(i), title="Data Analyst", company=company,
        salary_min=pay, salary_max=pay, salary_predicted=predicted,
        salary_disclosed=bool(pay) and not predicted,
    )


def test_confidence_thresholds_and_cap():
    c = CFG.confidence
    assert confidence_for(c.high_min_n, CFG) == "High"
    assert confidence_for(c.high_min_n, CFG, cv=c.high_max_cv + 0.1) == "Medium"   # mixed evidence
    assert confidence_for(c.medium_min_n, CFG) == "Medium"
    assert confidence_for(c.medium_min_n - 1, CFG) == "Low"
    assert confidence_for(c.high_min_n, CFG, cap="Medium") == "Medium"


def test_predicted_salary_is_not_disclosed_pay():
    agg = build_aggregates([_p(1, pay=900000, predicted=True), _p(2)], [], {}, "INR", 30, CFG, NOW)
    assert agg["salary"]["n_disclosed"] == 0 and agg["salary"]["median"] is None
    assert not any(f["key"] == "salary_band" for f in agg["facts"])


def test_salary_outlier_flagged_and_band_computed():
    pays = [800000, 900000, 1000000, 850000, 950000, 900000, 880000, 920000, 50]   # 50 = garbage
    rel = [_p(i, pay=v) for i, v in enumerate(pays)]
    sal = build_aggregates(rel, [], {}, "INR", 30, CFG, NOW)["salary"]
    assert sal["outliers_flagged"] == 1 and sal["n_used"] == 8
    assert sal["median"] == 900000 and sal["currency"] == "INR"


def test_skills_counted_once_per_posting_with_aliases():
    rel = [_p(1), _p(2)]
    ex = [
        PostingExtraction(posting_id="1", skills=["postgres", "postgresql", "python"]),
        PostingExtraction(posting_id="2", skills=["postgresql", "python"]),
    ]
    m = {"postgres": "PostgreSQL", "postgresql": "PostgreSQL", "python": "Python"}
    sk = build_aggregates(rel, ex, m, "INR", 30, CFG, NOW)["skills"]
    # posting 1 me do aliases the, par PostgreSQL ek hi baar gina gaya
    assert {x["skill"]: x["count"] for x in sk["top"]} == {"PostgreSQL": 2, "Python": 2}
    assert sk["n_with_skills"] == 2


def test_fuzzy_merge_merges_spelling_not_distinct_skills():
    m = build_skill_map({"power bi": 5, "powerbi": 2, "java": 4, "javascript": 6}, [], 92)
    assert m["power bi"] == m["powerbi"]
    assert m["java"] != m["javascript"]


def test_ungrounded_numbers():
    assert ungrounded_numbers("12 of 37 postings (32.4%).", "12 of 37 postings 32.4%") == []
    assert ungrounded_numbers("about 40 postings", "37 postings") == ["40"]


def test_no_salary_means_no_salary_fact_and_clear_message():
    agg = build_aggregates([_p(1), _p(2)], [], {}, "INR", 30, CFG, NOW)
    keys = [f["key"] for f in agg["facts"]]
    assert "salary_band" not in keys
    pay = next(f for f in agg["facts"] if f["key"] == "pay_transparency")
    assert "no salary band" in pay["display"]


def test_every_fact_n_matches_its_evidence():
    rel = [_p(i, pay=900000 + i * 1000, company=f"C{i % 3}") for i in range(12)]
    ex = [PostingExtraction(posting_id=str(i), skills=["python"] if i % 2 else [], seniority="mid") for i in range(12)]
    agg = build_aggregates(rel, ex, {"python": "Python"}, "INR", 30, CFG, NOW)
    for f in agg["facts"]:
        assert f["n"] == len(f["evidence_ids"]), f["key"]


def test_thin_skills_below_min_support_are_excluded():
    rel = [_p(1), _p(2), _p(3)]
    ex = [
        PostingExtraction(posting_id="1", skills=["python", "rare"]),
        PostingExtraction(posting_id="2", skills=["python"]),
        PostingExtraction(posting_id="3", skills=["python"]),
    ]
    sk = build_aggregates(rel, ex, {}, "INR", 30, CFG, NOW)["skills"]
    assert [x["skill"] for x in sk["top"]] == ["python"]      # "rare" sirf 1 posting me


def test_generic_terms_are_dropped_and_groups_win_over_drops():
    counts = {"data analytics": 5, "sql": 4, "postgres": 2}
    m = build_skill_map(
        counts, [("SQL", ["sql"]), ("PostgreSQL", ["postgres"])], 92, drops=["data analytics", "sql"]
    )
    assert m["data analytics"] == ""            # drop hui
    assert m["sql"] == "SQL"                    # group me hai, isliye drop nahi hoti
    assert m["postgres"] == "PostgreSQL"


def test_facts_list_names_the_writer_must_keep():
    rel = [_p(i, company=f"C{i % 3}") for i in range(9)]
    ex = [PostingExtraction(posting_id=str(i), skills=["python", "sql"]) for i in range(9)]
    agg = build_aggregates(rel, ex, {}, "INR", 30, CFG, NOW)
    must = {f["key"]: f["must_include"] for f in agg["facts"]}
    assert len(must["top_employers"]) == 3 and set(must["top_employers"]) <= {"C0", "C1", "C2"}
    assert set(must["top_skills"]) == {"python", "sql"}


def test_outlook_label_follows_the_configured_rule():
    o = CFG.outlook

    def label(n, distinct_employers):
        rel = [_p(i, company=f"C{i % distinct_employers}") for i in range(n)]
        return build_aggregates(rel, [], {}, "INR", 30, CFG, NOW)["outlook"]["label"]

    assert label(o.favourable_max_postings, 1) == "Favourable"                           # kam postings, ek hi employer
    assert label(o.favourable_max_postings, o.competitive_min_employers) == "Competitive"  # kam postings par bahut employers
    assert label(o.favourable_max_postings + 1, 1) == "Competitive"
    assert label(o.hard_min_postings, 5) == "Hard to fill"


def test_outlook_with_no_postings_is_a_neutral_default():
    out = build_aggregates([], [], {}, "INR", 30, CFG, NOW)["outlook"]
    assert out["label"] == "Competitive" and "neutral default" in out["rule"]

def test_number_guard_treats_25_and_25_point_0_as_equal():
    assert ungrounded_numbers("25% of postings", "25.0% of postings") == []
    assert ungrounded_numbers("9 days", "9.0 days") == []