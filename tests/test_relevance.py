from src.agent import nodes
from src.agent.config import get_settings
from src.agent.models import ParsedRequest, Posting, RelevanceVerdict, SearchPlan
from src.agent.nodes import title_matches


def _ids(messages):
    lines = messages[-1].content.splitlines()
    return [ln.split(" | ")[0] for ln in lines if " | " in ln and not ln.startswith("Postings")]


def test_title_matches_whole_words_only():
    v = ["Data Analyst"]
    assert title_matches("Senior Data Analyst", v)
    assert title_matches("Data Analyst- Finance", v)
    assert title_matches("Sr. Data Analyst (6 months)", v)
    assert not title_matches("Analyst, Data Management", v)       # words ek ke baad ek nahi
    assert not title_matches("Data Analytics Lead", v)
    assert not title_matches("Metadata Analyst Pro", v)           # substring nahi, poore words
    assert not title_matches("Financial Analyst", ["Analyst"])    # generic 1-word variant model ko jaata hai
    assert title_matches("Financial Analyst", ["Analyst"], min_words=1)


def test_exact_title_match_skips_the_llm_and_overrides_an_old_drop(monkeypatch):
    seen, roles = [], []

    def fake(schema, messages, role="planner", **kw):
        seen.append(_ids(messages))
        roles.append(role)
        return RelevanceVerdict(relevant=[])

    monkeypatch.setattr(nodes, "structured_call", fake)
    state = {
        "parsed_request": ParsedRequest(role="Data Analyst"),
        "search_plan": SearchPlan(title_variants=["Data Analyst"], country="in", max_days_old=30, target_n=10),
        "postings": [Posting(id="a", title="Senior Data Analyst"), Posting(id="b", title="Data Engineer")],
        "relevance": {"a": False},                                # pehle galat drop hua tha
    }
    out = nodes.relevance_filter(state)
    assert out["relevance"] == {"a": True, "b": False}
    assert seen == [["1"]]                                        # sirf "Data Engineer" model ko gaya
    assert roles == [get_settings().relevance.model_role]         # relevance judge config wale model par
    assert any("accepted directly" in n for n in out["run_notes"])