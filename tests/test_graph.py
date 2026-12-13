import re
import uuid

from langchain_core.messages import AIMessage
from langgraph.types import Command

from src.agent import analysis_nodes, nodes
from src.agent.graph import build_graph, route_after_relevance
from src.agent.models import (
    AnswerMerge, BatchExtraction, BriefDraft, BroadenDecision, ClarityResult, InsightText,
    ParsedRequest, PlanDraft, Posting, PostingSkills, RelevanceVerdict, SearchPlan, SkillDecision, SkillDecisions,
)


def _no_sleep(monkeypatch):
    monkeypatch.setattr(nodes.time, "sleep", lambda s: None)


def _ids(messages):
    lines = messages[-1].content.splitlines()
    return [ln.split(" | ")[0] for ln in lines if " | " in ln and not ln.startswith("Postings")]


def _install(monkeypatch, clarity=None, broaden=None, per_title=35):
    _no_sleep(monkeypatch)
    clarity_it = iter(clarity or [ClarityResult(is_clear=True, reasoning="ok")])
    broaden_it = iter(broaden or [])

    def fake_llm(schema, messages, role="planner", **kw):
        if schema is ParsedRequest:
            return ParsedRequest(role="Engineer", location="Texas")
        if schema is ClarityResult:
            return next(clarity_it)
        if schema is AnswerMerge:
            return AnswerMerge(parsed=ParsedRequest(role="Software Engineer", location="Texas", country="us"))
        if schema is PlanDraft:
            # planner 3 titles deta hai; pehle pass me sirf pehla rakha jaana chahiye
            return PlanDraft(
                title_variants=["Software Engineer", "Software Developer", "Backend Engineer"],
                where="Texas", country="us", rationale="r",
            )
        if schema is RelevanceVerdict:
            return RelevanceVerdict(relevant=[int(i) for i in _ids(messages)])
        if schema is BroadenDecision:
            return next(broaden_it)
        if schema is BatchExtraction:
            nos = [int(n) for n in re.findall(r"^\[(\d+)\]", messages[-1].content, re.M)]
            return BatchExtraction(items=[PostingSkills(no=n, skills=["python", "SQL"], seniority="mid") for n in nos])
        if schema is SkillDecisions:
            raws = [ln.split(" | ")[0] for ln in messages[-1].content.splitlines()[1:]]
            return SkillDecisions(items=[
                SkillDecision(raw=r, name="SQL" if r == "sql" else r) for r in raws
            ])
        if schema is BriefDraft:
            facts = re.findall(r"^- (\w+) \[[^\]]*\]: (.*)$", messages[-1].content, re.M)
            return BriefDraft(
                summary="A short summary.",
                insights=[InsightText(fact_key=k, finding=d) for k, d in facts],
                job_title="Software Engineer", outlook_reason="Many employers compete for the same profile.",
            )
        raise AssertionError(schema)

    def fake_tools(messages, tools):
        # model hamesha ek hi title maangta hai, aur galat max_days_old ke saath
        return AIMessage(content="", tool_calls=[{
            "name": "search_jobs",
            "args": {"title": "Software Engineer", "country": "us", "max_days_old": 7},
            "id": "c1", "type": "tool_call",
        }])

    def fake_search(plan, title, call_id):
        posts = [
            Posting(id=f"{title}-{i}", title=title, company=f"{title}-{i}", location_area=["USA", "Texas"])
            for i in range(per_title)
        ]
        return f"Fetched {len(posts)} unique postings", posts

    monkeypatch.setattr(nodes, "structured_call", fake_llm)
    monkeypatch.setattr(analysis_nodes, "structured_call", fake_llm)
    monkeypatch.setattr(nodes, "tool_call_invoke", fake_tools)
    monkeypatch.setattr(nodes, "_run_search", fake_search)


def _cfg():
    return {"configurable": {"thread_id": str(uuid.uuid4())}}


def test_clear_request_runs_end_to_end_with_grounded_brief(monkeypatch):
    _install(monkeypatch)
    g, cfg = build_graph(), _cfg()
    g.invoke({"raw_request": "Data Analyst, Bangalore"}, cfg)
    snap = g.get_state(cfg)
    v = snap.values
    assert not snap.next
    assert v["search_plan"].title_variants == ["Software Engineer"]      # pehle pass me sirf requested title
    assert v["retry_count"] == 0 and len(v["postings"]) == 35
    assert any("Enforced" in n for n in v["run_notes"])  # model ke args plan se override hue

    b = v["brief"]
    assert b["hiring_outlook"]["label"] == "Competitive"                 # rule: 35 postings, 35 employers
    assert {"SQL", "python"} <= set(b["recommendations"]["top_skills"])   # display names + once-per-posting
    assert b["recommendations"]["skills_confidence"] == "Medium"          # skills cap
    assert b["run_notes"]["postings_relevant"] == 35 and b["run_notes"]["postings_analysed"] == 35
    # har insight ka n_postings uske evidence ids ke count se match kare
    assert all(i["n_postings"] == len(i["evidence_posting_ids"]) for i in b["insights"])
    notes = b["run_notes"]["notes"]
    assert not any("Number check" in n or "Coverage check" in n for n in notes)
    assert "## Insights" in v["brief_markdown"]


def test_ambiguous_request_pauses_and_resumes(monkeypatch):
    script = [
        ClarityResult(is_clear=False, reasoning="r", questions=["Which engineering field?"]),
        ClarityResult(is_clear=True, reasoning="ok"),
    ]
    _install(monkeypatch, clarity=script)
    g, cfg = build_graph(), _cfg()
    g.invoke({"raw_request": "Engineer, Texas"}, cfg)

    snap = g.get_state(cfg)
    assert snap.next == ("ask_user",)
    assert snap.tasks[0].interrupts[0].value["questions"] == ["Which engineering field?"]

    g.invoke(Command(resume=["Software"]), cfg)
    snap = g.get_state(cfg)
    assert not snap.next
    assert snap.values["user_answers"] == {"Which engineering field?": "Software"}
    assert snap.values["brief"]["run_notes"]["questions_answers"] == {"Which engineering field?": "Software"}


def test_clarification_loop_is_bounded(monkeypatch):
    script = [
        ClarityResult(is_clear=False, reasoning="r", questions=["q1?"]),
        ClarityResult(is_clear=False, reasoning="r", questions=["q2?"]),
    ]
    _install(monkeypatch, clarity=script)
    g, cfg = build_graph(), _cfg()
    g.invoke({"raw_request": "x"}, cfg)
    g.invoke(Command(resume=["a"]), cfg)
    assert g.get_state(cfg).next == ("ask_user",)   # follow-up round
    g.invoke(Command(resume=["b"]), cfg)
    snap = g.get_state(cfg)
    assert not snap.next and snap.values["search_plan"] is not None  # 3rd pause nahi aaya


def test_broaden_loop_is_bounded_and_fallback_covers_titles(monkeypatch):
    broaden = [
        BroadenDecision(add_title_variants=["Software Developer"], rationale="adjacent title"),
        BroadenDecision(max_days_old=60, rationale="wider window"),
    ]
    _install(monkeypatch, broaden=broaden, per_title=5)
    g, cfg = build_graph(), _cfg()
    g.invoke({"raw_request": "Software Engineer, Texas"}, cfg)
    v = g.get_state(cfg).values
    assert v["retry_count"] == 2                       # max_broaden_retries pe ruka
    assert v["search_plan"].max_days_old == 60
    assert v["search_plan"].title_variants == ["Software Engineer", "Software Developer"]   # broaden ne adjacent title joda
    assert len(v["postings"]) == 10                    # 2 titles x 5, dedupe ke baad
    assert any("fetched them directly" in n for n in v["run_notes"])   # model ne title skip kiya
    assert any("Below target" in n for n in v["run_notes"])
    assert v["brief"] is not None                      # thin data par bhi brief bana


def _relevance_state(n):
    return {
        "parsed_request": ParsedRequest(role="X"),
        "search_plan": SearchPlan(title_variants=["X"], country="us", max_days_old=30, target_n=10),
        "postings": [Posting(id=str(i), title="X") for i in range(n)],
        "relevance": {},
    }


def test_relevance_failure_excludes_unverified(monkeypatch):
    _no_sleep(monkeypatch)

    def boom(schema, messages, role="planner", **kw):
        raise RuntimeError("LLM call failed: m#1:RateLimitError")

    monkeypatch.setattr(nodes, "structured_call", boom)
    state = _relevance_state(2)
    out = nodes.relevance_filter(state)
    assert out["relevance"] == {}                                   # kuch judge nahi hua
    assert nodes.relevant_postings({**state, **out}) == []          # unverified relevant nahi gine jaate
    assert any("could not verify" in n and "RateLimitError" in n for n in out["run_notes"])


def test_relevance_failed_batch_recovers_via_split(monkeypatch):
    _no_sleep(monkeypatch)

    def flaky(schema, messages, role="planner", **kw):
        ids = _ids(messages)
        if len(ids) > 2:                                            # bada batch fail, chhota pass
            raise RuntimeError("LLM call failed: m#1:RateLimitError")
        return RelevanceVerdict(relevant=[int(i) for i in ids])

    monkeypatch.setattr(nodes, "structured_call", flaky)
    state = _relevance_state(4)
    out = nodes.relevance_filter(state)
    assert out["relevance"] == {"0": True, "1": True, "2": True, "3": True}
    assert any("recovered by retry" in n for n in out["run_notes"])


def test_router_skips_broaden_when_verification_is_the_bottleneck():
    state = {"postings": [Posting(id=str(i), title="X") for i in range(10)], "relevance": {}, "retry_count": 0}
    assert route_after_relevance(state) == "search_summary"