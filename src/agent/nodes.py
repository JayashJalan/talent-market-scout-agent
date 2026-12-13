from __future__ import annotations

import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.types import interrupt

from .config import get_settings
from .llm import structured_call, tool_call_invoke
from .models import (
    AnswerMerge, BroadenDecision, ClarityResult, ParsedRequest, PlanDraft,
    Posting, RelevanceVerdict, SearchPlan,
)
from .prompts import (
    APPLY_SYSTEM, BROADEN_SYSTEM, CLARITY_SYSTEM, FETCH_SYSTEM, INTAKE_SYSTEM,
    PLAN_SYSTEM, RELEVANCE_SYSTEM,
)
from .state import AgentState
from .tools import dedupe_postings, search_jobs


# ---------- helpers ----------
def _supported() -> str:
    return ", ".join(get_settings().adzuna.supported_countries)


def _qa_text(answers: dict[str, str]) -> str:
    return "\n".join(f"Q: {q}\nA: {a}" for q, a in answers.items()) or "none"


def _norm(text: str | None) -> str:
    return re.sub(r"\W+", " ", (text or "").lower()).strip()


def title_matches(title: str, variants: list[str], min_words: int = 2) -> bool:
    """Title me planned variant poore words me, ek ke baad ek aaye toh match (substring nahi).
    Chhote (generic) variants isme nahi aate; unka faisla model karta hai."""
    words = f" {_norm(title)} "
    for v in variants:
        nv = _norm(v)
        if len(nv.split()) >= min_words and f" {nv} " in words:
            return True
    return False


def relevant_postings(state: AgentState) -> list[Posting]:
    """Sirf wo postings jinhe explicitly relevant maana gaya."""
    verdicts = state.get("relevance", {})
    return [p for p in state.get("postings", []) if verdicts.get(p.id) is True]


def unjudged_postings(state: AgentState) -> list[Posting]:
    """Jinka verdict hai hi nahi (LLM fail hua); ye count ya analysis me nahi jaati."""
    verdicts = state.get("relevance", {})
    return [p for p in state.get("postings", []) if p.id not in verdicts]


# ---------- intake + clarification ----------
def intake(state: AgentState) -> dict:
    parsed = structured_call(
        ParsedRequest,
        [("system", INTAKE_SYSTEM.format(supported=_supported())), ("human", state["raw_request"])],
    )
    return {
        "parsed_request": parsed,
        "user_answers": {},
        "clarify_rounds": 0,
        "retry_count": 0,
        "postings": [],
        "relevance": {},
        "run_notes": [f"Parsed request: {parsed.model_dump_json(exclude_none=True)}"],
    }


def clarity_check(state: AgentState) -> dict:
    s = get_settings()
    if state.get("clarify_rounds", 0) >= s.clarify.max_rounds:
        return {
            "clarifying_questions": [],
            "run_notes": ["Clarification limit reached; proceeding with best-effort assumptions."],
        }
    human = (
        f"Original request: {state['raw_request']}\n"
        f"Parsed so far: {state['parsed_request'].model_dump_json(exclude_none=True)}\n"
        f"Previous Q&A:\n{_qa_text(state.get('user_answers', {}))}"
    )
    result = structured_call(
        ClarityResult,
        [("system", CLARITY_SYSTEM.format(supported=_supported())), ("human", human)],
    )
    return {"clarifying_questions": [] if result.is_clear else result.questions}


def ask_user(state: AgentState) -> dict:
    questions = state["clarifying_questions"]
    # Graph yahin pause hota hai. Resume par Command(resume=...) ki value yahan return hoti hai.
    # interrupt() se pehle koi side effect nahi, aur ispe try/except nahi (resume par node shuru se chalta hai).
    reply = interrupt({"questions": questions})

    if isinstance(reply, dict):
        qa = {q: str(reply.get(q, "")) for q in questions}
    elif isinstance(reply, str):
        qa = {questions[0]: reply}
    else:
        qa = {q: str(a) for q, a in zip(questions, reply)}

    return {
        "user_answers": {**state.get("user_answers", {}), **qa},
        "clarify_rounds": state.get("clarify_rounds", 0) + 1,
        "run_notes": [f"Asked: {q} -> Answered: {a or '(blank)'}" for q, a in qa.items()],
    }


def apply_answers(state: AgentState) -> dict:
    human = (
        f"Original request: {state['raw_request']}\n"
        f"Current parsed: {state['parsed_request'].model_dump_json(exclude_none=True)}\n"
        f"Q&A:\n{_qa_text(state['user_answers'])}"
    )
    merged = structured_call(AnswerMerge, [("system", APPLY_SYSTEM), ("human", human)])
    notes = [f"Assumption: {a}" for a in merged.assumptions]
    notes.append(f"Resolved request: {merged.parsed.model_dump_json(exclude_none=True)}")
    return {"parsed_request": merged.parsed, "run_notes": notes}


# ---------- planning ----------
def plan_search(state: AgentState) -> dict:
    s = get_settings()
    draft = structured_call(
        PlanDraft,
        [
            ("system", PLAN_SYSTEM.format(supported=_supported(), max_variants=s.search.initial_title_variants)),
            ("human", state["parsed_request"].model_dump_json(exclude_none=True)),
        ],
    )
    country = draft.country.lower().strip()
    if country not in s.adzuna.supported_countries:
        return {
            "search_plan": None,
            "run_notes": [f"Country '{country}' is not a supported market ({_supported()}); cannot search."],
        }

    # dedupe (order preserve), blanks hatao; pehle pass me sirf initial_title_variants (adjacent titles broaden jodta hai)
    variants = list(dict.fromkeys(v.strip() for v in draft.title_variants if v.strip()))
    variants = variants[: s.search.initial_title_variants] or [state["parsed_request"].role]

    plan = SearchPlan(
        title_variants=variants,
        where=draft.where,
        country=country,
        max_days_old=s.search.default_max_days_old,
        target_n=s.search.results_per_page * s.search.max_pages,
    )
    return {"search_plan": plan, "run_notes": [f"Search plan: {plan.model_dump_json()} ({draft.rationale})"]}


# ---------- fetch (model-driven tool calling + graph guardrails) ----------
def _fetch_request(plan: SearchPlan) -> str:
    return (
        f"Search these job titles: {plan.title_variants}. Country: {plan.country}. "
        f"Location: {plan.where or 'whole country'}. Posted within the last {plan.max_days_old} days."
    )


def _run_search(plan: SearchPlan, title: str, call_id: str) -> tuple[str, list[Posting]]:
    """Tool ko plan ke fixed args ke saath chalata hai. Returns (summary_text, postings)."""
    msg = search_jobs.invoke({
        "name": "search_jobs",
        "args": {
            "title": title,
            "country": plan.country,
            "where": plan.where,
            "max_days_old": plan.max_days_old,
        },
        "id": call_id,
        "type": "tool_call",
    })
    return str(msg.content), [Posting.model_validate(d) for d in (msg.artifact or [])]


def fetch_postings(state: AgentState) -> dict:
    s = get_settings()
    plan: SearchPlan = state["search_plan"]
    fixed = {"country": plan.country, "where": plan.where, "max_days_old": plan.max_days_old}
    plan_titles = {_norm(v) for v in plan.title_variants}

    messages: list = [SystemMessage(FETCH_SYSTEM), HumanMessage(_fetch_request(plan))]
    covered: set[str] = set()
    fetched: list[Posting] = []
    errors: list[str] = []
    overrides = 0

    def collect(content: str, posts: list[Posting]) -> None:
        fetched.extend(posts)
        if content.startswith("ERROR") or "Issues:" in content:
            errors.append(content)

    def missing() -> list[str]:
        return [v for v in plan.title_variants if _norm(v) not in covered]

    for _ in range(s.search.max_fetch_rounds):
        if not missing():
            break
        try:
            ai = tool_call_invoke(messages, [search_jobs])
        except RuntimeError as e:
            errors.append(f"Tool-calling model unavailable: {e}")
            break
        messages.append(ai)
        for tc in ai.tool_calls:
            title = str(tc["args"].get("title") or "").strip()
            if tc["name"] != "search_jobs" or not title or _norm(title) not in plan_titles:
                messages.append(ToolMessage(
                    content="ERROR: call search_jobs only with one of the planned titles",
                    tool_call_id=tc["id"],
                ))
                continue
            # model ke diye country/where/days ko plan se override karte hain
            overrides += sum(tc["args"].get(k) != v for k, v in fixed.items())
            content, posts = _run_search(plan, title, tc["id"])
            covered.add(_norm(title))
            collect(content, posts)
            messages.append(ToolMessage(content=content, tool_call_id=tc["id"]))
        if missing():
            messages.append(HumanMessage(f"Not yet searched: {missing()}. Call search_jobs for each of them."))

    # guardrail: model ne jo titles skip kiye, wo seedha fetch karo
    leftover = missing()
    for i, title in enumerate(leftover):
        content, posts = _run_search(plan, title, f"direct-{i}")
        covered.add(_norm(title))
        collect(content, posts)

    notes: list[str] = []
    if leftover:
        notes.append(f"Model skipped {len(leftover)} planned title(s); fetched them directly: {leftover}")
    if overrides:
        notes.append(f"Enforced search-plan country/location/date window over {overrides} model-chosen argument(s)")
    pool = dedupe_postings(list(state.get("postings", [])) + fetched)
    notes.append(f"Fetched {len(fetched)} postings across {len(covered)} title queries; unique pool: {len(pool)}")
    return {"postings": pool, "fetch_errors": errors, "run_notes": notes}


# ---------- relevance ----------
def _chunks(items: list[Posting], size: int) -> list[list[Posting]]:
    return [items[i : i + size] for i in range(0, len(items), max(1, size))]


def _split(batch: list[Posting]) -> list[list[Posting]]:
    if len(batch) <= 1:
        return [batch]
    mid = (len(batch) + 1) // 2
    return [batch[:mid], batch[mid:]]


def _judge_batch(batch: list[Posting], ctx: str) -> tuple[dict[str, bool], list[str]]:
    """Returns (verdicts, error_types). error_types khali matlab batch successfully judge hua."""
    s = get_settings()
    listing = "\n".join(
        f"{i} | {p.title} | {p.company or '-'} | {p.category or '-'} | {p.snippet[: s.relevance.snippet_chars]}"
        for i, p in enumerate(batch, 1)
    )
    try:
        res = structured_call(
            RelevanceVerdict,
            [
                SystemMessage(RELEVANCE_SYSTEM),
                HumanMessage(f"{ctx}\n\nPostings (no | title | company | category | snippet):\n{listing}"),
            ],
            role=s.relevance.model_role,
            retries=s.relevance.llm_retries,
        )
    except RuntimeError as e:
        return {}, re.findall(r"#\d+:(\w+)", str(e)) or ["UnknownError"]

    keep = {i for i in res.relevant if 1 <= i <= len(batch)}
    if res.relevant and not keep:
        return {}, ["BadIds"]  # model ne out-of-range numbers diye; verdict par bharosa nahi
    return {p.id: (i in keep) for i, p in enumerate(batch, 1)}, []


def relevance_filter(state: AgentState) -> dict:
    s = get_settings()
    rc = s.relevance
    plan: SearchPlan = state["search_plan"]
    req: ParsedRequest = state["parsed_request"]
    postings = state.get("postings", [])
    verdicts = dict(state.get("relevance", {}))
    notes: list[str] = []

    # exact title match: model ki zaroorat nahi. Pehle ke "irrelevant" verdict bhi (naye variants ke saath) badal jaate hain
    direct = [
        p for p in postings
        if verdicts.get(p.id) is not True and title_matches(p.title, plan.title_variants, rc.title_match_min_words)
    ]
    for p in direct:
        verdicts[p.id] = True
    if direct:
        notes.append(f"Relevance: {len(direct)} postings accepted directly by exact title match with the search plan")

    todo = [p for p in postings if p.id not in verdicts]  # har posting ek hi baar judge
    if not todo:
        return {"relevance": verdicts, "run_notes": notes} if direct else {}

    ctx = (
        f"Requested role: {req.role}\n"
        f"Seniority: {req.seniority or 'any'}\n"
        f"Accepted title variants: {', '.join(plan.title_variants)}"
    )

    pending = _chunks(todo, rc.batch_size)
    reasons: Counter = Counter()
    rounds_used = 0
    for round_no in range(1, rc.max_rounds + 1):
        rounds_used = round_no
        if round_no > 1:
            time.sleep(rc.cooldown_s)  # rate-limit window ko saans lene do
        with ThreadPoolExecutor(max_workers=max(1, rc.max_concurrency)) as ex:
            results = list(ex.map(lambda b: _judge_batch(b, ctx), pending))
        failed: list[list[Posting]] = []
        for batch, (verdict, errs) in zip(pending, results):
            if errs:
                reasons.update(errs)
                failed.append(batch)
            else:
                verdicts.update(verdict)
        pending = [part for b in failed for part in _split(b)]  # fail hue batch aadha karke retry
        if not pending:
            break

    unjudged = [p for b in pending for p in b]
    judged = [p for p in todo if p.id in verdicts]
    kept = sum(verdicts[p.id] for p in judged)
    notes.append(f"Relevance: {kept}/{len(judged)} postings judged by the model are relevant")
    if reasons and not unjudged:
        notes.append(f"Relevance: transient LLM errors recovered by retry ({dict(reasons)})")
    if unjudged:
        notes.append(
            f"Relevance: could not verify {len(unjudged)} postings after {rounds_used} round(s) "
            f"({dict(reasons)}); excluded from analysis"
        )
    return {"relevance": verdicts, "run_notes": notes}


# ---------- broaden ----------
def broaden_search(state: AgentState) -> dict:
    s = get_settings()
    plan: SearchPlan = state["search_plan"]
    attempt = state.get("retry_count", 0) + 1
    cap = s.search.max_days_old_cap

    human = (
        f"Request: {state['parsed_request'].model_dump_json(exclude_none=True)}\n"
        f"Current plan: {plan.model_dump_json()}\n"
        f"Fetched pool: {len(state.get('postings', []))}, relevant: {len(relevant_postings(state))}, "
        f"needed: {s.search.min_postings}\n"
        f"Broaden attempt {attempt} of {s.search.max_broaden_retries}. Max days_old allowed: {cap}."
    )
    d = structured_call(BroadenDecision, [SystemMessage(BROADEN_SYSTEM), HumanMessage(human)])

    have = {_norm(v) for v in plan.title_variants}
    new_variants = list(dict.fromkeys(
        v.strip() for v in d.add_title_variants if v.strip() and _norm(v) not in have
    ))[: s.search.max_title_variants]

    days = plan.max_days_old
    if d.max_days_old and d.max_days_old > plan.max_days_old:
        days = min(d.max_days_old, cap)

    where = plan.where
    # sirf existing location ko bada kar sakte hain; country-wide search ko narrow nahi karenge
    if plan.where and d.where and d.where.strip() and _norm(d.where) != _norm(plan.where):
        where = d.where.strip()

    if not new_variants and days == plan.max_days_old and where == plan.where:
        return {
            "retry_count": s.search.max_broaden_retries,
            "run_notes": [f"Broaden attempt {attempt}: no further broadening possible; continuing with current postings"],
        }

    new_plan = plan.model_copy(update={
        "title_variants": plan.title_variants + new_variants,
        "max_days_old": days,
        "where": where,
    })
    note = (
        f"Broadened search (attempt {attempt}/{s.search.max_broaden_retries}): {d.rationale} | "
        f"added titles={new_variants}, days {plan.max_days_old}->{days}, location {plan.where}->{where}"
    )
    return {"search_plan": new_plan, "retry_count": attempt, "run_notes": [note]}


# ---------- summary (analysis yahin se shuru hoti hai) ----------
def search_summary(state: AgentState) -> dict:
    s = get_settings()
    n = len(relevant_postings(state))
    unverified = len(unjudged_postings(state))
    msg = (
        f"Proceeding with {n} verified-relevant postings (target >= {s.search.min_postings}); "
        f"{state.get('retry_count', 0)} broaden attempt(s) used."
    )
    if unverified:
        msg += f" {unverified} postings stayed unverified and were excluded."
    if n == 0:
        msg += " No relevant postings found; the brief will be very limited."
    elif n < s.search.min_postings:
        msg += " Below target: findings will be marked lower confidence."
    return {"run_notes": [msg]}