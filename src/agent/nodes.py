from __future__ import annotations

from langgraph.types import interrupt

from .config import get_settings
from .llm import structured_call
from .models import AnswerMerge, ClarityResult, ParsedRequest, PlanDraft, SearchPlan
from .prompts import APPLY_SYSTEM, CLARITY_SYSTEM, INTAKE_SYSTEM, PLAN_SYSTEM
from .state import AgentState


def _supported() -> str:
    return ", ".join(get_settings().adzuna.supported_countries)


def _qa_text(answers: dict[str, str]) -> str:
    return "\n".join(f"Q: {q}\nA: {a}" for q, a in answers.items()) or "none"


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


def plan_search(state: AgentState) -> dict:
    s = get_settings()
    draft = structured_call(
        PlanDraft,
        [
            (
                "system",
                PLAN_SYSTEM.format(supported=_supported(), max_variants=s.search.max_title_variants),
            ),
            ("human", state["parsed_request"].model_dump_json(exclude_none=True)),
        ],
    )
    country = draft.country.lower().strip()
    if country not in s.adzuna.supported_countries:
        return {
            "search_plan": None,
            "run_notes": [f"Country '{country}' is not a supported market ({_supported()}); cannot search."],
        }

    # dedupe (order preserve), blanks hatao, config ke cap tak trim; khali bache toh requested role pe fallback
    variants = list(dict.fromkeys(v.strip() for v in draft.title_variants if v.strip()))
    variants = variants[: s.search.max_title_variants] or [state["parsed_request"].role]

    plan = SearchPlan(
        title_variants=variants,
        where=draft.where,
        country=country,
        max_days_old=s.search.default_max_days_old,
        target_n=s.search.results_per_page * s.search.max_pages,
    )
    return {"search_plan": plan, "run_notes": [f"Search plan: {plan.model_dump_json()} ({draft.rationale})"]}