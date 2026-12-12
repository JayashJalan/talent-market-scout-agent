from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from .analysis_nodes import aggregate, extract_batch, normalize_skills, render, write_brief
from .config import get_settings
from .models import ParsedRequest, Posting, PostingExtraction, SearchPlan
from .nodes import (
    apply_answers, ask_user, broaden_search, clarity_check, fetch_postings, intake,
    plan_search, relevance_filter, relevant_postings, search_summary, unjudged_postings,
)
from .state import AgentState

# State me jo Pydantic models jaate hain, checkpoint unhe safely deserialize kare
_STATE_MODELS = (ParsedRequest, SearchPlan, Posting, PostingExtraction)


def make_checkpointer() -> MemorySaver:
    allowed = [(m.__module__, m.__name__) for m in _STATE_MODELS]
    try:
        return MemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=allowed))
    except TypeError:
        return MemorySaver()


def route_after_clarity(state: AgentState) -> str:
    return "ask_user" if state.get("clarifying_questions") else "plan_search"


def route_after_plan(state: AgentState) -> str:
    return "fetch_postings" if state.get("search_plan") else END


def route_after_relevance(state: AgentState) -> str:
    """Decision #2: enough postings? Count sirf verified-relevant postings ka hai."""
    s = get_settings()
    if len(relevant_postings(state)) >= s.search.min_postings:
        return "search_summary"
    pool = state.get("postings", [])
    if pool and len(unjudged_postings(state)) / len(pool) > s.relevance.max_unjudged_ratio:
        return "search_summary"  # bottleneck verification hai; aur fetch karne se nahi sudhrega
    if state.get("retry_count", 0) < s.search.max_broaden_retries:
        return "broaden_search"
    return "search_summary"


def route_after_summary(state: AgentState):
    """Relevant postings ko batches me todke parallel extraction (Send). Kuch nahi mila toh seedha aggregate."""
    rel = relevant_postings(state)
    if not rel:
        return "aggregate"
    size = max(1, get_settings().analysis.batch_size)
    role = state["parsed_request"].role
    return [Send("extract_batch", {"batch": rel[i : i + size], "role": role}) for i in range(0, len(rel), size)]


def build_graph(checkpointer=None):
    g = StateGraph(AgentState)
    g.add_node("intake", intake)
    g.add_node("clarity_check", clarity_check)
    g.add_node("ask_user", ask_user)
    g.add_node("apply_answers", apply_answers)
    g.add_node("plan_search", plan_search)
    g.add_node("fetch_postings", fetch_postings)
    g.add_node("relevance_filter", relevance_filter)
    g.add_node("broaden_search", broaden_search)
    g.add_node("search_summary", search_summary)
    g.add_node("extract_batch", extract_batch)
    g.add_node("normalize_skills", normalize_skills)
    g.add_node("aggregate", aggregate)
    g.add_node("write_brief", write_brief)
    g.add_node("render", render)

    g.add_edge(START, "intake")
    g.add_edge("intake", "clarity_check")
    g.add_conditional_edges(
        "clarity_check", route_after_clarity, {"ask_user": "ask_user", "plan_search": "plan_search"}
    )
    g.add_edge("ask_user", "apply_answers")
    g.add_edge("apply_answers", "clarity_check")
    g.add_conditional_edges("plan_search", route_after_plan, {"fetch_postings": "fetch_postings", END: END})
    g.add_edge("fetch_postings", "relevance_filter")
    g.add_conditional_edges(
        "relevance_filter",
        route_after_relevance,
        {"broaden_search": "broaden_search", "search_summary": "search_summary"},
    )
    g.add_edge("broaden_search", "fetch_postings")
    g.add_conditional_edges("search_summary", route_after_summary)
    g.add_edge("extract_batch", "normalize_skills")  # saare parallel batches khatam hone ke baad
    g.add_edge("normalize_skills", "aggregate")
    g.add_edge("aggregate", "write_brief")
    g.add_edge("write_brief", "render")
    g.add_edge("render", END)
    return g.compile(checkpointer=checkpointer or make_checkpointer())