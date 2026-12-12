from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from .models import ParsedRequest, Posting, PostingExtraction, SearchPlan
from .nodes import apply_answers, ask_user, clarity_check, intake, plan_search
from .state import AgentState

# State me jo Pydantic models jaate hain, checkpoint unhe safely deserialize kare
_STATE_MODELS = (ParsedRequest, SearchPlan, Posting, PostingExtraction)


def make_checkpointer() -> MemorySaver:
    allowed = [(m.__module__, m.__name__) for m in _STATE_MODELS]
    try:
        return MemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=allowed))
    except TypeError:
        # purane langgraph version me ye argument nahi hota; tab sirf warning aayegi
        return MemorySaver()


def route_after_clarity(state: AgentState) -> str:
    return "ask_user" if state.get("clarifying_questions") else "plan_search"


def build_graph(checkpointer=None):
    g = StateGraph(AgentState)
    g.add_node("intake", intake)
    g.add_node("clarity_check", clarity_check)
    g.add_node("ask_user", ask_user)
    g.add_node("apply_answers", apply_answers)
    g.add_node("plan_search", plan_search)

    g.add_edge(START, "intake")
    g.add_edge("intake", "clarity_check")
    g.add_conditional_edges(
        "clarity_check", route_after_clarity, {"ask_user": "ask_user", "plan_search": "plan_search"}
    )
    g.add_edge("ask_user", "apply_answers")
    g.add_edge("apply_answers", "clarity_check")
    g.add_edge("plan_search", END)  # agle step me fetch_postings aayega
    return g.compile(checkpointer=checkpointer or make_checkpointer())