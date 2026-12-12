from __future__ import annotations

import operator
from typing import Annotated, Any, Optional, TypedDict

from .models import ParsedRequest, Posting, PostingExtraction, SearchPlan


class AgentState(TypedDict, total=False):
    # input
    raw_request: str
    parsed_request: Optional[ParsedRequest]
    # human-in-the-loop
    clarifying_questions: list[str]
    user_answers: dict[str, str]            # question -> answer
    clarify_rounds: int                     # config.clarify.max_rounds se cap
    # search
    search_plan: Optional[SearchPlan]
    retry_count: int                        # broaden attempts
    postings: list[Posting]                 # deduped pool (sab fetched)
    relevance: dict[str, bool]              # judge hui postings; key absent = unverified
    fetch_errors: Annotated[list[str], operator.add]
    # analysis (reducer: parallel Send nodes ek hi key me likhenge)
    extractions: Annotated[list[PostingExtraction], operator.add]
    skill_map: dict[str, str]               # raw skill -> canonical
    aggregates: dict[str, Any]              # Python-computed stats + facts
    # output
    brief: Optional[dict[str, Any]]         # Brief.model_dump
    brief_markdown: str
    run_notes: Annotated[list[str], operator.add]