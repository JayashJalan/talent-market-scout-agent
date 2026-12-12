from __future__ import annotations

import logging
import time
from typing import Literal, Optional, TypeVar

from langchain_core.messages import AIMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel

from .config import get_settings

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


def _chain_of_models(primary: str) -> list[str]:
    return list(dict.fromkeys([primary, get_settings().model_fallback]))  # order rakhta hai, duplicate hatata hai


def structured_call(
    schema: type[T],
    messages: list,
    role: Literal["planner", "extractor"] = "planner",
    retries: Optional[int] = None,
) -> T:
    """Structured output: primary model, phir fallback. retries None ho toh config.llm.max_retries.
    retries=1 matlab fast-fail: primary fail hote hi seedha fallback model."""
    s = get_settings()
    attempts = retries or s.llm.max_retries
    primary = s.model_planner if role == "planner" else s.model_extractor
    errors: list[str] = []
    for model in _chain_of_models(primary):
        chain = ChatGroq(
            model=model, temperature=s.llm.temperature, timeout=s.llm.timeout_s
        ).with_structured_output(schema, method=s.llm.structured_method)
        for attempt in range(1, attempts + 1):
            t0 = time.perf_counter()
            try:
                result = chain.invoke(messages)
                if result is None:
                    raise ValueError("empty structured output")
                log.info("[llm] %s ok in %.1fs (%s)", model, time.perf_counter() - t0, schema.__name__)
                return result
            except Exception as e:  # malformed JSON, validation, 400/404, 429, timeout
                errors.append(f"{model}#{attempt}:{type(e).__name__}")
                log.warning(
                    "[llm] %s attempt %d failed after %.1fs: %s: %s",
                    model, attempt, time.perf_counter() - t0, type(e).__name__, str(e)[:400],
                )
                if attempt < attempts:
                    time.sleep(min(2**attempt, 10))
    raise RuntimeError("LLM call failed: " + "; ".join(errors))


def tool_call_invoke(messages: list, tools: list) -> AIMessage:
    """Model ko tools ke saath bind karke ek turn chalata hai (retries + fallback model)."""
    s = get_settings()
    attempts = s.llm.max_retries
    errors: list[str] = []
    for model in _chain_of_models(s.model_planner):
        llm = ChatGroq(model=model, temperature=s.llm.temperature, timeout=s.llm.timeout_s).bind_tools(tools)
        for attempt in range(1, attempts + 1):
            t0 = time.perf_counter()
            try:
                out = llm.invoke(messages)
                log.info("[llm] %s tool-call ok in %.1fs", model, time.perf_counter() - t0)
                return out
            except Exception as e:
                errors.append(f"{model}#{attempt}:{type(e).__name__}")
                log.warning(
                    "[llm] %s tool-call attempt %d failed after %.1fs: %s: %s",
                    model, attempt, time.perf_counter() - t0, type(e).__name__, str(e)[:400],
                )
                if attempt < attempts:
                    time.sleep(min(2**attempt, 10))
    raise RuntimeError("Tool-calling LLM failed: " + "; ".join(errors))