from __future__ import annotations

import time
from typing import Literal, TypeVar

from langchain_groq import ChatGroq
from pydantic import BaseModel

from .config import get_settings

T = TypeVar("T", bound=BaseModel)


def structured_call(schema: type[T], messages: list, role: Literal["planner", "extractor"] = "planner") -> T:
    """Structured output with retries, phir fallback model. Models/limits sab config se."""
    s = get_settings()
    primary = s.model_planner if role == "planner" else s.model_extractor
    errors: list[str] = []
    for model in dict.fromkeys([primary, s.model_fallback]):  # order rakhta hai, duplicate hatata hai
        chain = ChatGroq(model=model, temperature=s.llm.temperature).with_structured_output(schema)
        for attempt in range(1, s.llm.max_retries + 1):
            try:
                result = chain.invoke(messages)
                if result is None:
                    raise ValueError("empty structured output")
                return result
            except Exception as e:  # malformed JSON, validation, 429, timeout
                errors.append(f"{model}#{attempt}:{type(e).__name__}")
                time.sleep(min(2**attempt, 10))
    raise RuntimeError("LLM call failed: " + "; ".join(errors))