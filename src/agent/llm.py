from __future__ import annotations

import logging
import re
import threading
import time
from collections import defaultdict, deque
from typing import Callable, Literal, Optional, TypeVar

from langchain_core.messages import AIMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel

from .config import get_settings

try:  # langchain-core >= 0.3.49
    from langchain_core.callbacks import UsageMetadataCallbackHandler
except ImportError:  # purana version: asli usage nahi milegi, estimate chalega
    UsageMetadataCallbackHandler = None

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

_LIMIT_RE = re.compile(r"Limit\s+(\d+)")
_WAIT_RE = re.compile(r"try again in\s+(?:(\d+)m(?!s))?\s*(?:([\d.]+)\s*(ms|s))?", re.I)


def parse_rate_limit(message: str) -> tuple[Optional[int], Optional[float]]:
    """Groq ke 429 message se (limit, wait_seconds). Jaise: 'Limit 8000, ... try again in 787.5ms'."""
    lim = _LIMIT_RE.search(message)
    wait = _WAIT_RE.search(message)
    seconds: Optional[float] = None
    if wait and (wait.group(1) or wait.group(2)):
        seconds = int(wait.group(1) or 0) * 60.0
        if wait.group(2):
            v = float(wait.group(2))
            seconds += v / 1000 if wait.group(3).lower() == "ms" else v
    return (int(lim.group(1)) if lim else None, seconds)


class TokenPacer:
    """Model-wise 60s sliding-window token budget.
    - Har call ki usage record hoti hai, limit pata ho ya nahi (baad me seekhi limit ke saath window pehle se bhari rehti hai).
    - 429 message se provider ki asli limit seekhta hai.
    - Call ke baad settle() estimate ko asli usage se badal deta hai."""

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self._clock, self._sleep = clock, sleep
        self._lock = threading.Lock()
        self._events: dict[str, deque] = defaultdict(deque)  # entries: [timestamp, tokens]
        self._learned: dict[str, int] = {}

    def limit_for(self, model: str) -> int:
        cfg = get_settings().llm
        return self._learned.get(model) or cfg.tpm_limits.get(model, 0) or cfg.default_tpm

    def learn(self, model: str, limit: int) -> None:
        self._learned[model] = limit

    def _budget(self, model: str) -> int:
        limit = self.limit_for(model)
        return max(1, int(limit * get_settings().llm.tpm_safety)) if limit > 0 else 0

    @staticmethod
    def _trim(q: deque, now: float) -> None:
        while q and now - q[0][0] >= 60:
            q.popleft()

    def acquire(self, model: str, tokens: int) -> float:
        """Budget milne tak sota hai. Returns kitni der wait kiya (seconds)."""
        waited = 0.0
        while True:
            with self._lock:
                now = self._clock()
                q = self._events[model]
                self._trim(q, now)
                budget = self._budget(model)
                if budget <= 0:                      # limit abhi pata nahi: wait nahi, par usage record karo
                    q.append([now, tokens])
                    return waited
                t = min(tokens, budget)              # budget se bada request khali window me akela jaa sakta hai
                used = sum(e[1] for e in q)
                if used + t <= budget:
                    q.append([now, t])
                    return waited
                need, freed, wait = used + t - budget, 0, 0.0
                for ts, tk in q:
                    freed += tk
                    wait = ts + 60 - now
                    if freed >= need:
                        break
            wait = max(wait, 0.05)
            log.info("[pace] %s: waiting %.0fs for the token budget (%d tokens/min)", model, wait, self.limit_for(model))
            self._sleep(wait)
            waited += wait

    def settle(self, model: str, reserved: int, actual: int) -> None:
        """Reserve kiye estimate ki jagah asli usage rakhta hai."""
        with self._lock:
            budget = self._budget(model)
            rec = min(reserved, budget) if budget > 0 else reserved
            for e in reversed(self._events[model]):
                if e[1] == rec:
                    e[1] = actual
                    return
            self._events[model].append([self._clock(), actual])


_PACER = TokenPacer()


def get_pacer() -> TokenPacer:
    return _PACER


def _text_of(m) -> str:
    if isinstance(m, tuple):
        return str(m[1])
    return str(getattr(m, "content", m))


def estimate_tokens(messages: list) -> int:
    c = get_settings().llm
    chars = sum(len(_text_of(m)) for m in messages)
    return int(chars / c.chars_per_token) + c.completion_reserve_tokens


def _actual_tokens(cb) -> Optional[int]:
    if cb is None:
        return None
    try:
        total = sum(int(v.get("total_tokens", 0)) for v in cb.usage_metadata.values())
    except Exception:
        return None
    return total or None


def _chain_of_models(primary: str) -> list[str]:
    return list(dict.fromkeys([primary, get_settings().model_fallback]))  # order rakhta hai, duplicate hatata hai


def _is_rate_limit(err: Exception) -> bool:
    return type(err).__name__ == "RateLimitError" or "rate_limit_exceeded" in str(err)


def _on_failure(model: str, attempt: int, attempts: int, err: Exception, t0: float, errors: list[str]) -> None:
    cfg = get_settings().llm
    errors.append(f"{model}#{attempt}:{type(err).__name__}")
    log.warning(
        "[llm] %s attempt %d failed after %.1fs: %s: %s",
        model, attempt, time.perf_counter() - t0, type(err).__name__, str(err)[:400],
    )
    delay = float(min(2**attempt, 10))
    if _is_rate_limit(err):
        limit, wait = parse_rate_limit(str(err))
        if limit:
            _PACER.learn(model, limit)  # provider ki asli limit
        if wait is not None:
            delay = min(wait + 0.25, float(cfg.max_rate_limit_wait_s))
    if attempt < attempts:
        time.sleep(delay)


def structured_call(
    schema: type[T],
    messages: list,
    role: Literal["planner", "extractor"] = "planner",
    retries: Optional[int] = None,
) -> T:
    """Structured output: primary model, phir fallback. retries None ho toh config.llm.max_retries.
    retries=1 matlab fast-fail: primary fail hote hi seedha fallback model. Har call pacer se guzarti hai."""
    s = get_settings()
    attempts = retries or s.llm.max_retries
    primary = s.model_planner if role == "planner" else s.model_extractor
    tokens = estimate_tokens(messages)
    errors: list[str] = []
    for model in _chain_of_models(primary):
        chain = ChatGroq(
            model=model, temperature=s.llm.temperature, timeout=s.llm.timeout_s, max_retries=0
        ).with_structured_output(schema, method=s.llm.structured_method)
        for attempt in range(1, attempts + 1):
            _PACER.acquire(model, tokens)
            t0 = time.perf_counter()
            cb = UsageMetadataCallbackHandler() if UsageMetadataCallbackHandler else None
            try:
                result = chain.invoke(messages, config={"callbacks": [cb]} if cb else None)
                if result is None:
                    raise ValueError("empty structured output")
                actual = _actual_tokens(cb)
                if actual:
                    _PACER.settle(model, tokens, actual)
                log.info("[llm] %s ok in %.1fs (%s)", model, time.perf_counter() - t0, schema.__name__)
                return result
            except Exception as e:  # malformed JSON, validation, 400/404, 429, timeout
                _on_failure(model, attempt, attempts, e, t0, errors)
    raise RuntimeError("LLM call failed: " + "; ".join(errors))


def tool_call_invoke(messages: list, tools: list) -> AIMessage:
    """Model ko tools ke saath bind karke ek turn chalata hai (pacer + retries + fallback model)."""
    s = get_settings()
    attempts = s.llm.max_retries
    tokens = estimate_tokens(messages)
    errors: list[str] = []
    for model in _chain_of_models(s.model_planner):
        llm = ChatGroq(
            model=model, temperature=s.llm.temperature, timeout=s.llm.timeout_s, max_retries=0
        ).bind_tools(tools)
        for attempt in range(1, attempts + 1):
            _PACER.acquire(model, tokens)
            t0 = time.perf_counter()
            try:
                out = llm.invoke(messages)
                actual = (getattr(out, "usage_metadata", None) or {}).get("total_tokens")
                if actual:
                    _PACER.settle(model, tokens, int(actual))
                log.info("[llm] %s tool-call ok in %.1fs", model, time.perf_counter() - t0)
                return out
            except Exception as e:
                _on_failure(model, attempt, attempts, e, t0, errors)
    raise RuntimeError("Tool-calling LLM failed: " + "; ".join(errors))