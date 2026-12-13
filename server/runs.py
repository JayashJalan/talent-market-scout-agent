from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Optional

from langgraph.types import Command

from src.agent.graph import build_graph

log = logging.getLogger(__name__)

MAX_ACTIVE = int(os.getenv("MAX_ACTIVE_RUNS", "1"))        # Groq free-tier quota shared hai
RUNS_PER_HOUR = int(os.getenv("MAX_RUNS_PER_HOUR", "6"))   # per IP (soft limit)
RUN_TTL_S = int(os.getenv("RUN_TTL_S", "3600"))


class Busy(Exception):
    pass


class RateLimited(Exception):
    pass


class Conflict(Exception):
    pass


@dataclass
class Run:
    id: str
    request: str
    status: str = "running"            # running | waiting | done | error
    steps: list[str] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)
    brief: Optional[dict] = None
    markdown: str = ""
    notes: list[str] = field(default_factory=list)
    error: Optional[str] = None
    created: float = field(default_factory=time.time)


class RunManager:
    """Har run apni thread me chalta hai; graph + MemorySaver process-wide hain (isliye single worker)."""

    def __init__(self, graph) -> None:
        self._graph = graph
        self._runs: dict[str, Run] = {}
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def _running(self) -> int:
        return sum(r.status == "running" for r in self._runs.values())

    def _purge(self, now: float) -> None:
        stale = [i for i, r in self._runs.items() if r.status != "running" and now - r.created > RUN_TTL_S]
        for i in stale:
            del self._runs[i]

    def start(self, text: str, ip: str) -> Run:
        now = time.time()
        with self._lock:
            self._purge(now)
            if self._running() >= MAX_ACTIVE:
                raise Busy(
                    "Another analysis is running right now. The free LLM tier has a shared token quota, "
                    "so runs are processed one at a time. Please retry in a couple of minutes."
                )
            hits = self._hits[ip]
            while hits and now - hits[0] > 3600:
                hits.popleft()
            if len(hits) >= RUNS_PER_HOUR:
                raise RateLimited(f"Limit of {RUNS_PER_HOUR} analyses per hour reached. Please try again later.")
            hits.append(now)
            run = Run(id=uuid.uuid4().hex, request=text)
            self._runs[run.id] = run
        self._launch(run, {"raw_request": text})
        return run

    def get(self, run_id: str) -> Optional[Run]:
        with self._lock:
            return self._runs.get(run_id)

    def answer(self, run_id: str, answers: list[str]) -> Run:
        with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                raise KeyError(run_id)
            if run.status != "waiting":
                raise Conflict("This run is not waiting for answers.")
            if len(answers) != len(run.questions):
                raise ValueError(f"Expected {len(run.questions)} answer(s).")
            if self._running() >= MAX_ACTIVE:
                raise Busy("Another analysis is running right now. Please retry in a moment.")
            run.status = "running"
            run.questions = []
        self._launch(run, Command(resume=answers))   # same thread_id par resume
        return run

    def _launch(self, run: Run, graph_input: Any) -> None:
        threading.Thread(target=self._drive, args=(run, graph_input), daemon=True).start()

    def _drive(self, run: Run, graph_input: Any) -> None:
        cfg = {"configurable": {"thread_id": run.id}}
        try:
            for chunk in self._graph.stream(graph_input, cfg, stream_mode="updates"):
                for node in chunk:
                    if not node.startswith("__"):
                        run.steps.append(node)
            snap = self._graph.get_state(cfg)
            if snap.next:                                   # interrupt() par ruka hai
                run.questions = list(snap.tasks[0].interrupts[0].value["questions"])
                run.status = "waiting"
                return
            values = snap.values
            run.brief = values.get("brief")
            run.markdown = values.get("brief_markdown", "")
            run.notes = list(values.get("run_notes", []))
            run.status = "done"
        except Exception as e:
            log.exception("run %s failed", run.id)
            run.error = f"The analysis failed ({type(e).__name__}). Please try again."
            run.status = "error"

    @staticmethod
    def view(run: Run) -> dict[str, Any]:
        return {
            "id": run.id,
            "status": run.status,
            "request": run.request,
            "steps": list(run.steps),
            "questions": list(run.questions),
            "brief": run.brief,
            "markdown": run.markdown,
            "notes": [] if run.brief else list(run.notes),   # brief nahi bana toh wajah dikhane ke liye
            "error": run.error,
        }


MANAGER = RunManager(build_graph())