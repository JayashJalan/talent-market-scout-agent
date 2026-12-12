from __future__ import annotations

import re
import threading
from collections import Counter
from datetime import datetime, timezone
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage

from .aggregate import (
    build_aggregates, build_skill_map, by_id, signals_text, titles_text, ungrounded_numbers,
)
from .config import get_settings
from .llm import structured_call
from .models import (
    BatchExtraction, Brief, BriefDraft, HiringOutlook, Insight, InsightText, ParsedRequest,
    Posting, PostingExtraction, Recommendations, RunNotes, SalaryBand, SkillGroups,
)
from .nodes import relevant_postings
from .prompts import BRIEF_SYSTEM, EXTRACT_SYSTEM, NORMALIZE_SYSTEM
from .render import brief_to_markdown
from .state import AgentState


class BatchPayload(TypedDict):
    batch: list[Posting]
    role: str


_sem: threading.BoundedSemaphore | None = None
_sem_lock = threading.Lock()


def _gate() -> threading.BoundedSemaphore:
    """Send parallel chalata hai; Groq ke liye concurrency config se cap karte hain."""
    global _sem
    with _sem_lock:
        if _sem is None:
            _sem = threading.BoundedSemaphore(max(1, get_settings().analysis.max_concurrency))
        return _sem


def _norm(text: str | None) -> str:
    return re.sub(r"\W+", " ", (text or "").lower()).strip()


def _clean_skills(raw: list[str], max_n: int) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for s in raw:
        k = re.sub(r"\s+", " ", s.strip().lower())
        if k and k not in seen:
            seen.add(k)
            out.append(k)
    return out[:max_n]


# ---------- extraction (parallel via Send) ----------
def _extract_once(batch: list[Posting], role: str) -> tuple[list[PostingExtraction], list[str]]:
    s = get_settings()
    listing = "\n\n".join(f"[{i}] {p.title} | {p.company or '-'}\n{p.snippet}" for i, p in enumerate(batch, 1))
    try:
        res = structured_call(
            BatchExtraction,
            [
                SystemMessage(EXTRACT_SYSTEM.format(max_skills=s.analysis.max_skills_per_posting)),
                HumanMessage(f"Role being analysed: {role}\n\nPostings:\n{listing}"),
            ],
            role="extractor",
            retries=s.analysis.llm_retries,
        )
    except RuntimeError as e:
        return [], re.findall(r"#\d+:(\w+)", str(e)) or ["UnknownError"]

    out: list[PostingExtraction] = []
    seen: set[int] = set()
    for item in res.items:
        if not (1 <= item.no <= len(batch)) or item.no in seen:
            continue
        seen.add(item.no)
        out.append(PostingExtraction(
            posting_id=batch[item.no - 1].id,
            skills=_clean_skills(item.skills, s.analysis.max_skills_per_posting),
            seniority=item.seniority,
        ))
    if not out:
        return [], ["EmptyOutput"]
    return out, []


def extract_batch(payload: BatchPayload) -> dict:
    batch, role = payload["batch"], payload.get("role", "")
    with _gate():
        out, errs = _extract_once(batch, role)
        reasons = list(errs)
        if errs and len(batch) > 1:  # fail hua toh aadha karke ek baar aur
            out, reasons = [], []
            mid = (len(batch) + 1) // 2
            for half in (batch[:mid], batch[mid:]):
                o, e = _extract_once(half, role)
                out += o
                reasons += e
    notes: list[str] = []
    if len(out) < len(batch):
        why = dict(Counter(reasons)) or "model omitted some postings"
        notes.append(f"Skill extraction processed {len(out)}/{len(batch)} postings of a batch ({why})")
    return {"extractions": out, "run_notes": notes}


# ---------- alias merge ----------
def normalize_skills(state: AgentState) -> dict:
    s = get_settings()
    ex = by_id(state.get("extractions", []))
    counts = Counter(sk for e in ex.values() for sk in set(e.skills))
    if not counts:
        return {"skill_map": {}}
    top = [k for k, _ in counts.most_common(s.analysis.max_skills_to_normalize)]
    groups: list[tuple[str, list[str]]] = []
    notes: list[str] = []
    try:
        res = structured_call(
            SkillGroups,
            [
                SystemMessage(NORMALIZE_SYSTEM),
                HumanMessage("Skills (name | postings):\n" + "\n".join(f"{k} | {counts[k]}" for k in top)),
            ],
            role="planner",
        )
        groups = [(g.canonical, g.members) for g in res.groups]
    except RuntimeError:
        notes.append("Skill alias merging by the LLM failed; fuzzy matching only")
    mapping = build_skill_map(dict(counts), groups, s.analysis.skill_fuzzy_threshold)
    notes.append(f"Skills: {len(counts)} distinct raw skills merged into {len(set(mapping.values()))} canonical skills")
    return {"skill_map": mapping, "run_notes": notes}


# ---------- aggregate (pure Python) ----------
def aggregate(state: AgentState) -> dict:
    s = get_settings()
    plan, req = state["search_plan"], state["parsed_request"]
    market = s.adzuna.currency_by_country.get(plan.country, "")
    notes: list[str] = []
    if req.currency and market and req.currency.upper() != market.upper():
        notes.append(f"Requested currency {req.currency.upper()} was not converted; figures are in {market}")
    if not market:
        notes.append("Currency for this market is not configured; salary figures carry no currency label")

    agg = build_aggregates(
        relevant_postings(state), state.get("extractions", []), state.get("skill_map", {}),
        market, plan.max_days_old, s, datetime.now(timezone.utc),
    )
    sal = agg["salary"]
    if sal["n_disclosed"]:
        notes.append("Salaries are annual figures as reported by Adzuna in the market's local currency (real, non-estimated pay only)")
    if sal["outliers_flagged"]:
        notes.append(f"{sal['outliers_flagged']} implausible salary value(s) excluded from salary statistics")
    return {"aggregates": agg, "run_notes": notes}


# ---------- brief ----------
def _grounding_blob(agg: dict) -> str:
    return "\n".join([f["display"] for f in agg["facts"]] + [signals_text(agg), titles_text(agg)])


def _brief_prompt(req: ParsedRequest, agg: dict) -> str:
    facts = "\n".join(f"- {f['key']}: {f['display']}" for f in agg["facts"])
    return (
        f"Request: {req.model_dump_json(exclude_none=True)}\n\n"
        f"FACTS:\n{facts}\n\n"
        f"OUTLOOK SIGNALS (demand side only):\n{signals_text(agg)}\n\n"
        f"COMMON TITLES:\n{titles_text(agg)}"
    )


def _fallback_summary(req: ParsedRequest, agg: dict) -> str:
    n = agg["demand"]["n_relevant"]
    where = f" in {req.location}" if req.location else ""
    if n == 0:
        return f"No relevant postings were found for {req.role}{where}, so no market statistics can be reported."
    return f"{n} relevant postings were analysed for {req.role}{where}; the insights below carry the computed figures."


def _fallback_draft(req: ParsedRequest, agg: dict, reason: str) -> BriefDraft:
    titles = [t["title"] for t in agg["demand"]["top_titles"]]
    return BriefDraft(
        summary=_fallback_summary(req, agg),
        insights=[InsightText(fact_key=f["key"], finding=f["display"]) for f in agg["facts"]],
        job_title=titles[0] if titles else req.role,
        outlook="Competitive",
        outlook_reason=f"Neutral default label, not evidence-based: {reason}.",
    )


def write_brief(state: AgentState) -> dict:
    agg = state["aggregates"]
    req: ParsedRequest = state["parsed_request"]
    n_rel = agg["demand"]["n_relevant"]
    blob = _grounding_blob(agg)
    notes: list[str] = []

    draft = None
    if n_rel:
        try:
            draft = structured_call(
                BriefDraft,
                [SystemMessage(BRIEF_SYSTEM), HumanMessage(_brief_prompt(req, agg))],
                role="planner",
            )
        except RuntimeError:
            notes.append("Brief writer model unavailable; the computed statements are used directly")
    if draft is None:
        draft = _fallback_draft(req, agg, "no relevant postings were found" if not n_rel else "the writer model was unavailable")

    # insights: facts hi source of truth; LLM sirf wording deta hai
    drafted: dict[str, str] = {}
    for it in draft.insights:
        drafted.setdefault(it.fact_key, it.finding)
    insights: list[Insight] = []
    for f in agg["facts"]:
        text = drafted.get(f["key"]) or f["display"]
        bad = ungrounded_numbers(text, blob)
        if bad:
            notes.append(f"Number check: insight '{f['key']}' contained figures not in the computed facts {bad}; replaced with the computed statement")
            text = f["display"]
        insights.append(Insight(
            topic=f["key"], finding=text, confidence=f["confidence"],
            n_postings=f["n"], evidence_posting_ids=f["evidence_ids"],
        ))

    summary = draft.summary
    bad = ungrounded_numbers(summary, blob)
    if bad:
        notes.append(f"Number check: summary contained figures not in the computed facts {bad}; replaced")
        summary = _fallback_summary(req, agg)

    reason = draft.outlook_reason
    bad = ungrounded_numbers(reason, blob)
    if bad:
        notes.append(f"Number check: outlook reason contained figures not in the computed facts {bad}; replaced")
        reason = "Judged from the demand-side signals only."
    notes.append("Hiring outlook is a demand-side proxy: the data has no candidate-supply information, so treat it as indicative")

    titles = [t["title"] for t in agg["demand"]["top_titles"]]
    allowed = {_norm(t): t for t in titles}
    allowed.setdefault(_norm(req.role), req.role)
    job_title = allowed.get(_norm(draft.job_title)) or (titles[0] if titles else req.role)

    sal = agg["salary"]
    band = None
    if sal["median"] is not None:
        band = SalaryBand(
            low=sal["p25"], high=sal["p75"], median=sal["median"],
            currency=sal["currency"], period=sal["period"], n=sal["n_used"],
        )

    brief = Brief(
        role=req.role,
        location=req.location,
        generated_on=datetime.now(timezone.utc).date().isoformat(),
        summary=summary,
        insights=insights,
        recommendations=Recommendations(
            job_title=job_title, salary_band=band,
            top_skills=[x["skill"] for x in agg["skills"]["top"]],
        ),
        hiring_outlook=HiringOutlook(label=draft.outlook, reason=reason),
        run_notes=RunNotes(
            questions_answers=state.get("user_answers", {}),
            postings_fetched=len(state.get("postings", [])),
            postings_relevant=n_rel,
            postings_analysed=agg["skills"]["n_extracted"],
            notes=list(state.get("run_notes", [])) + notes,
        ),
        stats=agg,
    )
    return {"brief": brief.model_dump(mode="json"), "run_notes": notes}


def render(state: AgentState) -> dict:
    return {"brief_markdown": brief_to_markdown(Brief.model_validate(state["brief"]))}