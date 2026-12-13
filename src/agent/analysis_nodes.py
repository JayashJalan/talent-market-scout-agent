from __future__ import annotations

import re
import threading
from collections import Counter
from datetime import datetime, timezone
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage

from .aggregate import (
    build_aggregates, build_skill_map, by_id, confidence_for, signals_text, titles_text, ungrounded_numbers,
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
    """Send parallel chalata hai; concurrency config se cap hoti hai (token budget pacer sambhalta hai)."""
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


def _split(batch: list[Posting]) -> list[list[Posting]]:
    if len(batch) <= 1:
        return [batch]
    mid = (len(batch) + 1) // 2
    return [batch[:mid], batch[mid:]]


# ---------- extraction (parallel via Send) ----------
def _extract_once(batch: list[Posting], role: str) -> tuple[list[PostingExtraction], list[str]]:
    """Returns (extractions, error_types). Model kuch postings omit kare toh errs khali rehta hai, out chhota."""
    s = get_settings()
    listing = "\n\n".join(
        f"[{i}] {p.title} | {p.company or '-'}\n{p.snippet[: s.analysis.snippet_chars]}"
        for i, p in enumerate(batch, 1)
    )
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
    s = get_settings()
    batch, role = payload["batch"], payload.get("role", "")
    done: dict[str, PostingExtraction] = {}
    reasons: Counter = Counter()
    pending: list[list[Posting]] = [batch]
    after_first = 0
    rounds_used = 0

    for round_no in range(1, s.analysis.max_extract_rounds + 1):
        rounds_used = round_no
        nxt: list[list[Posting]] = []
        for part in pending:
            with _gate():
                out, errs = _extract_once(part, role)
            for e in out:
                done[e.posting_id] = e
            reasons.update(errs)
            missing = [p for p in part if p.id not in done]
            if missing:
                # call fail hui toh batch aadha karo; model ne sirf omit kiya toh missing ko ek chhote batch me
                nxt.extend(_split(missing) if errs else [missing])
        if round_no == 1:
            after_first = len(done)
        pending = nxt
        if not pending:
            break

    unprocessed = sum(len(p) for p in pending)
    recovered = len(done) - after_first
    notes: list[str] = []
    if recovered > 0:
        notes.append(f"Skill extraction: {recovered} posting(s) were re-extracted after the model omitted them or failed")
    if unprocessed:
        notes.append(
            f"Skill extraction could not process {unprocessed} of {len(batch)} postings of a batch "
            f"after {rounds_used} round(s) ({dict(reasons) or 'model omitted them'})"
        )
    return {"extractions": list(done.values()), "run_notes": notes}


# ---------- alias merge + display names ----------
def normalize_skills(state: AgentState) -> dict:
    s = get_settings()
    ex = by_id(state.get("extractions", []))
    counts = Counter(sk for e in ex.values() for sk in set(e.skills))
    if not counts:
        return {"skill_map": {}, "run_notes": [f"Skills: no postings had extractable skills (0 of {len(ex)})"]}
    role = state["parsed_request"].role
    top = [k for k, _ in counts.most_common(s.analysis.max_skills_to_normalize)]
    groups: list[tuple[str, list[str]]] = []
    drops: list[str] = []
    notes: list[str] = []
    try:
        res = structured_call(
            SkillGroups,
            [
                SystemMessage(NORMALIZE_SYSTEM.format(role=role)),
                HumanMessage("Skills (name | postings):\n" + "\n".join(f"{k} | {counts[k]}" for k in top)),
            ],
            role="planner",
        )
        groups = [(g.canonical, g.members) for g in res.groups]
        drops = list(res.drop)
    except RuntimeError:
        notes.append("Skill cleanup by the LLM failed; only fuzzy matching was applied and skill names keep their raw form")
    mapping = build_skill_map(dict(counts), groups, s.analysis.skill_fuzzy_threshold, drops=drops)
    kept = {v for v in mapping.values() if v}
    dropped = sorted((r for r, v in mapping.items() if not v), key=lambda r: -counts[r])
    with_raw = sum(1 for e in ex.values() if e.skills)

    notes.append(
        f"Skills: {with_raw} of {len(ex)} postings had extractable skills before cleanup; "
        f"{len(counts)} distinct raw skills became {len(kept)} canonical skills ({len(dropped)} dropped)"
    )
    if dropped:
        cap = s.analysis.max_listed_drops
        listed = ", ".join(f"{r} ({counts[r]})" for r in dropped[:cap])
        more = f" and {len(dropped) - cap} more" if len(dropped) > cap else ""
        notes.append(f"Skills dropped as not concrete for this role: {listed}{more}")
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
    """Insights ke numbers is blob se match hone chahiye."""
    return "\n".join([f["display"] for f in agg["facts"]] + [signals_text(agg), titles_text(agg)])


def _trusted_blob(agg: dict) -> str:
    """Summary aur outlook reason sirf High/Medium facts ke numbers use kar sakte hain."""
    good = [f["display"] for f in agg["facts"] if f["confidence"] != "Low"]
    return "\n".join(good + [signals_text(agg), titles_text(agg)])


def _facts_prompt(agg: dict) -> str:
    return "\n".join(f"- {f['key']} [{f['confidence']}, n={f['n']}]: {f['display']}" for f in agg["facts"])


def _brief_prompt(req: ParsedRequest, agg: dict) -> str:
    return (
        f"Request: {req.model_dump_json(exclude_none=True)}\n\n"
        f"FACTS (key [confidence, postings behind it]: statement):\n{_facts_prompt(agg)}\n\n"
        f"OUTLOOK SIGNALS (demand side only):\n{signals_text(agg)}\n\n"
        f"COMMON TITLES:\n{titles_text(agg)}"
    )


def _fallback_summary(req: ParsedRequest, agg: dict) -> str:
    n = agg["demand"]["n_relevant"]
    where = f" in {req.location}" if req.location else ""
    if n == 0:
        return f"No relevant postings were found for {req.role}{where}, so no market statistics can be reported."
    parts = [
        f["display"] for f in agg["facts"]
        if f["key"] in ("demand_volume", "recency") and f["confidence"] != "Low"
    ]
    if not parts:
        return (
            f"Only {n} relevant postings were found for {req.role}{where}, "
            f"so the market picture is thin and the insights below are directional."
        )
    return f"For {req.role}{where}: " + ". ".join(parts) + "."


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
    s = get_settings()
    agg = state["aggregates"]
    req: ParsedRequest = state["parsed_request"]
    n_rel = agg["demand"]["n_relevant"]
    blob, trusted = _grounding_blob(agg), _trusted_blob(agg)
    facts_by_key = {f["key"]: f for f in agg["facts"]}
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
        missing = [m for m in f["must_include"] if m.casefold() not in text.casefold()]
        if bad:
            notes.append(f"Number check: insight '{f['key']}' contained figures not in the computed facts {bad}; replaced with the computed statement")
            text = f["display"]
        elif missing:
            notes.append(f"Coverage check: insight '{f['key']}' omitted {missing}; replaced with the computed statement")
            text = f["display"]
        insights.append(Insight(
            topic=f["key"], finding=text, confidence=f["confidence"],
            n_postings=f["n"], evidence_posting_ids=f["evidence_ids"],
        ))

    summary = draft.summary
    bad = ungrounded_numbers(summary, trusted)
    if bad:
        notes.append(f"Number check: summary used figures outside the High/Medium facts {bad}; replaced")
        summary = _fallback_summary(req, agg)

    reason = draft.outlook_reason
    bad = ungrounded_numbers(reason, trusted)
    if bad:
        notes.append(f"Number check: outlook reason used figures outside the High/Medium facts {bad}; replaced")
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
            confidence=facts_by_key["salary_band"]["confidence"],
        )

    skills_fact = facts_by_key.get("top_skills")
    brief = Brief(
        role=req.role,
        location=req.location,
        generated_on=datetime.now(timezone.utc).date().isoformat(),
        summary=summary,
        insights=insights,
        recommendations=Recommendations(
            job_title=job_title,
            salary_band=band,
            top_skills=[x["skill"] for x in agg["skills"]["top"]],
            skills_confidence=skills_fact["confidence"] if skills_fact else None,
            skills_n=skills_fact["n"] if skills_fact else 0,
        ),
        hiring_outlook=HiringOutlook(
            label=draft.outlook, reason=reason,
            confidence=confidence_for(n_rel, s, cap=s.confidence.outlook_cap),
        ),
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