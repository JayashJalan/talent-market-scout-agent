from __future__ import annotations

import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Iterable, Optional

from rapidfuzz import fuzz

from .config import Settings
from .models import Posting, PostingExtraction

_ORDER = ["Low", "Medium", "High"]
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


# ---------- small helpers ----------
def pct(part: int, whole: int) -> float:
    return round(100 * part / whole, 1) if whole else 0.0


def money(v: float, currency: str) -> str:
    return f"{currency} {v:,.0f}".strip()


def confidence_for(n: int, cfg: Settings, cv: Optional[float] = None, cap: Optional[str] = None) -> str:
    """Thresholds config se. cv (std/mean) high consistency check hai; cap = evidence ki quality limit."""
    c = cfg.confidence
    if n >= c.high_min_n and (cv is None or cv <= c.high_max_cv):
        level = "High"
    elif n >= c.medium_min_n:
        level = "Medium"
    else:
        level = "Low"
    if cap and _ORDER.index(level) > _ORDER.index(cap):
        level = cap
    return level


def by_id(extractions: list[PostingExtraction], ids: Optional[set[str]] = None) -> dict[str, PostingExtraction]:
    out: dict[str, PostingExtraction] = {}
    for e in extractions:
        if ids is None or e.posting_id in ids:
            out.setdefault(e.posting_id, e)  # duplicate aaye toh pehla rakho
    return out


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


# ---------- skills: alias map ----------
def fuzzy_merge(mapping: dict[str, str], freq: dict[str, int], threshold: int) -> dict[str, str]:
    """Spelling/typo safety-net: kam frequent naam ko lagbhag-same zyada frequent naam me merge karta hai."""
    names = sorted(set(mapping.values()), key=lambda n: -freq.get(n, 0))
    rep: dict[str, str] = {}
    kept: list[str] = []
    for n in names:
        match = next((k for k in kept if fuzz.ratio(n.lower(), k.lower()) >= threshold), None)
        if match:
            rep[n] = match
        else:
            kept.append(n)
            rep[n] = n
    return {raw: rep[canon] for raw, canon in mapping.items()}


def build_skill_map(
    counts: dict[str, int],
    groups: list[tuple[str, list[str]]],
    threshold: int,
    drops: Iterable[str] = (),
) -> dict[str, str]:
    """Groups (display name + aliases) + drops + rapidfuzz.
    Har raw skill sirf ek group me jaa sakti hai. Dropped skill ka value "" hota hai (analysis se bahar)."""
    mapping = {raw: raw for raw in counts}
    assigned: set[str] = set()
    for canonical, members in groups:
        canonical = canonical.strip()
        if not canonical:
            continue
        for m in members:
            key = m.strip().lower()
            if key in mapping and key not in assigned:
                mapping[key] = canonical
                assigned.add(key)
    dropped = {d.strip().lower() for d in drops} - assigned  # group me assign hui skill drop nahi hoti
    live = {r: c for r, c in mapping.items() if r not in dropped}
    freq: Counter = Counter()
    for r, c in counts.items():
        if r not in dropped:
            freq[mapping[r]] += c
    merged = fuzzy_merge(live, dict(freq), threshold)
    return {**merged, **{r: "" for r in dropped if r in mapping}}


# ---------- stats ----------
def demand_stats(rel: list[Posting], cfg: Settings, now: datetime) -> dict[str, Any]:
    employers = Counter(p.company for p in rel if p.company)
    n_with_company = sum(employers.values())
    top = employers.most_common(cfg.analysis.top_n_employers)
    top3 = sum(c for _, c in employers.most_common(3))
    dated = [(p.id, max(0, (now - _aware(p.created)).days)) for p in rel if p.created]
    ages = [a for _, a in dated]
    fresh = sum(a <= cfg.analysis.fresh_days for a in ages)
    titles = Counter(p.title.strip() for p in rel if p.title.strip()).most_common(cfg.analysis.top_n_titles)
    return {
        "n_relevant": len(rel),
        "all_ids": [p.id for p in rel],
        "n_with_company": n_with_company,
        "company_ids": [p.id for p in rel if p.company],   # employer claims ka denominator
        "n_employers": len(employers),
        "postings_per_employer": round(n_with_company / len(employers), 1) if employers else 0.0,
        "top_employers": [{"name": n, "count": c} for n, c in top],
        "top3_share_pct": pct(top3, n_with_company),
        "fresh_days": cfg.analysis.fresh_days,
        "n_with_date": len(ages),
        "dated_ids": [i for i, _ in dated],
        "n_fresh": fresh,
        "fresh_pct": pct(fresh, len(ages)),
        "median_age_days": statistics.median(ages) if ages else None,
        "top_titles": [{"title": t, "count": c} for t, c in titles],
    }


def _mid(p: Posting) -> Optional[float]:
    vals = [v for v in (p.salary_min, p.salary_max) if v]
    return sum(vals) / len(vals) if vals else None


def _mad_filter(items: list[tuple[str, float]], thr: float) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    xs = [v for _, v in items]
    med = statistics.median(xs)
    mad = statistics.median(abs(x - med) for x in xs)
    if mad == 0:
        return items, []
    keep, out = [], []
    for pid, v in items:
        (out if 0.6745 * abs(v - med) / mad > thr else keep).append((pid, v))
    return keep, out


def salary_stats(rel: list[Posting], cfg: Settings, currency: str) -> dict[str, Any]:
    disclosed = [(p.id, _mid(p)) for p in rel if p.salary_disclosed]
    disclosed = [(i, v) for i, v in disclosed if v]
    n_disc = len(disclosed)
    out: dict[str, Any] = {
        "n_relevant": len(rel), "n_disclosed": n_disc, "disclosure_pct": pct(n_disc, len(rel)),
        "disclosed_ids": [i for i, _ in disclosed], "currency": currency, "period": "year",
        "n_used": n_disc, "outliers_flagged": 0, "median": None, "p25": None, "p75": None,
        "cv": None, "evidence_ids": [],
    }
    used = disclosed
    if n_disc >= cfg.salary.min_n_for_outliers:
        used, flagged = _mad_filter(disclosed, cfg.salary.outlier_mad_threshold)
        out["outliers_flagged"] = len(flagged)
        out["n_used"] = len(used)
    if len(used) >= cfg.salary.min_n_for_band:
        xs = [v for _, v in used]
        q1, _, q3 = statistics.quantiles(xs, n=4, method="inclusive")
        mean = statistics.fmean(xs)
        out.update(
            median=statistics.median(xs), p25=q1, p75=q3,
            cv=(statistics.pstdev(xs) / mean) if mean else None,
            evidence_ids=[i for i, _ in used],
        )
    return out


def skill_stats(rel: list[Posting], extractions: list[PostingExtraction], skill_map: dict[str, str], cfg: Settings) -> dict[str, Any]:
    ex = by_id(extractions, {p.id for p in rel})
    disp: dict[str, str] = {}
    per_posting: dict[str, set[str]] = {}
    for pid, e in ex.items():
        keys = set()
        for raw in e.skills:
            name = skill_map.get(raw, raw).strip()  # dropped skill ka naam "" hota hai
            if name:
                disp.setdefault(name.casefold(), name)
                keys.add(name.casefold())
        per_posting[pid] = keys
    with_skills = {pid: ks for pid, ks in per_posting.items() if ks}
    cnt = Counter(k for ks in with_skills.values() for k in ks)  # per posting ek hi baar
    floor = cfg.analysis.min_skill_postings
    ranked = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))   # ties naam se: har run me same order
    top = [(k, c) for k, c in ranked if c >= floor][: cfg.analysis.top_n_skills]
    return {
        "n_extracted": len(per_posting),
        "n_with_skills": len(with_skills),
        "with_skills_ids": list(with_skills),   # skill shares ka denominator
        "top": [{"skill": disp[k], "count": c, "pct": pct(c, len(with_skills))} for k, c in top],
    }


def seniority_stats(rel: list[Posting], extractions: list[PostingExtraction]) -> dict[str, Any]:
    ex = by_id(extractions, {p.id for p in rel})
    dist = Counter(e.seniority for e in ex.values())
    return {"n": len(ex), "distribution": dict(dist.most_common()), "ids": list(ex)}


# ---------- hiring outlook (rule-based; demand-side proxy) ----------
def outlook_decision(agg: dict[str, Any], cfg: Settings) -> dict[str, str]:
    """Label Python se: same data -> hamesha same label. Reason LLM likhta hai, par label nahi badal sakta."""
    d, o = agg["demand"], cfg.outlook
    n, e = d["n_relevant"], d["n_employers"]
    if n == 0:
        return {
            "label": "Competitive",
            "rule": "No relevant postings were found, so there is no demand signal; Competitive is a neutral default label.",
        }
    rule = (
        f"{n} relevant postings from {e} employers. Rule: at least {o.hard_min_postings} postings = Hard to fill; "
        f"at most {o.favourable_max_postings} postings from fewer than {o.competitive_min_employers} employers = Favourable; "
        f"anything else = Competitive"
    )
    if n >= o.hard_min_postings:
        label = "Hard to fill"
    elif n <= o.favourable_max_postings and e < o.competitive_min_employers:
        label = "Favourable"
    else:
        label = "Competitive"
    return {"label": label, "rule": rule}


# ---------- facts (har insight ka traceable base) ----------
def build_facts(agg: dict[str, Any], cfg: Settings) -> list[dict[str, Any]]:
    """Invariant: har fact me n == len(evidence_ids). must_include = wo naam jo insight text me rehne chahiye."""
    d, sal, sk, sen = agg["demand"], agg["salary"], agg["skills"], agg["seniority"]
    cur, n = agg["currency"], agg["demand"]["n_relevant"]
    facts: list[dict[str, Any]] = []

    def add(key: str, n_: int, conf: str, ids: list[str], display: str, must: Optional[list[str]] = None) -> None:
        facts.append({
            "key": key, "n": n_, "confidence": conf, "evidence_ids": ids,
            "display": display, "must_include": must or [],
        })

    add("demand_volume", n, confidence_for(n, cfg), d["all_ids"],
        f"{n} relevant postings from {d['n_employers']} named employers within the last {agg['window_days']} days")
    if n == 0:
        return facts

    if d["top_employers"]:
        top = ", ".join(f"{e['name']} ({e['count']})" for e in d["top_employers"])
        names = [e["name"] for e in d["top_employers"][: cfg.analysis.must_mention_employers]]
        add("top_employers", d["n_with_company"], confidence_for(d["n_with_company"], cfg), d["company_ids"],
            f"Top employers by postings: {top}; the top 3 employers account for {d['top3_share_pct']}% "
            f"of the {d['n_with_company']} postings that name an employer", names)

    if d["n_with_date"]:
        add("recency", d["n_with_date"], confidence_for(d["n_with_date"], cfg), d["dated_ids"],
            f"{d['n_fresh']} of {d['n_with_date']} dated postings ({d['fresh_pct']}%) were posted in the last "
            f"{d['fresh_days']} days; the median posting age is {d['median_age_days']} days")

    tail = ""
    if sal["n_disclosed"] == 0:
        tail = "; no salary band can be computed"
    elif sal["median"] is None:
        tail = "; too few for a reliable salary band"
    add("pay_transparency", n, confidence_for(n, cfg), d["all_ids"],
        f"{sal['n_disclosed']} of {n} relevant postings ({sal['disclosure_pct']}%) disclose real, non-estimated pay{tail}")

    if sal["median"] is not None:
        note = f"; {sal['outliers_flagged']} implausible value(s) excluded" if sal["outliers_flagged"] else ""
        add("salary_band", sal["n_used"], confidence_for(sal["n_used"], cfg, cv=sal["cv"]), sal["evidence_ids"],
            f"Median advertised annual salary is {money(sal['median'], cur)}; the middle 50% of postings pay "
            f"{money(sal['p25'], cur)} to {money(sal['p75'], cur)} ({sal['n_used']} postings with disclosed pay{note})")

    if sk["top"]:
        lst = ", ".join(f"{x['skill']} {x['pct']}% ({x['count']})" for x in sk["top"])
        names = [x["skill"] for x in sk["top"][: cfg.analysis.must_mention_skills]]
        add("top_skills", sk["n_with_skills"],
            confidence_for(sk["n_with_skills"], cfg, cap=cfg.confidence.skills_cap), sk["with_skills_ids"],
            f"{sk['n_with_skills']} of {n} relevant postings had extractable skills (descriptions are truncated, "
            f"so shares are lower bounds). Most requested skills, as a share of those postings: {lst}", names)

    if sen["n"]:
        mix = ", ".join(f"{k} {v}" for k, v in sen["distribution"].items())
        add("seniority_mix", sen["n"], confidence_for(sen["n"], cfg, cap=cfg.confidence.skills_cap), sen["ids"],
            f"Seniority judged from titles and text across {sen['n']} postings: {mix}")
    return facts


def build_aggregates(
    rel: list[Posting], extractions: list[PostingExtraction], skill_map: dict[str, str],
    currency: str, window_days: int, cfg: Settings, now: Optional[datetime] = None,
) -> dict[str, Any]:
    now = now or datetime.now(timezone.utc)
    agg: dict[str, Any] = {
        "currency": currency,
        "window_days": window_days,
        "demand": demand_stats(rel, cfg, now),
        "salary": salary_stats(rel, cfg, currency),
        "skills": skill_stats(rel, extractions, skill_map, cfg),
        "seniority": seniority_stats(rel, extractions),
    }
    agg["facts"] = build_facts(agg, cfg)
    agg["outlook"] = outlook_decision(agg, cfg)
    return agg


# ---------- prompt text + number guard ----------
def signals_text(agg: dict[str, Any]) -> str:
    d, s = agg["demand"], agg["salary"]
    return (
        f"- relevant postings: {d['n_relevant']}\n"
        f"- named employers: {d['n_employers']} (average {d['postings_per_employer']} postings each; "
        f"top 3 employers hold {d['top3_share_pct']}% of postings)\n"
        f"- postings with real pay disclosed: {s['disclosure_pct']}%\n"
        f"- posted in the last {d['fresh_days']} days: {d['fresh_pct']}%"
    )


def titles_text(agg: dict[str, Any]) -> str:
    return "\n".join(f"- {t['title']} ({t['count']} postings)" for t in agg["demand"]["top_titles"])


def _canon(num: str) -> str:
    """'25.0' aur '25' ko same number maanta hai; '1,100,000' ko '1100000'."""
    n = num.replace(",", "").rstrip(".")
    if "." in n:
        n = n.rstrip("0").rstrip(".")
    return n


def _nums(text: str) -> set[str]:
    return {_canon(m.group()) for m in _NUM.finditer(text)}


def ungrounded_numbers(text: str, blob: str) -> list[str]:
    """Text ke wo numbers jo computed facts me nahi hain."""
    return sorted(_nums(text) - _nums(blob))