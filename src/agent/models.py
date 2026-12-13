from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, model_validator

Conf = Literal["High", "Medium", "Low"]
Seniority = Literal["entry", "mid", "senior", "lead", "unspecified"]


class Posting(BaseModel):
    """Clean, normalized posting. Raw Adzuna JSON state me nahi jata."""
    id: str
    title: str
    company: Optional[str] = None
    location_area: list[str] = Field(default_factory=list)
    created: Optional[datetime] = None
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    salary_predicted: bool = False
    salary_disclosed: bool = False   # min/max present AND not predicted
    contract_time: Optional[str] = None
    category: Optional[str] = None
    snippet: str = ""                # Adzuna ~500 chars pe truncate karta hai
    url: Optional[str] = None

    @classmethod
    def from_adzuna(cls, raw: dict[str, Any]) -> "Posting":
        # salary_is_predicted string ("0"/"1") aata hai, bool() use karna galat hoga
        predicted = str(raw.get("salary_is_predicted", "0")) == "1"
        smin, smax = raw.get("salary_min"), raw.get("salary_max")
        created = None
        if raw.get("created"):
            try:
                created = datetime.fromisoformat(raw["created"].replace("Z", "+00:00"))
            except ValueError:
                created = None
        return cls(
            id=str(raw["id"]),
            title=raw.get("title", "").strip(),
            company=(raw.get("company") or {}).get("display_name"),
            location_area=(raw.get("location") or {}).get("area", []),
            created=created,
            salary_min=smin,
            salary_max=smax,
            salary_predicted=predicted,
            salary_disclosed=bool((smin or smax) and not predicted),
            contract_time=raw.get("contract_time"),
            category=(raw.get("category") or {}).get("label"),
            snippet=raw.get("description", ""),
            url=raw.get("redirect_url"),
        )


class ParsedRequest(BaseModel):
    role: str
    location: Optional[str] = None
    country: Optional[str] = Field(None, description="ISO-2 lowercase, e.g. 'in', 'us'")
    seniority: Optional[str] = None
    remote: Optional[Literal["remote", "onsite", "hybrid", "any"]] = None
    currency: Optional[str] = Field(None, description="ISO 4217, e.g. INR")


class ClarityResult(BaseModel):
    is_clear: bool
    reasoning: str
    questions: list[str] = Field(default_factory=list, max_length=3)

    @model_validator(mode="after")
    def _need_questions_if_unclear(self):
        if not self.is_clear and not self.questions:
            raise ValueError("Unclear request must include at least 1 question")
        return self


class PlanDraft(BaseModel):
    """LLM sirf ye decide karta hai; days/target config se aate hain."""
    title_variants: list[str] = Field(min_length=1)
    where: Optional[str] = None
    country: str
    rationale: str


class AnswerMerge(BaseModel):
    parsed: ParsedRequest
    assumptions: list[str] = Field(default_factory=list)


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(min_length=1)
    where: Optional[str] = None
    country: str
    max_days_old: int
    target_n: int


class RelevanceVerdict(BaseModel):
    relevant: list[int] = Field(
        default_factory=list,
        description="Numbers (as listed) of the postings that are relevant",
    )


class BroadenDecision(BaseModel):
    add_title_variants: list[str] = Field(default_factory=list)
    max_days_old: Optional[int] = None
    where: Optional[str] = Field(None, description="Strictly larger region containing the current location")
    rationale: str


# ---------- analysis ----------
class PostingSkills(BaseModel):
    no: int = Field(description="Posting number as listed")
    skills: list[str] = Field(default_factory=list)
    seniority: Seniority = "unspecified"


class BatchExtraction(BaseModel):
    items: list[PostingSkills] = Field(default_factory=list)


class PostingExtraction(BaseModel):
    """Ek posting ka extraction record (state me jata hai)."""
    posting_id: str
    skills: list[str] = Field(default_factory=list)
    seniority: str = "unspecified"


class SkillDecision(BaseModel):
    raw: str = Field(description="The listed skill string, copied exactly")
    name: str = Field(description="Proper display form; aliases of one skill share the identical name")
    drop: bool = False


class SkillDecisions(BaseModel):
    items: list[SkillDecision] = Field(default_factory=list)


# ---------- brief ----------
class InsightText(BaseModel):
    fact_key: str
    finding: str


class BriefDraft(BaseModel):
    """LLM ka output: sirf prose. Numbers, confidence aur outlook label Python se aate hain."""
    summary: str
    insights: list[InsightText] = Field(default_factory=list)
    job_title: str
    outlook_reason: str


class SalaryBand(BaseModel):
    low: float
    high: float
    median: float
    currency: str
    period: str
    n: int
    confidence: Conf


class Insight(BaseModel):
    topic: str
    finding: str
    confidence: Conf
    n_postings: int
    evidence_posting_ids: list[str] = Field(default_factory=list)


class Recommendations(BaseModel):
    job_title: str
    salary_band: Optional[SalaryBand] = None
    top_skills: list[str] = Field(default_factory=list)
    skills_confidence: Optional[Conf] = None
    skills_n: int = 0


class HiringOutlook(BaseModel):
    label: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str
    confidence: Conf = "Medium"


class RunNotes(BaseModel):
    questions_answers: dict[str, str] = Field(default_factory=dict)
    postings_fetched: int = 0
    postings_relevant: int = 0
    postings_analysed: int = 0
    notes: list[str] = Field(default_factory=list)


class Brief(BaseModel):
    role: str
    location: Optional[str] = None
    generated_on: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    stats: dict[str, Any] = Field(default_factory=dict)