from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]

REQUIRED_ENV = [
    "GROQ_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY",
    "MODEL_PLANNER", "MODEL_EXTRACTOR", "MODEL_FALLBACK",
]


class AdzunaCfg(BaseModel):
    base_url: str
    timeout_s: int = 20
    max_retries: int = 4
    supported_countries: list[str]
    currency_by_country: dict[str, str] = {}


class SearchCfg(BaseModel):
    results_per_page: int = 50
    max_pages: int = 6
    min_postings: int = 30
    max_broaden_retries: int = 2
    default_max_days_old: int = 30
    max_days_old_cap: int = 90
    initial_title_variants: int = 1
    max_title_variants: int = 3
    max_fetch_rounds: int = 3


class RelevanceCfg(BaseModel):
    batch_size: int = 20
    snippet_chars: int = 80
    model_role: str = "planner"
    title_match_min_words: int = 2
    max_concurrency: int = 1
    max_rounds: int = 3
    cooldown_s: int = 20
    llm_retries: int = 1
    max_unjudged_ratio: float = 0.5


class ClarifyCfg(BaseModel):
    max_rounds: int = 2


class AnalysisCfg(BaseModel):
    batch_size: int = 15
    max_concurrency: int = 2
    llm_retries: int = 2
    max_extract_rounds: int = 3
    snippet_chars: int = 500
    normalize_chunk: int = 50
    max_normalize_rounds: int = 3
    skill_fuzzy_threshold: int = 92
    max_skills_per_posting: int = 12
    max_skills_to_normalize: int = 120
    min_skill_postings: int = 2
    top_n_skills: int = 10
    top_n_employers: int = 5
    top_n_titles: int = 5
    must_mention_employers: int = 3
    must_mention_skills: int = 5
    max_listed_drops: int = 15
    fresh_days: int = 7


class OutlookCfg(BaseModel):
    hard_min_postings: int = 150
    favourable_max_postings: int = 15
    competitive_min_employers: int = 10


class SalaryCfg(BaseModel):
    outlier_mad_threshold: float = 3.5
    min_n_for_outliers: int = 8
    min_n_for_band: int = 3


class ConfidenceCfg(BaseModel):
    high_min_n: int = 30
    medium_min_n: int = 10
    high_max_cv: float = 0.35
    skills_cap: str = "Medium"
    outlook_cap: str = "Medium"


class LLMCfg(BaseModel):
    max_retries: int = 3
    temperature: float = 0
    structured_method: str = "json_schema"
    timeout_s: int = 45
    tpm_limits: dict[str, int] = {}
    default_tpm: int = 0
    tpm_safety: float = 0.8
    chars_per_token: float = 4.0
    completion_reserve_tokens: int = 600
    max_rate_limit_wait_s: int = 30


class Settings(BaseModel):
    adzuna: AdzunaCfg
    search: SearchCfg
    relevance: RelevanceCfg
    clarify: ClarifyCfg
    analysis: AnalysisCfg
    outlook: OutlookCfg
    salary: SalaryCfg
    confidence: ConfidenceCfg
    llm: LLMCfg
    # env
    groq_api_key: str
    adzuna_app_id: str
    adzuna_app_key: str
    model_planner: str
    model_extractor: str
    model_fallback: str


@lru_cache
def get_settings() -> Settings:
    load_dotenv(ROOT / ".env")
    missing = [k for k in REQUIRED_ENV if not os.getenv(k)]
    if missing:
        raise RuntimeError(f"Missing/empty env vars in .env: {', '.join(missing)}")
    with open(ROOT / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    return Settings(
        **cfg,
        groq_api_key=os.environ["GROQ_API_KEY"],
        adzuna_app_id=os.environ["ADZUNA_APP_ID"],
        adzuna_app_key=os.environ["ADZUNA_APP_KEY"],
        model_planner=os.environ["MODEL_PLANNER"],
        model_extractor=os.environ["MODEL_EXTRACTOR"],
        model_fallback=os.environ["MODEL_FALLBACK"],
    )