# Talent Market Scout Agent: write-up

## Architecture
A LangGraph `StateGraph` over a typed `AgentState`. Key fields: `parsed_request` (Pydantic), `clarifying_questions` / `user_answers` / `clarify_rounds`, `search_plan`, `retry_count`, `postings`, `relevance` (posting id to verdict; a missing id means unverified), `extractions` and `run_notes` (list reducers so parallel `Send` branches can append), `skill_map`, `aggregates`, `brief`.

Flow: intake, clarity check, optional pause, plan, fetch, relevance filter, optional broaden loop, parallel skill extraction, skill cleanup, aggregation, brief, render. The two routing decisions are conditional edges. "Enough postings?" is decided after relevance filtering, because Adzuna keyword search returns many off-role postings and raw counts would be misleading.

Core principle: the LLM reads text, Python does arithmetic. Medians, quartiles, outlier filtering (MAD), skill counts (once per posting) and employer shares are computed in Python, so each insight carries `evidence_posting_ids` and `n_postings` equals the evidence count (tested). Prose written by the model is checked: figures not present in the computed facts, or missing employer or skill names, cause the computed sentence to be used instead. Confidence tags come from n and coefficient of variation (High: 30+ postings and CV <= 0.35; Medium: 10+; thresholds in `config.yaml`); skills are capped at Medium because snippets are truncated. The hiring outlook label comes from a configured rule; the model only writes the reason.

The jobs API is a `@tool` bound to the model. In testing the model invented a 7-day window and skipped a planned title, so the graph overrides country, location and dates from the plan and fetches skipped titles itself. Structured output retries, then uses a fallback model; a token pacer handles Groq's free-tier limit (8,000 tokens per minute).

## Human-in-the-loop
After `clarity_check` decides that an answer would change which postings are fetched, `ask_user` calls `interrupt({"questions": [...]})`. The run resumes on the same `thread_id` with `Command(resume=answers)` (`MemorySaver`). `apply_answers` merges the answers and control returns to `clarity_check`. The loop is bounded (`clarify.max_rounds`, one follow-up); after that, vague answers become recorded assumptions in the run notes. Clear requests skip the pause entirely.

## Failure modes
- **Truncated descriptions:** Adzuna returns about 500 characters, so in our Bangalore run only 20 of 54 postings had extractable skills. Skill shares are lower bounds and I did not scrape full pages.
- **Thin salary data:** about 10% of postings disclose real pay, and Adzuna's estimated salaries are excluded. Bands rest on about 5 postings and are tagged Low. US data is mostly estimated. Hourly or monthly pay is not detected explicitly, only filtered as outliers.
- **Relevance is judged by an LLM** on title and category. Exact title matches are accepted without the model, but borderline roles (for example Business Analyst) are dropped, and the model-judged part varies between runs.
- **Skill cleanup is subjective.** Dropped terms are listed in the run notes, but it can drop a legitimate domain skill.
- **The outlook is a demand-side proxy.** The data has no candidate-supply information, and the thresholds (150, 15 and 10) are heuristics, not calibrated.
- **Speed:** a run takes 2-4 minutes because the free tier's token limit, not compute, is the bottleneck.
- **Not implemented:** currency conversion (the requested currency is noted but figures stay in the market currency), markets beyond Adzuna's eight, and dedupe is by title, company and city, so distinct openings can merge. The broaden loop is mostly tested with mocks, not live.

## What's next
- Second pause so the user approves or edits the search plan; a small UI that handles pauses.
- LangGraph Store for remembered preferences such as currency, plus FX conversion.
- A labelled set of postings to measure relevance precision and recall.
- Spread load over more model buckets, or a paid tier, to cut run time.
- Licensed full job descriptions for better skill coverage; calibrate the outlook once supply data is available.