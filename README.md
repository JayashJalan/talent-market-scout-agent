# Talent Market Scout Agent

A human-in-the-loop AI agent (LangGraph + LangChain) that turns a hiring request such as "Data Analyst, Bangalore" into an evidence-backed talent market brief: how many jobs are open, what they pay, which skills employers ask for, and how hard the role is to hire.

Every number in the brief is computed in Python from real job postings (Adzuna API) and traces back to posting ids. The LLM only reads text (relevance, skills) and writes prose.

## How it works

```mermaid
flowchart TD
    START([request]) --> intake --> clarity_check
    clarity_check -->|ambiguous| ask_user["ask_user (interrupt)"]
    ask_user -->|Command resume| apply_answers --> clarity_check
    clarity_check -->|clear| plan_search --> fetch_postings
    fetch_postings --> relevance_filter
    relevance_filter -->|too few relevant, retries left| broaden_search --> fetch_postings
    relevance_filter -->|enough, or retries used| search_summary
    search_summary -->|Send, one per batch| extract_batch --> normalize_skills --> aggregate --> write_brief --> render --> END([brief JSON + Markdown])
```

- **Typed state and routing:** `StateGraph` over a typed `AgentState`; two conditional edges (clarify or skip, enough postings or broaden).
- **Human-in-the-loop:** `interrupt()` pauses for 1-3 questions, `Command(resume=...)` resumes on the same thread (`MemorySaver`).
- **Tool calling:** the Adzuna API is a LangChain `@tool` bound to the model. The graph enforces the search plan's country, location and date window, and fetches any planned title the model skips.
- **Structured output:** Pydantic models everywhere, with retries and a fallback model on malformed output.
- **Parallel analysis:** `Send` fans out skill extraction over batches.
- **Grounding:** every insight carries `evidence_posting_ids`; figures in generated prose are checked against the computed facts and replaced if they do not match.
- **Rate limits:** a token pacer keeps calls inside Groq's per-minute limits and learns the limit from 429 responses.
- **No hardcoding:** thresholds, batch sizes, retry limits and model names live in `config.yaml` and `.env`.

## Setup

```bash
git clone https://github.com/JayashJalan/talent-market-scout-agent.git
cd talent-market-scout-agent
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env
```

Fill in `.env`:
- `ADZUNA_APP_ID` and `ADZUNA_APP_KEY`: free key from https://developer.adzuna.com
- `GROQ_API_KEY`: https://console.groq.com/keys
- `MODEL_*`: Groq model ids. Models change over time; `python -m scripts.check_models` lists the models your key can use and tests structured output on the three you configured.

## Run

```bash
python -m scripts.run_cli "Data Analyst, Bangalore" --save samples/my-run
python -m scripts.run_cli "Engineer, Texas"
```

An ambiguous request ("Engineer, Texas") pauses and asks questions in the terminal. `--save` writes `brief.json`, `brief.md` and `questions.json`. A full run takes about 2-4 minutes on Groq's free tier because of its tokens-per-minute limit.

## Tests

```bash
python -m pytest -q
```

45 tests, no API keys or network needed (LLM and API calls are mocked).

## Samples

- `samples/clear-data-analyst-bangalore/`: clear request, goes straight through.
- `samples/ambiguous-engineer-texas/`: triggers the clarifying pause; the questions and answers are in `questions.json` and in the run notes.

## Layout

```
config.yaml          all thresholds, limits and batch sizes
src/agent/
  graph.py           StateGraph, routing, Send fan-out
  state.py           typed AgentState
  nodes.py           intake, clarification, planning, fetch, relevance, broaden
  analysis_nodes.py  extraction, skill cleanup, aggregation, brief
  aggregate.py       all statistics and facts (pure Python)
  tools.py           Adzuna @tool with retry, pagination, dedupe
  llm.py             structured output, fallback model, token pacer
  models.py          Pydantic schemas
scripts/             CLI runner and model checks
tests/               unit and graph tests
```

## Known limitations

See `WRITEUP.md`. In short: Adzuna snippets are truncated (skills coverage is partial), few postings disclose pay (salary bands are often Low confidence), the hiring outlook is a demand-side proxy with heuristic thresholds, and currency conversion is not implemented.
## Web app

```bash
python -m uvicorn server.main:app --port 8000
```

Open http://localhost:8000. FastAPI serves both the JSON API (`/api/*`, docs at `/docs`) and the static UI (`web/`).

**Deploy (Render, free):** New → Blueprint → select this repo (`render.yaml`) → set `GROQ_API_KEY`, `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` and `APP_ACCESS_CODE`. One worker (the checkpointer is in-memory) and one active run at a time (shared LLM quota). A free instance sleeps after idle and takes about a minute to wake.
