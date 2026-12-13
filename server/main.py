from __future__ import annotations

import hmac
import logging
import os
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.agent.config import get_settings

from .runs import MANAGER, Busy, Conflict, RateLimited

logging.basicConfig(level=logging.INFO, format="%(message)s")
for _noisy in ("httpx", "httpcore", "groq", "uvicorn.access"):   # polling har 2s hoti hai
    logging.getLogger(_noisy).setLevel(logging.WARNING)

get_settings()  # fail-fast: env vars missing ho toh deploy turant fail dikhe

ACCESS_CODE = os.getenv("APP_ACCESS_CODE", "").strip()
WEB_DIR = Path(__file__).resolve().parents[1] / "web"

app = FastAPI(title="Talent Market Scout")


def require_code(x_access_code: str = Header(default="")) -> None:
    if ACCESS_CODE and not hmac.compare_digest(x_access_code.encode(), ACCESS_CODE.encode()):
        raise HTTPException(401, "Access code required or incorrect.")


def _ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    return fwd.split(",")[0].strip() or (request.client.host if request.client else "unknown")


class StartBody(BaseModel):
    request: str = Field(min_length=3, max_length=200)


class AnswerBody(BaseModel):
    answers: list[str] = Field(max_length=3)


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/config")
def public_config():
    return {"access_code_required": bool(ACCESS_CODE)}


@app.post("/api/runs", dependencies=[Depends(require_code)])
def start_run(body: StartBody, request: Request):
    try:
        run = MANAGER.start(body.request.strip(), _ip(request))
    except Busy as e:
        raise HTTPException(409, str(e))
    except RateLimited as e:
        raise HTTPException(429, str(e))
    return {"id": run.id}


@app.get("/api/runs/{run_id}", dependencies=[Depends(require_code)])
def get_run(run_id: str):
    run = MANAGER.get(run_id)
    if run is None:
        raise HTTPException(404, "Run not found. The server may have restarted; please start again.")
    return MANAGER.view(run)


@app.post("/api/runs/{run_id}/answers", dependencies=[Depends(require_code)])
def answer_run(run_id: str, body: AnswerBody):
    answers = [a.strip()[:300] for a in body.answers]
    try:
        MANAGER.answer(run_id, answers)
    except KeyError:
        raise HTTPException(404, "Run not found. The server may have restarted; please start again.")
    except (Conflict, Busy) as e:
        raise HTTPException(409, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"ok": True}


app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")   # sabse last: API routes pehle match hon