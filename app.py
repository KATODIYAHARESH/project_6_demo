"""FastAPI entry point.

* ``GET  /``                 -> serves the frontend (static/index.html)
* ``GET  /api/health``       -> readiness + model name
* ``POST /api/agent/run``    -> streams the agent's trace as newline-delimited JSON
"""
import json
import os
from pathlib import Path
from typing import Iterator

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent import model_name, resolve_llm_config, run_agent

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Chain of Thought - LangChain Agent", version="1.0.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class RunRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000, description="The user's question for the agent")


@app.get("/api/health")
def health(http_request: Request) -> dict:
    """Lets the frontend know whether the live agent is available."""
    oidc_token = http_request.headers.get("x-vercel-oidc-token")
    config = resolve_llm_config(oidc_token)
    return {
        "status": "ok",
        "ready": config is not None,
        "model": config["model"] if config else model_name(oidc_token),
    }


@app.post("/api/agent/run")
def run(request: RunRequest, http_request: Request) -> StreamingResponse:
    """Stream trace events (one JSON object per line) for a single agent run."""
    prompt = request.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="The prompt is empty.")
    oidc_token = http_request.headers.get("x-vercel-oidc-token")

    def event_stream() -> Iterator[str]:
        try:
            for event in run_agent(prompt, oidc_token=oidc_token):
                yield json.dumps(event, ensure_ascii=False) + "\n"
        except Exception as exc:  # defensive: never leave the client hanging without a message
            yield json.dumps(
                {"type": "error", "message": f"Unexpected server error ({type(exc).__name__}: {exc})"}
            ) + "\n"

    return StreamingResponse(
        event_stream(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
