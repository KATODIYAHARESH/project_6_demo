# Chain of Thought — a LangChain agent with a visible reasoning trace

A small full-stack app. A **FastAPI** backend runs a **LangChain** tool-calling agent with two real tools — an exact
`calculator` and a live `web_search` — and a hand-written HTML / CSS / JS frontend shows the final answer together with
every intermediate step: which tool was chosen, why, the exact input passed to it and the raw output it returned.

## Requirements

- Python 3.10 or newer
- An OpenAI API key — or any OpenAI-compatible endpoint (Groq, Together, Ollama, vLLM …)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                 # then paste your key into .env
uvicorn app:app --reload
```

Open http://127.0.0.1:8000.

> `index.html` in the project root is a self-contained copy of the frontend for static previews. Without the backend it
> runs a clearly labelled **offline simulation** of the trace so the interface can be explored; the real agent is served
> by FastAPI at `/`.

## Project structure

| File | Purpose |
| --- | --- |
| `app.py` | FastAPI app: serves the UI, `GET /api/health`, `POST /api/agent/run` (streams the trace as NDJSON) |
| `agent.py` | Builds the LangChain agent (autonomous tool routing, multi-step loop) and turns its messages into trace events |
| `tools.py` | `calculator` (AST-based, no `eval()`) and `web_search` (DuckDuckGo via `ddgs`); every tool catches its own errors and returns a descriptive string |
| `static/index.html`, `static/styles.css`, `static/script.js` | The frontend |
| `requirements.txt`, `.env.example` | Dependencies and environment template |

## How the agent decides

- The system prompt in `agent.py` tells the model to answer directly for greetings and general knowledge, to call
  `calculator` for *any* arithmetic, to call `web_search` for anything current or uncertain, to chain tools in sequence
  when a question needs several steps, to explain each call before making it, and to never invent results after an error.
- The agent is built with `langchain.agents.create_agent` (LangChain ≥ 1.0) — a ReAct-style loop that keeps running until
  the model stops calling tools. On LangChain 0.3.x the code falls back to `AgentExecutor`.
- `agent.run_agent()` streams `run_started → tool_call → tool_result → … → answer → done` events, and the browser renders
  each step as it arrives.
- Web search uses the `ddgs` package — the maintained successor of `duckduckgo-search` (the same library, renamed in
  2025). The old `duckduckgo_search` import is supported as a fallback. No search API key is needed.

## Four test prompts

| # | Goal | Prompt | What you should see |
| --- | --- | --- | --- |
| 1 | Direct answer — no tool needed | `Hello! Explain the difference between weather and climate in two sentences.` | One trace card: **"Answered directly (no tools used)."** |
| 2 | Single tool call | `What is 98,765,432 × 43,210,987? Give the exact result.` | One `calculator` step with the expression as input and the exact result as output. |
| 3 | Multi-step reasoning (search, then calculate) | `Find the current USD to EUR exchange rate, then convert 2,500 US dollars to euros.` | A `web_search` step followed by one or more `calculator` steps; the "Multi-step" badge appears. |
| 4 | Tool failure | `Use the calculator to divide 123,456,789 by 0, then explain the result.` | The calculator returns a "division by zero" error string (peach card) and the agent explains the problem instead of crashing. Alternative: `Search the web for the exact number of leaves on the maple tree in my backyard.` |

## API

- `GET /api/health` → `{"status": "ok", "ready": <bool>, "model": "<model name>"}`
- `POST /api/agent/run` with `{"prompt": "..."}` → an NDJSON stream (one JSON object per line):
  - `run_started` — the model name
  - `tool_call` — `tool`, `input` (the exact arguments), `thought` (the model's one-line reason)
  - `tool_result` — `tool`, `output` (raw), `is_error`, `elapsed_ms`
  - `answer` — the final answer text; `error` — a clean error message if the run failed
  - `done` — `steps`, `tool_counts`, `direct_answer`, `elapsed_ms`
