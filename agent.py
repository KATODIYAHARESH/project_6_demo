"""LangChain agent with autonomous tool routing and a visible step trace.

The agent is a tool-calling ReAct loop built with ``create_agent`` (LangChain
>= 1.0; falls back to ``AgentExecutor`` on LangChain 0.3.x).  The model decides
on its own whether to answer directly or call ``calculator`` / ``web_search``,
and may chain as many tool calls as it needs.

``run_agent`` is a generator that yields plain dictionaries (one per event) so
the web layer can stream them straight to the browser:

    run_started -> tool_call -> tool_result -> ... -> answer -> done
"""
import json
import os
import time
from collections import Counter
from datetime import date
from typing import Dict, Iterator, List, Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from tools import calculator, web_search

TOOLS = [calculator, web_search]
DEFAULT_MODEL = "gpt-4o-mini"
RECURSION_LIMIT = 30  # each agent iteration uses two graph steps (model + tools)

try:
    from langchain.agents import create_agent  # LangChain >= 1.0

    _HAS_CREATE_AGENT = True
except ImportError:  # LangChain 0.3.x
    _HAS_CREATE_AGENT = False

SYSTEM_PROMPT = f"""You are a careful, concise research assistant with access to two tools.
Today's date is {date.today():%Y-%m-%d}.

Decide on your own how to answer each request:
1. Answer directly, with no tools, for greetings, general knowledge, explanations, writing, and anything you already know with confidence.
2. Call `calculator` for every arithmetic operation, even trivial ones. Never calculate in your head. Pass only a pure arithmetic expression (numbers, operators and supported functions) -- no words, units or question marks.
3. Call `web_search` for anything current, recent, time-sensitive or uncertain: news, prices, exchange rates, weather, sports results, statistics, or events after your training data. Pass short keywords.
4. Many questions need several steps. Break them down and call tools in sequence as often as needed -- for example search for a current figure, then pass it to the calculator. You may call the same tool more than once.
5. Before each tool call, write one short sentence explaining why you are calling it.
6. If a tool returns an error, do not give up. Explain what went wrong in plain language and retry with corrected input when that is possible. Never invent a result.
7. When you have used web search, cite the source URLs you relied on. Finish with a clear final answer."""


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------
def model_name() -> str:
    return os.getenv("OPENAI_MODEL", DEFAULT_MODEL)


def build_model():
    """Return the chat model, or None when no API key is configured."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model_name(),
        api_key=api_key,
        base_url=os.getenv("OPENAI_BASE_URL") or None,  # any OpenAI-compatible endpoint
        timeout=90,
        max_retries=1,
    )


def _build_legacy_agent(model):
    """LangChain 0.3.x fallback: tool-calling agent inside an AgentExecutor."""
    from langchain.agents import AgentExecutor, create_tool_calling_agent
    from langchain_core.prompts import ChatPromptTemplate

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "{input}"),
            ("placeholder", "{agent_scratchpad}"),
        ]
    )
    return AgentExecutor(
        agent=create_tool_calling_agent(model, TOOLS, prompt),
        tools=TOOLS,
        verbose=False,
        return_intermediate_steps=True,
        max_iterations=10,
        handle_parsing_errors=True,
    )


def build_agent():
    """Return a runnable agent, or None when the model is not configured."""
    model = build_model()
    if model is None:
        return None
    if _HAS_CREATE_AGENT:
        return create_agent(model, TOOLS, system_prompt=SYSTEM_PROMPT)
    return _build_legacy_agent(model)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _text(content) -> str:
    """Flatten str / list-of-blocks message content into plain text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") == "text":
                parts.append(str(part.get("text", "")))
        return "\n".join(p for p in parts if p).strip()
    return "" if content is None else str(content).strip()


def _stringify(value) -> str:
    """Render tool arguments exactly as the model passed them."""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except Exception:  # pragma: no cover
        return str(value)


def _events_for_message(message: BaseMessage, pending: Dict[str, dict], tools_used: List[str]) -> List[dict]:
    """Translate one LangChain message into zero or more trace events."""
    events: List[dict] = []
    if isinstance(message, AIMessage):
        calls = [c for c in (getattr(message, "tool_calls", None) or []) if isinstance(c, dict)]
        thought = _text(message.content)
        for index, call in enumerate(calls):
            call_id = str(call.get("id") or f"call_{len(pending) + 1}")
            name = str(call.get("name") or "unknown_tool")
            pending[call_id] = {"tool": name, "started": time.perf_counter()}
            tools_used.append(name)
            events.append(
                {
                    "type": "tool_call",
                    "id": call_id,
                    "tool": name,
                    "input": _stringify(call.get("args", {})),
                    "thought": thought if index == 0 else "",
                }
            )
        if not calls:
            text = _text(message.content)
            if text:
                events.append({"type": "answer", "content": text})
    elif isinstance(message, ToolMessage):
        info = pending.pop(message.tool_call_id, {})
        output = _text(message.content)
        is_error = output.startswith("Error") or getattr(message, "status", None) == "error"
        elapsed = None
        if info.get("started") is not None:
            elapsed = int((time.perf_counter() - info["started"]) * 1000)
        events.append(
            {
                "type": "tool_result",
                "id": message.tool_call_id,
                "tool": getattr(message, "name", None) or info.get("tool", "unknown_tool"),
                "output": output or "(the tool returned an empty string)",
                "is_error": bool(is_error),
                "elapsed_ms": elapsed,
            }
        )
    return events


def _done_event(tools_used: List[str], started: float, failed: bool) -> dict:
    return {
        "type": "done",
        "steps": len(tools_used),
        "tools_used": tools_used,
        "tool_counts": dict(Counter(tools_used)),
        "direct_answer": not tools_used and not failed,
        "elapsed_ms": int((time.perf_counter() - started) * 1000),
        "model": model_name(),
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def run_agent(prompt: str) -> Iterator[dict]:
    """Run the agent on ``prompt`` and yield trace events as dictionaries."""
    started = time.perf_counter()
    agent = build_agent()
    if agent is None:
        yield {
            "type": "error",
            "message": "OPENAI_API_KEY is not set. Copy .env.example to .env, add your key and restart the server.",
        }
        yield _done_event([], started, failed=True)
        return

    yield {"type": "run_started", "model": model_name(), "prompt": prompt}

    tools_used: List[str] = []
    pending: Dict[str, dict] = {}
    answer: Optional[str] = None
    error: Optional[str] = None

    try:
        if _HAS_CREATE_AGENT:
            stream = agent.stream(
                {"messages": [HumanMessage(content=prompt)]},
                config={"recursion_limit": RECURSION_LIMIT},
                stream_mode="updates",
            )
            for update in stream:
                if not isinstance(update, dict):
                    continue
                for payload in update.values():
                    messages = payload.get("messages", []) if isinstance(payload, dict) else []
                    for message in messages or []:
                        for event in _events_for_message(message, pending, tools_used):
                            if event["type"] == "answer":
                                answer = event["content"]
                            else:
                                yield event
        else:  # LangChain 0.3.x: AgentExecutor returns the steps after the run
            result = agent.invoke({"input": prompt})
            for index, (action, observation) in enumerate(result.get("intermediate_steps", []), start=1):
                call_id = f"call_{index}"
                tools_used.append(action.tool)
                yield {
                    "type": "tool_call",
                    "id": call_id,
                    "tool": action.tool,
                    "input": _stringify(action.tool_input),
                    "thought": _text(getattr(action, "log", "")),
                }
                output = _text(observation)
                yield {
                    "type": "tool_result",
                    "id": call_id,
                    "tool": action.tool,
                    "output": output,
                    "is_error": output.startswith("Error"),
                    "elapsed_ms": None,
                }
            answer = _text(result.get("output")) or None
    except Exception as exc:  # API errors, recursion limit, provider issues, ...
        error = f"{type(exc).__name__}: {exc}"

    if answer is None and error is None:
        error = "The agent stopped before producing a final answer."
    if error:
        yield {"type": "error", "message": error}
    if answer:
        yield {"type": "answer", "content": answer}
    yield _done_event(tools_used, started, failed=error is not None)
