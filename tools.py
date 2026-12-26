"""Tools for the LangChain agent.

Both tools follow the same contract:

* they do a job an LLM cannot do reliably on its own (exact arithmetic,
  live information from the web);
* every failure is caught and returned to the agent as a descriptive
  ``Error: ...`` string, so the agent can recover gracefully instead of
  the application crashing.
"""
import ast
import math
import operator
import re
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Any, List

from langchain_core.tools import tool

# ``ddgs`` is the maintained name of the duckduckgo-search package (renamed in
# 2025).  The old import path is still accepted, so either package works.
try:
    from ddgs import DDGS
except ImportError:  # pragma: no cover - depends on which package is installed
    try:
        from duckduckgo_search import DDGS  # type: ignore
    except ImportError:
        DDGS = None  # type: ignore

SEARCH_TIMEOUT_SECONDS = 20
MAX_SEARCH_RESULTS = 5
MAX_EXPONENT = 10_000


# ---------------------------------------------------------------------------
# Calculator tool (exact arithmetic, parsed with ``ast`` -- never ``eval()``)
# ---------------------------------------------------------------------------
_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCTIONS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "floor": math.floor,
    "ceil": math.ceil,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "min": min,
    "max": max,
    "pow": pow,
}
_CONSTANTS = {"pi": math.pi, "e": math.e}


def _clean_expression(raw: str) -> str:
    """Normalise the string a model might send into a pure arithmetic expression."""
    expr = raw.strip()
    expr = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", expr).strip()  # code fences
    if len(expr) >= 2 and expr[0] == expr[-1] and expr[0] in "\"'":
        expr = expr[1:-1].strip()
    for src, dst in (("−", "-"), ("×", "*"), ("÷", "/"), ("·", "*")):
        expr = expr.replace(src, dst)
    expr = re.sub(r"[$€£¥₹]", "", expr)  # currency symbols
    expr = re.sub(r"(?<=\d),(?=\d)", "", expr)  # thousands separators: 1,000,000
    expr = re.sub(
        r"^(what\s+is|what's|calculate|compute|evaluate|solve|result\s+of)\s*",
        "",
        expr,
        flags=re.IGNORECASE,
    )
    expr = expr.rstrip("=?").strip()
    match = re.match(r"^[A-Za-z_][A-Za-z0-9_]*\s*=(?!=)", expr)  # leading "x ="
    if match and expr[match.end():].strip():
        expr = expr[match.end():].strip()
    return re.sub(r"\s+", "", expr)


def _evaluate(node: ast.AST) -> Any:
    """Walk the parsed AST and compute a value. Anything unexpected raises ValueError."""
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise ValueError(f"unsupported literal {node.value!r} (only numbers are allowed)")
    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _BINARY_OPS:
            raise ValueError(f"operator '{op_type.__name__}' is not supported")
        left = _evaluate(node.left)
        right = _evaluate(node.right)
        if op_type is ast.Pow and abs(right) > MAX_EXPONENT:
            raise ValueError(f"exponent {right} is too large (maximum is {MAX_EXPONENT})")
        return _BINARY_OPS[op_type](left, right)
    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in _UNARY_OPS:
            raise ValueError(f"operator '{op_type.__name__}' is not supported")
        return _UNARY_OPS[op_type](_evaluate(node.operand))
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS:
            name = getattr(node.func, "id", "?")
            raise ValueError(
                f"unknown function '{name}'. Supported functions: {', '.join(sorted(_FUNCTIONS))}"
            )
        if node.keywords:
            raise ValueError("keyword arguments are not supported")
        return _FUNCTIONS[node.func.id](*[_evaluate(arg) for arg in node.args])
    if isinstance(node, ast.Name):
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        raise ValueError(f"unknown symbol '{node.id}'. Supported constants: {', '.join(_CONSTANTS)}")
    raise ValueError(f"unsupported syntax: {type(node).__name__}")


@tool
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression with exact arithmetic.

    Use this for ANY calculation, even a trivial one, including very large
    numbers, percentages, roots and unit conversions. Never do arithmetic in
    your head. Pass a pure arithmetic expression only: numbers, operators and
    supported functions -- no words, units or question marks.
    Supported: + - * / // % ** ( ) and the functions sqrt, abs, round, floor,
    ceil, log, log10, log2, exp, sin, cos, tan, min, max, pow; constants pi and e.
    Write percentages as fractions (17% -> 17/100).
    Examples: "(17 / 100) * 2500000", "987654321 * 123456789", "sqrt(144) + 2 ** 40".
    """
    raw = expression if isinstance(expression, str) else str(expression)
    try:
        expr = _clean_expression(raw)
        if not expr:
            return "Error: the expression is empty. Pass a mathematical expression such as '12 * (3 + 4)'."
        tree = ast.parse(expr, mode="eval")  # parsed into an AST, never eval()'d
        result = _evaluate(tree.body)
        if isinstance(result, float):
            if math.isnan(result) or math.isinf(result):
                return "Error: the result is not a finite number (a division by zero or an overflow occurred)."
            result = float(f"{result:.12g}")  # trim floating-point noise such as 0.30000000000000004
            if result.is_integer() and abs(result) < 1e15:
                result = int(result)
        return str(result)
    except ZeroDivisionError:
        return (
            "Error: division by zero. The expression divides (or takes modulo) by zero, "
            "so it has no defined result. Retry with a non-zero divisor."
        )
    except SyntaxError:
        return (
            f"Error: invalid mathematical syntax in {raw!r}. Send only numbers, operators and "
            "supported functions, for example '(2 + 3) * 4'."
        )
    except RecursionError:
        return "Error: the expression is nested too deeply to evaluate safely."
    except ValueError as exc:
        if "math domain error" in str(exc):
            return "Error: math domain error -- the function is undefined for that input (for example the square root of a negative number)."
        return f"Error: {exc}."
    except (TypeError, OverflowError, ArithmeticError) as exc:
        return f"Error: {type(exc).__name__}: {exc}."
    except Exception as exc:  # last resort -- the agent must never see a crash
        return f"Error: could not evaluate the expression ({type(exc).__name__}: {exc})."


# ---------------------------------------------------------------------------
# Web search tool (live results, no API key required)
# ---------------------------------------------------------------------------
def _fetch_results(query: str) -> List[dict]:
    with DDGS() as ddgs:
        try:
            return list(ddgs.text(query, max_results=MAX_SEARCH_RESULTS))
        except TypeError:  # very old library versions have no max_results argument
            return list(ddgs.text(query))[:MAX_SEARCH_RESULTS]


def _format_results(query: str, results: List[dict]) -> str:
    lines = []
    for index, item in enumerate(results, start=1):
        title = str(item.get("title") or "").strip()
        snippet = str(item.get("body") or item.get("snippet") or "").strip()
        url = str(item.get("href") or item.get("url") or "").strip()
        lines.append(f"{index}. {title}\n   {snippet}\n   Source: {url}")
    return f"Top {len(results)} web results for '{query}':\n" + "\n".join(lines)


@tool
def web_search(query: str) -> str:
    """Search the live web and return the top results (title, snippet and URL).

    Use this whenever the answer depends on current, recent or uncertain facts:
    news, prices, exchange rates, weather, sports results, statistics, dates of
    events, or anything that may have changed since your training data ended.
    Pass a short, specific search query (keywords rather than a full question).
    """
    clean = " ".join(str(query).split())
    if not clean:
        return "Error: the search query is empty. Pass a short list of keywords to search for."
    if DDGS is None:
        return "Error: web search is unavailable because no search package is installed (run: pip install ddgs)."
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        results = pool.submit(_fetch_results, clean).result(timeout=SEARCH_TIMEOUT_SECONDS)
    except FutureTimeout:
        return (
            f"Error: the web search timed out after {SEARCH_TIMEOUT_SECONDS} seconds. "
            "Try again with a shorter query."
        )
    except Exception as exc:  # rate limits, network errors, empty responses, ...
        return (
            f"Error: web search failed ({type(exc).__name__}: {exc}). "
            "The search service may be rate-limiting requests; try again shortly with a different query."
        )
    finally:
        pool.shutdown(wait=False)
    if not results:
        return f"Error: no results found for '{clean}'. Try a different or more specific query."
    return _format_results(clean, results)
