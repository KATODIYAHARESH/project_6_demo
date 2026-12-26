/* Chain of Thought — frontend logic.
 *
 * The page talks to the FastAPI backend: POST /api/agent/run streams the
 * agent's trace as newline-delimited JSON (tool_call -> tool_result -> ... ->
 * answer -> done).  When the backend is not reachable (for example when the
 * page is opened on its own) it falls back to a clearly labelled offline
 * simulation so the interface can still be explored. */
(() => {
  "use strict";

  const API_BASE = "";
  const $ = (selector, root = document) => root.querySelector(selector);

  const els = {
    banner: $("#banner"),
    statusDot: $("#status-dot"),
    statusText: $("#status-text"),
    modelBadge: $("#model-badge"),
    form: $("#prompt-form"),
    prompt: $("#prompt"),
    runBtn: $("#run-btn"),
    stopBtn: $("#stop-btn"),
    examples: $("#examples"),
    answerBody: $("#answer-body"),
    answerMeta: $("#answer-meta"),
    traceList: $("#trace-list"),
    traceEmpty: $("#trace-empty"),
    traceMeta: $("#trace-meta"),
    multiBadge: $("#multi-badge"),
    thinking: $("#thinking"),
    thinkingText: $("#thinking-text"),
    progress: $("#progress"),
  };

  const state = {
    connected: false,
    ready: false,
    model: "",
    demo: false,
    running: false,
    cancelRequested: false,
    controller: null,
    startedAt: 0,
    steps: 0,
    toolCounts: {},
    errors: 0,
  };

  const EXAMPLES = [
    { label: "Direct answer", tag: "No tool", tone: "ink", text: "Explain the difference between weather and climate in two sentences." },
    { label: "Large arithmetic", tag: "Calculator", tone: "blue", text: "What is 98,765,432 × 43,210,987? Give the exact result." },
    { label: "Search, then calculate", tag: "Multi-step", tone: "peach", text: "Find the current USD to EUR exchange rate, then convert 2,500 US dollars to euros." },
    { label: "Divide by zero", tag: "Tool failure", tone: "peach", text: "Use the calculator to divide 123,456,789 by 0, then explain the result." },
  ];

  const DEFAULT_WHY = {
    calculator: "The request needs exact arithmetic, so the agent hands the numbers to the calculator instead of estimating.",
    web_search: "The answer depends on current information, so the agent looks it up on the live web.",
  };

  const esc = (value) =>
    String(value ?? "").replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const seconds = (ms) => `${(ms / 1000).toFixed(1)} s`;
  const plural = (count, word) => `${count} ${word}${count === 1 ? "" : "s"}`;

  /* ------------------------------------------------------------------ */
  /* Backend status                                                      */
  /* ------------------------------------------------------------------ */
  function setStatus(mode) {
    const presets = {
      checking: { dot: "dot--checking", text: "Checking backend…", badge: "" },
      live: { dot: "dot--live", text: "Live agent connected", badge: state.model },
      nokey: { dot: "dot--warn", text: "Backend running · API key missing", badge: state.model },
      offline: { dot: "dot--warn", text: "Offline demo · backend not connected", badge: "simulated" },
    };
    const preset = presets[mode] || presets.offline;
    els.statusDot.className = `dot ${preset.dot}`;
    els.statusText.textContent = preset.text;
    els.modelBadge.textContent = preset.badge;
    els.modelBadge.classList.toggle("hidden", !preset.badge);

    const banners = {
      nokey: "<b>API key missing.</b> The backend is running, but <code>OPENAI_API_KEY</code> is not set. Copy <code>.env.example</code> to <code>.env</code>, add your key and restart the server.",
      offline: "<b>Offline demo.</b> The FastAPI backend is not connected, so prompts are answered with a <em>simulated</em> trace that shows how the interface works. To run the real LangChain agent: <code>pip install -r requirements.txt</code>, add <code>OPENAI_API_KEY</code> to <code>.env</code>, then run <code>uvicorn app:app --reload</code>.",
    };
    els.banner.innerHTML = banners[mode] || "";
    els.banner.classList.toggle("hidden", !banners[mode]);
  }

  async function checkBackend() {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 3500);
    try {
      const response = await fetch(`${API_BASE}/api/health`, { signal: controller.signal, cache: "no-store" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      state.connected = true;
      state.ready = Boolean(data.ready);
      state.model = data.model || "gpt-4o-mini";
      setStatus(state.ready ? "live" : "nokey");
    } catch (err) {
      if (err && err.name === "AbortError") throw err;
      state.connected = false;
      setStatus("offline");
    } finally {
      clearTimeout(timer);
    }
  }

  /* ------------------------------------------------------------------ */
  /* Prompt bar                                                          */
  /* ------------------------------------------------------------------ */
  function renderExamples() {
    const label = document.createElement("span");
    label.className = "examples__label";
    label.textContent = "Try a test prompt";
    els.examples.appendChild(label);
    EXAMPLES.forEach((example) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "chip";
      button.title = example.text;
      button.innerHTML = `<span>${esc(example.label)}</span><span class="chip__tag chip__tag--${example.tone}">${esc(example.tag)}</span>`;
      button.addEventListener("click", () => {
        els.prompt.value = example.text;
        resizePrompt();
        els.form.requestSubmit();
      });
      els.examples.appendChild(button);
    });
  }

  function resizePrompt() {
    els.prompt.style.height = "auto";
    els.prompt.style.height = `${Math.min(els.prompt.scrollHeight, 200)}px`;
  }

  /* ------------------------------------------------------------------ */
  /* Run lifecycle                                                       */
  /* ------------------------------------------------------------------ */
  async function runPrompt(prompt) {
    if (state.running) return;
    prompt = prompt.trim();
    if (!prompt) return;
    state.running = true;
    state.cancelRequested = false;
    state.controller = new AbortController();
    state.startedAt = performance.now();
    state.steps = 0;
    state.toolCounts = {};
    state.errors = 0;
    state.runError = false;
    state.demo = !state.connected;

    setRunningUI(true);
    resetOutputs();
    try {
      if (state.connected) await streamRun(prompt);
      else await simulateRun(prompt);
    } catch (err) {
      if (err && err.cancelled) {
        showError("Run stopped", "The run was cancelled before the agent finished. The steps above are what it had completed so far.");
      } else {
        showError("Something went wrong", (err && err.message) || String(err));
      }
    } finally {
      setRunningUI(false);
      state.running = false;
      state.controller = null;
    }
  }

  function setRunningUI(on) {
    els.runBtn.classList.toggle("hidden", on);
    els.stopBtn.classList.toggle("hidden", !on);
    els.progress.classList.toggle("progress--on", on);
    els.examples.querySelectorAll("button").forEach((button) => { button.disabled = on; });
    if (on) setThinking("Agent is thinking");
    else hideThinking();
  }

  function resetOutputs() {
    els.answerBody.className = "answer-body answer-body--empty";
    els.answerBody.innerHTML = "<p>Waiting for the agent…</p>";
    els.answerMeta.textContent = state.demo ? "Simulated run…" : `Running on ${state.model}…`;
    els.traceList.innerHTML = "";
    els.traceEmpty.classList.add("hidden");
    els.multiBadge.classList.add("hidden");
    els.traceMeta.textContent = "";
  }

  function setThinking(text) {
    els.thinkingText.textContent = text;
    els.thinking.classList.remove("hidden");
  }

  function hideThinking() {
    els.thinking.classList.add("hidden");
  }

  function handleEvent(event) {
    switch (event.type) {
      case "run_started":
        if (event.model) {
          state.model = event.model;
          els.answerMeta.textContent = `Running on ${event.model}…`;
        }
        break;
      case "tool_call":
        addToolStep(event);
        break;
      case "tool_result":
        completeToolStep(event);
        break;
      case "answer":
        if (event.content) renderAnswer(event.content);
        break;
      case "error":
        showError("The agent ran into a problem", event.message);
        break;
      case "done":
        finish(event);
        break;
      default:
        break;
    }
  }

  /* ------------------------------------------------------------------ */
  /* Trace rendering                                                     */
  /* ------------------------------------------------------------------ */
  function addToolStep(event) {
    state.steps += 1;
    state.toolCounts[event.tool] = (state.toolCounts[event.tool] || 0) + 1;
    els.traceEmpty.classList.add("hidden");
    hideThinking();
    const why = event.thought && event.thought.trim()
      ? event.thought.trim()
      : DEFAULT_WHY[event.tool] || `The agent selected “${event.tool}” because the task needs something it cannot produce reliably on its own.`;
    const item = document.createElement("li");
    item.className = "step step--running";
    item.dataset.id = event.id;
    item.innerHTML = `
      <div class="step__rail"><span class="step__num">${state.steps}</span></div>
      <div class="step__card">
        <div class="step__head">
          <span class="tag tag--blue" data-role="tag">Tool call</span>
          <code class="step__tool">${esc(event.tool)}</code>
          <span class="step__status" data-role="status">Running</span>
        </div>
        <p class="step__why"><span class="step__label step__label--inline">Why</span>${esc(why)}</p>
        <div class="step__field"><span class="step__label">Input</span><pre class="step__code">${esc(event.input)}</pre></div>
        <div class="step__field" data-role="output-wrap" hidden>
          <span class="step__label" data-role="output-label">Output</span>
          <pre class="step__code step__code--output" data-role="output"></pre>
        </div>
      </div>`;
    els.traceList.appendChild(item);
    updateTraceMeta();
  }

  function completeToolStep(event) {
    let item = els.traceList.querySelector(`.step[data-id="${CSS.escape(String(event.id))}"]`);
    if (!item) {
      addToolStep({ id: event.id, tool: event.tool, input: "(the input was not captured)", thought: "" });
      item = els.traceList.lastElementChild;
    }
    item.classList.remove("step--running");
    item.classList.add(event.is_error ? "step--error" : "step--done");
    const tag = $('[data-role="tag"]', item);
    tag.textContent = event.is_error ? "Tool error" : "Tool result";
    tag.className = `tag ${event.is_error ? "tag--peach" : "tag--blue"}`;
    const status = $('[data-role="status"]', item);
    status.textContent = event.is_error
      ? "Returned an error"
      : `Done${event.elapsed_ms != null ? ` in ${(event.elapsed_ms / 1000).toFixed(2)} s` : ""}`;
    $('[data-role="output-wrap"]', item).hidden = false;
    $('[data-role="output-label"]', item).textContent = event.is_error ? "Output (error handed back to the agent)" : "Output";
    $('[data-role="output"]', item).textContent = event.output;
    if (event.is_error) state.errors += 1;
    setThinking("Agent is reviewing the result");
    updateTraceMeta();
  }

  function addDirectStep() {
    els.traceEmpty.classList.add("hidden");
    const item = document.createElement("li");
    item.className = "step step--direct";
    item.innerHTML = `
      <div class="step__rail"><span class="step__num">1</span></div>
      <div class="step__card">
        <div class="step__head"><span class="tag tag--ink">Direct answer</span><span class="step__status">No tool invoked</span></div>
        <p>Answered directly (no tools used).</p>
        <p>The agent judged this to be a greeting, general knowledge or an explanation it already knows well, so neither the calculator nor the web search was needed.</p>
      </div>`;
    els.traceList.appendChild(item);
  }

  function updateTraceMeta() {
    const parts = Object.entries(state.toolCounts).map(([tool, count]) => `${tool}${count > 1 ? ` ×${count}` : ""}`);
    els.traceMeta.textContent = parts.length ? `${plural(state.steps, "tool call")} · ${parts.join(" · ")}` : "";
    els.multiBadge.classList.toggle("hidden", state.steps < 2);
  }

  function finish(event) {
    hideThinking();
    state.steps = event.steps != null ? event.steps : state.steps;
    state.toolCounts = event.tool_counts || state.toolCounts;
    if (event.direct_answer && state.errors === 0) addDirectStep();
    updateTraceMeta();
    if (event.direct_answer) els.traceMeta.textContent = "0 tool calls";
    if (state.steps === 0 && !event.direct_answer) els.traceEmpty.classList.remove("hidden");
    if (!state.runError) {
      els.answerMeta.textContent = `${seconds(event.elapsed_ms != null ? event.elapsed_ms : performance.now() - state.startedAt)} · ${event.model || state.model}${state.demo ? " · simulated" : ""}`;
    }
    if (els.answerBody.classList.contains("answer-body--empty") && state.errors === 0) {
      els.answerBody.className = "answer-body";
      els.answerBody.innerHTML = "<p><em>No final answer was produced.</em></p>";
    }
  }

  /* ------------------------------------------------------------------ */
  /* Final answer rendering (small markdown subset, no dependencies)     */
  /* ------------------------------------------------------------------ */
  function inline(text) {
    return esc(text)
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|[\s(])_([^_]+)_(?=$|[\s).,;:!?])/g, "$1<em>$2</em>")
      .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
  }

  function formatAnswer(text) {
    const blocks = [];
    let list = null;
    const flush = () => {
      if (list) {
        blocks.push(`<${list.type}>${list.items.join("")}</${list.type}>`);
        list = null;
      }
    };
    text.split(/\r?\n/).forEach((rawLine) => {
      const line = rawLine.trim();
      if (!line) { flush(); return; }
      const bullet = line.match(/^[-*•]\s+(.*)$/);
      const numbered = line.match(/^\d+[.)]\s+(.*)$/);
      const heading = line.match(/^#{1,6}\s+(.*)$/);
      if (bullet || numbered) {
        const type = bullet ? "ul" : "ol";
        const content = (bullet || numbered)[1];
        if (!list || list.type !== type) { flush(); list = { type, items: [] }; }
        list.items.push(`<li>${inline(content)}</li>`);
      } else if (heading) {
        flush();
        blocks.push(`<h3>${inline(heading[1])}</h3>`);
      } else {
        flush();
        blocks.push(`<p>${inline(line)}</p>`);
      }
    });
    flush();
    return blocks.length ? blocks : ["<p></p>"];
  }

  function renderAnswer(text) {
    hideThinking();
    els.answerBody.className = "answer-body";
    els.answerBody.innerHTML = formatAnswer(text).map((block) => `<div class="reveal">${block}</div>`).join("");
    Array.from(els.answerBody.children).forEach((block, index) => {
      block.style.animationDelay = `${Math.min(index, 8) * 70}ms`;
    });
    els.answerMeta.textContent = state.demo ? "Simulated answer" : `Answered by ${state.model}`;
  }

  function showError(title, message) {
    hideThinking();
    if (els.answerBody.classList.contains("answer-body--empty")) {
      els.answerBody.className = "answer-body";
      els.answerBody.innerHTML = "";
    }
    const box = document.createElement("div");
    box.className = "error-box";
    box.innerHTML = `<b>${esc(title)}.</b> ${esc(message)}`;
    els.answerBody.prepend(box);
    state.runError = true;
    els.answerMeta.textContent = "Run ended with an error";
  }

  /* ------------------------------------------------------------------ */
  /* Live run: NDJSON stream from FastAPI                                */
  /* ------------------------------------------------------------------ */
  async function streamRun(prompt) {
    const controller = state.controller;
    try {
      const response = await fetch(`${API_BASE}/api/agent/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt }),
        signal: controller.signal,
      });
      if (!response.ok) {
        let detail = "";
        try {
          const body = await response.json();
          detail = body.detail || JSON.stringify(body);
        } catch (err) {
          detail = "";
        }
        throw new Error(`The server answered with HTTP ${response.status}${detail ? `: ${String(detail).slice(0, 200)}` : ""}`);
      }
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let newline;
        while ((newline = buffer.indexOf("\n")) >= 0) {
          const line = buffer.slice(0, newline).trim();
          buffer = buffer.slice(newline + 1);
          if (!line) continue;
          try {
            handleEvent(JSON.parse(line));
          } catch (err) {
            /* ignore a malformed line */
          }
        }
      }
    } catch (err) {
      if (err && err.name === "AbortError") throw { cancelled: true };
      throw err;
    }
  }

  /* ------------------------------------------------------------------ */
  /* Offline simulation (only when the backend is unreachable)            */
  /* ------------------------------------------------------------------ */
  async function wait(ms) {
    await sleep(ms);
    if (state.cancelRequested) throw { cancelled: true };
  }

  async function simulateRun(prompt) {
    const plan = planDemo(prompt);
    handleEvent({ type: "run_started", model: "offline-demo" });
    await wait(800 + Math.random() * 500);
    let index = 0;
    for (const step of plan.steps) {
      index += 1;
      const id = `demo_${index}`;
      handleEvent({ type: "tool_call", id, tool: step.tool, input: JSON.stringify(step.args), thought: step.thought });
      await wait(step.tool === "web_search" ? 1100 : 450);
      handleEvent({
        type: "tool_result",
        id,
        tool: step.tool,
        output: step.output,
        is_error: step.isError,
        elapsed_ms: step.tool === "web_search" ? 860 : 310,
      });
    }
    await wait(650);
    handleEvent({ type: "answer", content: plan.answer });
    const toolsUsed = plan.steps.map((step) => step.tool);
    handleEvent({
      type: "done",
      steps: plan.steps.length,
      tools_used: toolsUsed,
      tool_counts: toolsUsed.reduce((acc, tool) => ({ ...acc, [tool]: (acc[tool] || 0) + 1 }), {}),
      direct_answer: plan.steps.length === 0,
      elapsed_ms: Math.round(performance.now() - state.startedAt),
      model: "offline-demo",
    });
  }

  function safeEval(expression) {
    const source = expression.replace(/\^/g, "**");
    if (!/^[\d\s+\-*/().,%]+$/.test(source)) {
      return { output: `Error: invalid mathematical syntax in '${expression}'. Send only numbers, operators and supported functions.`, isError: true };
    }
    try {
      const value = Function('"use strict"; return (' + source + ");")();
      if (typeof value !== "number" || Number.isNaN(value)) return { output: "Error: the result is not a finite number.", isError: true };
      if (!Number.isFinite(value)) {
        return { output: "Error: division by zero. The expression divides (or takes modulo) by zero, so it has no defined result. Retry with a non-zero divisor.", isError: true };
      }
      const rounded = parseFloat(value.toPrecision(12));
      return { output: String(rounded), isError: false };
    } catch (err) {
      return { output: `Error: could not evaluate the expression (${err.message}).`, isError: true };
    }
  }

  function extractExpression(prompt) {
    const normalised = prompt
      .replace(/(\d)\s*[x×]\s*(?=\d)/gi, "$1 * ")
      .replace(/÷/g, "/")
      .replace(/−/g, "-")
      .replace(/\b(?:times|multiplied by)\b/gi, "*")
      .replace(/\bdivided by\b/gi, "/")
      .replace(/\bdivide\b/gi, "")
      .replace(/\bby\b/gi, "/")
      .replace(/\bplus\b/gi, "+")
      .replace(/\bminus\b/gi, "-");
    const candidates = normalised.match(/[(\d][\d\s.,+\-*/^%()]*[\d)]/g) || [];
    let best = null;
    candidates.forEach((candidate) => {
      const compact = candidate.replace(/(?<=\d),(?=\d)/g, "").replace(/[.,\s]+$/, "").trim();
      const numbers = (compact.match(/\d+(?:\.\d+)?/g) || []).length;
      const hasOperator = /[+*/^%]|(?<!^)-/.test(compact);
      if (numbers >= 2 && hasOperator && (!best || compact.length > best.length)) best = compact;
    });
    return best;
  }

  function simulatedFigure(prompt) {
    if (/exchange|eur|euro|convert|currency|usd/i.test(prompt)) return { value: "0.92", label: "1 USD = 0.92 EUR (simulated rate)" };
    if (/population|people|world/i.test(prompt)) return { value: "8200000000", label: "World population: 8,200,000,000 (simulated estimate)" };
    return { value: "1234", label: "Simulated figure: 1,234" };
  }

  function simulatedResults(query, prompt) {
    const figure = simulatedFigure(prompt);
    return [
      "Simulated search results (offline demo -- the live agent returns real DuckDuckGo results here):",
      `1. ${query} -- overview`,
      "   This snippet stands in for a real search result. The live agent would read it, pick the relevant figure and cite the source.",
      "   Source: https://en.wikipedia.org/wiki/Main_Page",
      `2. ${query} -- latest figures and news`,
      `   ${figure.label}.`,
      "   Source: https://www.reuters.com",
      `3. ${query} -- official statistics`,
      "   Another stand-in snippet. Numbers here are placeholders, not real data.",
      "   Source: https://data.worldbank.org",
    ].join("\n");
  }

  function demoAnswer(steps, greeting) {
    const calc = steps.find((step) => step.tool === "calculator");
    const search = steps.find((step) => step.tool === "web_search");
    if (!steps.length) {
      return greeting
        ? "Hello! This is the offline demo of the agent, so the reply is simulated. The live agent answers a greeting directly, with no calculator or web search -- exactly as the trace shows."
        : "The live agent would answer this from its own knowledge. It is general knowledge or an explanation, so neither the calculator nor the web search is needed. (This reply is a simulated offline placeholder.)";
    }
    if (calc && calc.isError) {
      const reason = calc.output.replace(/^Error:\s*/, "");
      const hint = /\/\s*0\s*$/.test(calc.args.expression) ? "Try the same calculation with a non-zero divisor." : "Try rephrasing the expression.";
      return `The calculator reported an error for **${calc.args.expression}**: ${reason}\n\nNothing crashed -- the tool handed the problem back to the agent, which explains it to you in plain language instead. ${hint}`;
    }
    if (search && calc) {
      return `I searched the web for "${search.args.query}" and then asked the calculator to evaluate **${calc.args.expression} = ${calc.output}**.\n\nThis is a simulated offline run: the search snippets and the figure are placeholders, not live data. Start the FastAPI server to get real results.`;
    }
    if (calc) return `The calculator evaluated **${calc.args.expression} = ${calc.output}**. (Offline demo -- the live agent returns the exact result in the same way.)`;
    return `I searched the web for "${search.args.query}". The live agent would summarise the top results here and cite their sources; this offline demo only shows the simulated result list in the trace.`;
  }

  function planDemo(prompt) {
    const greeting = /^\s*(hi|hello|hey|good (morning|afternoon|evening)|how are you|thanks|thank you|what can you do|who are you)\b/i.test(prompt);
    const searchVerb = /^\s*(please\s+)?(can you\s+)?(search|find|look up)\b/i.test(prompt);
    const timeCue = /\b(current|latest|today|now|recent|news|price|prices|rate|rates|exchange|convert|population|president|prime minister|who (is|was|won)|score|stock|gdp|unemployment|temperature|champion|release|2023|2024|2025|2026)\b/i.test(prompt);
    const needsSearch = !greeting && (searchVerb || (timeCue && !/^\s*explain\b/i.test(prompt)));
    let expression = greeting ? null : extractExpression(prompt);
    let calcThought = needsSearch
      ? "Now that I have a current figure, I'll let the calculator do the exact arithmetic."
      : "The request needs exact arithmetic, so I'll pass the numbers to the calculator.";
    const steps = [];

    if (needsSearch) {
      const query = prompt
        .replace(/^\s*(please\s+)?(can you\s+)?(search( the web)?( for)?|find|look up)\s*/i, "")
        .replace(/[?.!]+$/, "")
        .trim()
        .slice(0, 90) || prompt.slice(0, 90);
      steps.push({
        tool: "web_search",
        args: { query },
        thought: expression ? "The question needs a current figure, so I'll look it up first and then do the arithmetic." : "The answer depends on current information, so I'll look it up on the web.",
        output: simulatedResults(query, prompt),
      });
      if (!expression && /\b(calculate|compute|multiply|divide|convert|how many|per)\b/i.test(prompt)) {
        const figure = simulatedFigure(prompt);
        const amount = (prompt.match(/(\d[\d,]*(?:\.\d+)?)/) || [])[1];
        expression = `${figure.value} * ${amount ? amount.replace(/,/g, "") : "2"}`;
        calcThought = `The search result gives ${figure.label}, so I'll multiply it by ${amount ? amount.replace(/,/g, "") : "2"}.`;
      }
    }
    if (expression) {
      const result = safeEval(expression);
      steps.push({ tool: "calculator", args: { expression }, thought: calcThought, output: result.output, isError: result.isError });
    }
    return { steps, answer: demoAnswer(steps, greeting) };
  }

  /* ------------------------------------------------------------------ */
  /* Wiring                                                              */
  /* ------------------------------------------------------------------ */
  function init() {
    renderExamples();
    setStatus("checking");
    checkBackend().catch(() => setStatus("offline"));

    els.form.addEventListener("submit", (event) => {
      event.preventDefault();
      runPrompt(els.prompt.value);
    });
    els.stopBtn.addEventListener("click", () => {
      state.cancelRequested = true;
      if (state.controller) state.controller.abort();
    });
    els.prompt.addEventListener("input", resizePrompt);
    els.prompt.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        els.form.requestSubmit();
      }
    });
    resizePrompt();
  }

  init();
})();
