// The page: picks a run, draws its track, and shows one step at a time.
// All reading of the log lives in runlog.js.

import {
  changedKeys, describeCall, firstFailure, groupRuns, outcome, parseJsonl,
  statesAfterEach, stepStatus,
} from "./runlog.js";

const LANES = { plan: 40, act: 92, reflect: 144 };
const LANE_NAMES = { plan: "Plan", act: "Act", reflect: "Reflect" };
const LEFT = 86;
const STEP = 58;

const STATE_ROWS = [
  ["goal", "what was asked"],
  ["plan", "current steps"],
  ["step_index", "next step to run"],
  ["results", "what each step returned"],
  ["verdict", "reflect's judgement"],
  ["iterations", "steps run so far"],
  ["max_iterations", "step limit"],
  ["stop_reason", "why it stopped early"],
];

const $ = (id) => document.getElementById(id);
const runs = new Map(); // option value -> {title, summary, events | file}
let current = { events: [], states: [], index: 0, key: null };

// ---------- small DOM helpers (text only, never HTML from a log) ----------

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") node.className = v;
    else node.setAttribute(k, v);
  }
  for (const child of children.flat()) {
    if (child !== null && child !== undefined && child !== false) {
      node.append(child instanceof Node ? child : String(child));
    }
  }
  return node;
}

function svg(tag, attrs = {}, ...children) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  node.append(...children);
  return node;
}

const callCode = (call) => el("code", { class: "call" }, describeCall(call));

// ---------- the track ----------

function marker(status) {
  switch (status) {
    case "ok": return svg("circle", { r: 7, class: "m-ok" });
    case "failed": return svg("circle", { r: 6.5, class: "m-failed" });
    case "denied": return svg("rect", { x: -7, y: -7, width: 14, height: 14, class: "m-denied" });
    case "error": return svg("rect", { x: -6, y: -6, width: 12, height: 12, transform: "rotate(45)", class: "m-error" });
    case "paused": return svg("g", { class: "m-paused" },
      svg("circle", { r: 9 }),
      svg("rect", { x: -4, y: -4.5, width: 2.6, height: 9 }),
      svg("rect", { x: 1.4, y: -4.5, width: 2.6, height: 9 }));
    default: return svg("circle", { r: 6, class: "m-info" });
  }
}

function point(i, e) {
  return [LEFT + 24 + i * STEP, LANES[e.node] ?? LANES.act];
}

function drawTrack() {
  const track = $("track");
  const { events } = current;
  const width = LEFT + 24 + Math.max(events.length - 1, 0) * STEP + 60;
  track.setAttribute("viewBox", `0 0 ${width} 184`);
  track.style.width = `${width}px`;
  track.replaceChildren();

  for (const [lane, y] of Object.entries(LANES)) {
    track.append(
      svg("line", { x1: LEFT - 6, x2: width - 12, y1: y, y2: y, class: "lane-guide" }),
      svg("text", { x: 16, y: y + 4, class: "lane-label" }, LANE_NAMES[lane]),
    );
  }
  if (!events.length) return;

  let d = "";
  events.forEach((e, i) => {
    const [x, y] = point(i, e);
    if (i === 0) { d = `M ${x} ${y}`; return; }
    // Transit-map style: level runs, then a straight diagonal change of line.
    const [px, py] = point(i - 1, events[i - 1]);
    d += py === y ? ` L ${x} ${y}` : ` L ${px + STEP * 0.18} ${py} L ${x - STEP * 0.18} ${y} L ${x} ${y}`;
  });
  track.append(svg("path", { d, class: "line" }));

  const last = events.at(-1);
  if (last.event === "error") {
    const [x, y] = point(events.length - 1, last);
    track.append(svg("path", { d: `M ${x + 12} ${y} L ${x + 44} ${y}`, class: "line broken" }));
  }

  events.forEach((e, i) => {
    const [x, y] = point(i, e);
    const status = stepStatus(e);
    const label = `Step ${e.seq}: ${LANE_NAMES[e.node] ?? e.node}, ${status}` +
      (e.call ? `, ${describeCall(e.call)}` : "");
    const station = svg("g", {
      class: `station${i === current.index ? " selected" : ""}`,
      transform: `translate(${x} ${y})`,
      role: "img",
      "aria-label": label,
      "data-index": i,
    },
      svg("title", {}, label),
      svg("circle", { r: 13, class: "halo" }),
      marker(status));
    station.addEventListener("click", () => select(i));
    track.append(station, svg("text", { x, y: 176, class: "seq" }, e.seq));
  });
}

// ---------- the step panel ----------

function nextMove(i) {
  const next = current.events[i + 1];
  if (!next) return "The run ended here.";
  return {
    act: "Next, the agent runs the next step.",
    plan: "Next, the agent goes back to plan.",
    reflect: "Next, the agent reflects on the result.",
  }[next.node] ?? "";
}

function stepBody(e, i, stateBefore) {
  const parts = [];
  if (e.event === "error") {
    parts.push(
      el("p", { class: "lede" }, `The ${e.node} step `, el("span", { class: "status-word error" }, "crashed"),
        `: ${e.error.type}: ${e.error.message}`),
      el("pre", {}, e.error.traceback),
    );
  } else if (e.event === "paused") {
    const request = (e.interrupt ?? [])[0] ?? {};
    parts.push(el("p", { class: "lede" }, el("span", { class: "status-word paused" }, "Paused"),
      " before ", callCode(e.call), ", waiting for a person to approve or refuse it."));
    if (request.error) {
      parts.push(el("p", {}, "The previous answer was rejected, so the agent asked again: ", request.error, "."));
    }
    parts.push(el("p", { class: "muted" }, `Approval request for call ${request.call_id ?? "?"}. ` +
      "The run's state was already saved to Redis, so it can wait as long as it needs to."));
  } else if (e.node === "plan") {
    const steps = e.update.plan ?? [];
    const lastResult = (stateBefore.results ?? []).at(-1);
    if (lastResult) {
      parts.push(el("p", {}, "Re-planning after ", callCode(lastResult.step), " ",
        lastResult.denied ? "was refused." : lastResult.ok ? "worked." : "failed."));
    }
    if (steps.length) {
      parts.push(el("p", { class: "lede" }, `The planner made a plan of ${steps.length} step${steps.length > 1 ? "s" : ""}:`),
        el("ol", {}, steps.map((s) => el("li", {}, callCode(s)))));
    } else {
      parts.push(el("p", { class: "lede" }, "The planner returned no steps, so the run stopped."));
    }
  } else if (e.node === "act") {
    const r = e.update.results[0];
    const status = stepStatus(e);
    const word = { ok: "worked", failed: "failed", denied: "was refused" }[status] ?? (r.ok ? "worked" : "failed");
    parts.push(el("p", { class: "lede" }, "Ran ", callCode(r.step), " and it ",
      el("span", { class: `status-word ${status}` }, word), "."));
    if (r.approved_by) parts.push(el("p", {}, `Approved by ${r.approved_by} before it ran.`));
    parts.push(el("pre", { class: "output" }, r.output || "(no output)"));
  } else {
    parts.push(el("p", { class: "lede" }, "Verdict: ", el("strong", {}, e.update.verdict ?? "?"), "."));
  }
  if (e.event !== "error") parts.push(el("p", {}, nextMove(i)));
  parts.push(el("p", { class: "time" }, `Took ${e.ms.toFixed(1)} ms.`));
  return parts;
}

// ---------- the state panel ----------

function stateValue(key, value, state) {
  if (value === undefined) return el("span", { class: "muted" }, "not set");
  if (key === "plan") {
    return value.length
      ? el("ol", { start: 0 }, value.map((s, n) => el("li", {}, callCode(s),
        n === state.step_index ? " (next)" : "")))
      : el("span", { class: "muted" }, "empty");
  }
  if (key === "results") {
    return value.length
      ? el("ol", {}, value.map((r) => el("li", {}, callCode(r.step), " ",
        el("span", { class: `status-word ${r.denied ? "denied" : r.ok ? "ok" : "failed"}` },
          r.denied ? "refused" : r.ok ? "worked" : "failed"),
        `: ${r.output}`)))
      : el("span", { class: "muted" }, "none yet");
  }
  return typeof value === "string" ? value : JSON.stringify(value);
}

// What the run was started with: the goal and step limit are inputs, not changes.
function startingState() {
  const start = current.events.find((e) => e.node === "plan" && "goal" in e);
  return start ? { goal: start.goal, max_iterations: start.max_iterations } : {};
}

function drawState() {
  const { states, index } = current;
  const state = states[index] ?? {};
  const changed = new Set(changedKeys(index > 0 ? states[index - 1] : startingState(), state));
  $("state-body").replaceChildren(...STATE_ROWS.map(([key, hint]) =>
    el("div", { class: `state-row${changed.has(key) ? " changed" : ""}` },
      el("dt", {}, key, el("small", {}, changed.has(key) ? `${hint}, changed` : hint)),
      el("dd", {}, stateValue(key, state[key], state)))));
}

// ---------- selecting ----------

function select(i, { scroll = true } = {}) {
  const { events, states } = current;
  if (!events.length) return;
  current.index = Math.max(0, Math.min(i, events.length - 1));
  const e = events[current.index];
  $("step-title").textContent = `Step ${e.seq}: ${LANE_NAMES[e.node] ?? e.node}`;
  $("step-body").replaceChildren(...stepBody(e, current.index, current.index > 0 ? states[current.index - 1] : {}));
  drawState();
  document.querySelectorAll(".station").forEach((s) =>
    s.classList.toggle("selected", Number(s.dataset.index) === current.index));
  $("prev").disabled = current.index === 0;
  $("next").disabled = current.index === events.length - 1;
  if (scroll) {
    const box = $("track-scroll");
    const [x] = point(current.index, e);
    const target = x - box.clientWidth / 2;
    const smooth = !matchMedia("(prefers-reduced-motion: reduce)").matches;
    box.scrollTo({ left: target, behavior: smooth ? "smooth" : "auto" });
  }
  if (current.key?.startsWith("sample:")) {
    history.replaceState(null, "", `#run=${current.key.slice(7)}&step=${e.seq}`);
  }
}

function show(key, events, { step } = {}) {
  const meta = runs.get(key);
  current = { events, states: statesAfterEach(events), index: 0, key };
  $("run-title").textContent = meta.title;
  $("run-summary").textContent = meta.summary;
  const goal = events.find((e) => e.node === "plan" && e.goal)?.goal;
  $("run-goal").replaceChildren(...(goal ? ["Goal: ", el("strong", {}, goal)] : []));
  const result = outcome(events);
  const box = $("run-outcome");
  box.textContent = result;
  box.dataset.kind = result.startsWith("Finished") ? "done"
    : result.startsWith("Waiting") ? "paused" : result.startsWith("Crashed") ? "error" : "other";
  $("failure").disabled = firstFailure(events) < 0;
  drawTrack();
  const at = step ? events.findIndex((e) => String(e.seq) === String(step)) : 0;
  select(at < 0 ? 0 : at, { scroll: false });
}

let latestOpen = 0; // only the most recent pick may draw, however the fetches finish

async function open(key, opts) {
  const meta = runs.get(key);
  const ticket = ++latestOpen;
  try {
    if (!meta.events) {
      const response = await fetch(`runs/${meta.file}`);
      if (!response.ok) throw new Error(`couldn't load runs/${meta.file} (${response.status})`);
      meta.events = parseJsonl(await response.text());
    }
    if (ticket === latestOpen) show(key, meta.events, opts);
  } catch (err) {
    if (ticket !== latestOpen) return;
    $("step-body").replaceChildren(el("p", { class: "notice" }, `This run couldn't be shown: ${err.message}.`));
  }
}

// ---------- start-up and controls ----------

async function loadSamples() {
  const response = await fetch("runs/index.json");
  if (!response.ok) throw new Error(`runs/index.json returned ${response.status}`);
  const index = await response.json();
  const group = el("optgroup", { label: "Sample runs" });
  for (const s of index) {
    runs.set(`sample:${s.name}`, { title: s.title, summary: s.summary, file: s.file });
    group.append(el("option", { value: `sample:${s.name}` }, s.title));
  }
  $("run-select").append(group);
  $("rail-count").textContent = `${index.length} sample runs`;
}

// The rail marks the section you're looking at, as in the portfolio's report pages.
function trackSections() {
  const links = [...document.querySelectorAll(".rail nav a")];
  const mark = (id) => links.forEach((a) => {
    if (a.getAttribute("href") === `#${id}`) a.setAttribute("aria-current", "true");
    else a.removeAttribute("aria-current");
  });
  const seen = new Map();
  const observer = new IntersectionObserver((entries) => {
    for (const entry of entries) seen.set(entry.target.id, entry.intersectionRatio);
    const [best] = [...seen].sort((a, b) => b[1] - a[1]);
    if (best && best[1] > 0) mark(best[0]);
  }, { threshold: [0, 0.25, 0.5, 0.75, 1] });
  for (const a of links) {
    const section = document.querySelector(a.getAttribute("href"));
    if (section) observer.observe(section);
  }
}

async function openFile(file) {
  try {
    const found = groupRuns(parseJsonl(await file.text()));
    if (!found.length) throw new Error("it has no steps in it");
    const group = el("optgroup", { label: file.name });
    for (const { run, events } of found) {
      const key = `file:${file.name}:${run}`;
      runs.set(key, { title: `Run ${run}`, summary: `From ${file.name}, ${events.length} steps.`, events });
      group.append(el("option", { value: key }, `Run ${run}`));
    }
    $("run-select").append(group);
    $("run-select").value = `file:${file.name}:${found[0].run}`;
    history.replaceState(null, "", location.pathname);
    show($("run-select").value, found[0].events);
  } catch (err) {
    $("step-body").replaceChildren(el("p", { class: "notice" },
      `${file.name} couldn't be read: ${err.message}. Open a steps .jsonl file written by the step logger.`));
  }
}

function onKey(event) {
  if (event.target.closest("select, input, textarea")) return;
  const moves = { ArrowLeft: -1, ArrowRight: 1 };
  if (event.key in moves) select(current.index + moves[event.key]);
  else if (event.key === "Home") select(0);
  else if (event.key === "End") select(current.events.length - 1);
  else return;
  event.preventDefault();
}

async function start() {
  // Controls first, so opening your own log still works if the samples fail to load.
  $("run-select").addEventListener("change", (e) => open(e.target.value));
  $("file-input").addEventListener("change", (e) => e.target.files[0] && openFile(e.target.files[0]));
  $("prev").addEventListener("click", () => select(current.index - 1));
  $("next").addEventListener("click", () => select(current.index + 1));
  $("failure").addEventListener("click", () => select(firstFailure(current.events)));
  document.addEventListener("keydown", onKey);
  trackSections();

  try {
    await loadSamples();
  } catch (err) {
    $("step-body").replaceChildren(el("p", { class: "notice" },
      `The sample runs couldn't be loaded (${err.message}). You can still open a log file of your own.`));
    return;
  }

  const params = new URLSearchParams(location.hash.slice(1));
  const wanted = `sample:${params.get("run")}`;
  const key = runs.has(wanted) ? wanted : $("run-select").options[0].value;
  $("run-select").value = key;
  await open(key, { step: params.get("step") });
}

start();
