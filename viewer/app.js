// The page: lists the runs, draws the track, plays a run and shows one step at a time.
// All reading of the log lives in runlog.js.

import {
  changedKeys, describeCall, dwellMs, firstFailure, groupRuns, outcome, parseJsonl,
  statesAfterEach, stepStatus,
} from "./runlog.js";

const LANES = { plan: 42, act: 96, reflect: 150 };
const LANE_NAMES = { plan: "Plan", act: "Act", reflect: "Reflect" };
const LEFT = 92;
const MIN_STEP = 64;  // the steps spread out to fill the panel, but never closer than this
const MAX_STEP = 220;
let STEP = MIN_STEP;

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
const runs = new Map(); // key -> {title, summary, file?, events?}
let current = { events: [], states: [], index: 0, key: null };
const player = { timer: null, speed: 1 };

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

function formatMs(ms) {
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${ms.toFixed(1)} ms`;
}

// ---------- how a run ended, as a word, a colour and a marker ----------

function ending(events) {
  const text = outcome(events);
  if (text.startsWith("Finished")) return { text, kind: "done", word: "finished", marker: "ok" };
  if (text.startsWith("Waiting")) return { text, kind: "paused", word: "waiting", marker: "paused" };
  if (text.startsWith("Crashed")) return { text, kind: "error", word: "crashed", marker: "error" };
  if (text.startsWith("Stopped")) return { text, kind: "other", word: "stopped", marker: "info" };
  return { text, kind: "other", word: "cut off", marker: "info" };
}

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
  return [LEFT + 26 + i * STEP, LANES[e.node] ?? LANES.act];
}

// Transit-map style: level runs, then a straight diagonal change of line.
function routeBetween(from, to) {
  const { events } = current;
  let d = "";
  for (let i = from; i <= to; i++) {
    const [x, y] = point(i, events[i]);
    if (i === from) { d = `M ${x} ${y}`; continue; }
    const [px, py] = point(i - 1, events[i - 1]);
    d += py === y ? ` L ${x} ${y}` : ` L ${px + STEP * 0.18} ${py} L ${x - STEP * 0.18} ${y} L ${x} ${y}`;
  }
  return d;
}

function drawTrack() {
  const track = $("track");
  const { events, index } = current;
  const room = $("track-scroll").clientWidth - LEFT - 26 - 64;
  STEP = Math.min(MAX_STEP, Math.max(MIN_STEP, room / Math.max(events.length - 1, 1)));
  const width = LEFT + 26 + Math.max(events.length - 1, 0) * STEP + 64;
  track.setAttribute("viewBox", `0 0 ${width} 196`);
  track.style.width = `${width}px`;
  track.replaceChildren();

  for (const [lane, y] of Object.entries(LANES)) {
    track.append(
      svg("rect", { x: LEFT - 8, y: y - 17, width: width - LEFT, height: 34, rx: 17, class: "lane-band" }),
      svg("text", { x: 14, y: y + 4, class: "lane-label" }, LANE_NAMES[lane]),
    );
  }
  if (!events.length) return;

  const [cx] = point(index, events[index]);
  track.append(svg("line", { x1: cx, x2: cx, y1: 14, y2: 172, class: "cursor" }));
  if (index < events.length - 1) {
    track.append(svg("path", { d: routeBetween(index, events.length - 1), class: "line ahead" }));
  }
  if (index > 0) track.append(svg("path", { d: routeBetween(0, index), class: "line travelled" }));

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
    const state = i === index ? " selected" : i > index ? " ahead" : "";
    const station = svg("g", {
      class: `station${state}`,
      transform: `translate(${x} ${y})`,
      role: "img",
      "aria-label": label,
    },
      svg("title", {}, label),
      svg("circle", { r: 14, class: "halo" }),
      marker(status));
    station.addEventListener("click", () => { stop(); select(i); });
    track.append(station, svg("text", { x, y: 190, class: `seq${i === index ? " selected" : ""}` }, e.seq));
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
  const parts = [el("span", { class: "node-tag" }, LANE_NAMES[e.node] ?? e.node)];
  if (e.event === "error") {
    parts.push(
      el("p", { class: "lede" }, `The ${e.node} step `, el("span", { class: "status-word error" }, "crashed"),
        `: ${e.error.type}: ${e.error.message}`),
      el("pre", { class: "trace" }, e.error.traceback),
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
  if (e.event !== "error") parts.push(el("p", { class: "next-move" }, nextMove(i)));
  return parts;
}

// ---------- the memory panel ----------

const plain = (value) => (typeof value === "string" ? value : JSON.stringify(value));

function stateValue(key, value, state, before) {
  if (value === undefined) return el("span", { class: "unset" }, "not set");
  if (key === "plan") {
    return value.length
      ? el("ol", { start: 0 }, value.map((s, n) => el("li", {}, callCode(s),
        n === state.step_index ? " (next)" : "")))
      : el("span", { class: "unset" }, "empty");
  }
  if (key === "results") {
    const old = before?.results?.length ?? 0;
    return value.length
      ? el("ol", {}, value.map((r, n) => el("li", { class: n >= old ? "new" : "" }, callCode(r.step), " ",
        el("span", { class: `status-word ${r.denied ? "denied" : r.ok ? "ok" : "failed"}` },
          r.denied ? "refused" : r.ok ? "worked" : "failed"),
        `: ${r.output}`)))
      : el("span", { class: "unset" }, "none yet");
  }
  return plain(value);
}

// What the run was started with: the goal and step limit are inputs, not changes.
function startingState() {
  const start = current.events.find((e) => e.node === "plan" && "goal" in e);
  return start ? { goal: start.goal, max_iterations: start.max_iterations } : {};
}

function drawState() {
  const { states, index } = current;
  const state = states[index] ?? {};
  const before = index > 0 ? states[index - 1] : startingState();
  const changed = new Set(changedKeys(before, state));
  $("state-body").replaceChildren(...STATE_ROWS.map(([key, hint]) => {
    const isChanged = changed.has(key);
    // For a single value, show what it was, like a debugger's watch window.
    const showWas = isChanged && !["plan", "results"].includes(key);
    return el("div", { class: `state-row${isChanged ? " changed" : ""}` },
      el("dt", {}, key, el("small", {}, hint),
        isChanged ? el("span", { class: "sr-only" }, ", changed by this step") : null),
      el("dd", {}, stateValue(key, state[key], state, before),
        showWas ? el("span", { class: "was" }, "was ",
          before[key] === undefined ? "not set" : el("s", {}, plain(before[key]))) : null));
  }));
}

// ---------- selecting ----------

function centreTrack({ smooth = true } = {}) {
  const box = $("track-scroll");
  const [x] = point(current.index, current.events[current.index]);
  const motion = smooth && !matchMedia("(prefers-reduced-motion: reduce)").matches;
  box.scrollTo({ left: x - box.clientWidth / 2, behavior: motion ? "smooth" : "auto" });
}

function select(i, { scroll = true } = {}) {
  const { events } = current;
  if (!events.length) return;
  current.index = Math.max(0, Math.min(i, events.length - 1));
  const e = events[current.index];
  $("step-time").textContent = `Took ${formatMs(e.ms)}`;
  $("step-body").replaceChildren(...stepBody(e, current.index,
    current.index > 0 ? current.states[current.index - 1] : {}));
  drawState();
  drawTrack();
  $("counter").replaceChildren("Step ", el("strong", {}, current.index + 1), ` of ${events.length}`);
  const atStart = current.index === 0;
  const atEnd = current.index === events.length - 1;
  $("first").disabled = $("prev").disabled = atStart;
  $("next").disabled = $("last").disabled = atEnd;
  if (scroll) centreTrack();
  if (current.key?.startsWith("sample:")) {
    history.replaceState(null, "", `#run=${current.key.slice(7)}&step=${e.seq}`);
  }
}

function show(key, { step } = {}) {
  stop();
  const meta = runs.get(key);
  const { events } = meta;
  current = { events, states: statesAfterEach(events), index: 0, key };
  $("run-title").textContent = meta.title;
  $("run-summary").textContent = meta.summary;
  $("run-goal").textContent = events.find((e) => e.node === "plan" && e.goal)?.goal ?? "Not recorded";
  const end = ending(events);
  $("run-outcome").textContent = end.text;
  $("run-outcome").dataset.kind = end.kind;
  $("failure").disabled = firstFailure(events) < 0;
  $("play").disabled = events.length < 2;
  document.querySelectorAll(".run-item").forEach((b) =>
    b.setAttribute("aria-current", String(b.dataset.key === key)));
  const at = step ? events.findIndex((e) => String(e.seq) === String(step)) : 0;
  $("track-scroll").scrollLeft = 0;
  select(at < 0 ? 0 : at);
}

// ---------- playing a run ----------

function setPlaying(on) {
  $("play").setAttribute("aria-pressed", String(on));
  $("play").setAttribute("aria-label", on ? "Pause" : "Play");
}

function stop() {
  clearTimeout(player.timer);
  player.timer = null;
  setPlaying(false);
}

function tick() {
  if (current.index >= current.events.length - 1) return stop();
  player.timer = setTimeout(() => {
    select(current.index + 1);
    tick();
  }, dwellMs(current.events[current.index], player.speed));
}

function togglePlay() {
  if (player.timer) return stop();
  if (current.index >= current.events.length - 1) select(0);
  setPlaying(true);
  tick();
}

// ---------- the run list ----------

function runButton(key) {
  const meta = runs.get(key);
  const end = ending(meta.events);
  const button = el("button", { type: "button", class: "run-item", "data-key": key, "aria-current": "false" },
    el("span", { class: "run-name" }, meta.title),
    el("span", { class: "run-meta" }, `${meta.events.length} steps, ${end.word}`));
  const icon = svg("svg", { viewBox: "-10 -10 20 20", "aria-hidden": "true" }, marker(end.marker));
  button.prepend(icon);
  button.addEventListener("click", () => show(key));
  return el("li", {}, button);
}

async function loadSamples() {
  const response = await fetch("runs/index.json");
  if (!response.ok) throw new Error(`runs/index.json returned ${response.status}`);
  const index = await response.json();
  // The logs are small, so load them all: the list can then say how each run ended.
  const settled = await Promise.allSettled(index.map(async (s) => {
    const r = await fetch(`runs/${s.file}`);
    if (!r.ok) throw new Error(`runs/${s.file} returned ${r.status}`);
    return { ...s, events: parseJsonl(await r.text()) };
  }));
  const loaded = settled.filter((r) => r.status === "fulfilled").map((r) => r.value);
  if (!loaded.length) throw new Error(settled[0]?.reason?.message ?? "the list of runs is empty");
  const items = loaded.map((s) => {
    runs.set(`sample:${s.name}`, { title: s.title, summary: s.summary, events: s.events });
    return runButton(`sample:${s.name}`);
  });
  $("run-list").prepend(...items); // above any log file opened while these loaded
}

async function openFile(file) {
  try {
    const found = groupRuns(parseJsonl(await file.text()));
    if (!found.length) throw new Error("it has no steps in it");
    $("run-list").append(el("li", { class: "group-label" }, `From ${file.name}`));
    for (const { run, events } of found) {
      const key = `file:${file.name}:${run}`;
      runs.set(key, { title: `Run ${run}`, summary: `From ${file.name}, ${events.length} steps.`, events });
      $("run-list").append(runButton(key));
    }
    history.replaceState(null, "", location.pathname);
    show(`file:${file.name}:${found[0].run}`);
  } catch (err) {
    stop();
    $("step-body").replaceChildren(el("p", { class: "notice" },
      `${file.name} couldn't be read: ${err.message}. Open a steps .jsonl file written by the step logger.`));
  }
}

// ---------- start-up and controls ----------

function onKey(event) {
  if (event.target.closest("input, textarea, select")) return;
  if (event.key === " " && event.target.closest("button")) return; // let the button press itself
  const moves = { ArrowLeft: -1, ArrowRight: 1 };
  if (event.key in moves) { stop(); select(current.index + moves[event.key]); }
  else if (event.key === "Home") { stop(); select(0); }
  else if (event.key === "End") { stop(); select(current.events.length - 1); }
  else if (event.key === " ") { if (!event.repeat) togglePlay(); }
  else return;
  event.preventDefault();
}

async function start() {
  // Controls first, so opening your own log still works if the samples fail to load.
  $("file-input").addEventListener("change", (e) => e.target.files[0] && openFile(e.target.files[0]));
  const step = (to) => () => { stop(); select(to()); };
  $("first").addEventListener("click", step(() => 0));
  $("prev").addEventListener("click", step(() => current.index - 1));
  $("next").addEventListener("click", step(() => current.index + 1));
  $("last").addEventListener("click", step(() => current.events.length - 1));
  $("failure").addEventListener("click", step(() => firstFailure(current.events)));
  $("play").addEventListener("click", togglePlay);
  document.querySelectorAll(".speed button").forEach((b) => b.addEventListener("click", () => {
    player.speed = Number(b.dataset.speed);
    document.querySelectorAll(".speed button").forEach((o) => o.setAttribute("aria-pressed", String(o === b)));
  }));
  document.addEventListener("keydown", onKey);
  let resizing;
  addEventListener("resize", () => {
    clearTimeout(resizing);
    resizing = setTimeout(() => {
      if (!current.events.length) return;
      drawTrack();
      centreTrack({ smooth: false });
    }, 100);
  });

  try {
    await loadSamples();
  } catch (err) {
    if (current.key) return; // the visitor already opened a log of their own
    $("run-title").textContent = "Sample runs unavailable";
    $("step-body").replaceChildren(el("p", { class: "notice" },
      `The sample runs couldn't be loaded (${err.message}). You can still open a log file of your own.`));
    return;
  }

  if (current.key) return; // the visitor already opened a log of their own
  const params = new URLSearchParams(location.hash.slice(1));
  const wanted = `sample:${params.get("run")}`;
  show(runs.has(wanted) ? wanted : runs.keys().next().value, { step: params.get("step") });
}

start();
