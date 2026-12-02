// Reading a step log: pure functions, no page code, so Node can test them.
//
// A log is JSON lines written by orchestrator/steplog.py. Each event is one
// node run: {run, seq, node, event: "ok" | "paused" | "error", ms, update, ...}.

export function parseJsonl(text) {
  const events = [];
  text.split(/\r?\n/).forEach((line, i) => {
    if (!line.trim()) return;
    try {
      events.push(JSON.parse(line));
    } catch {
      throw new Error(`line ${i + 1} is not valid JSON`);
    }
  });
  return events;
}

// One log file can hold several runs (thread ids); keep first-seen order.
export function groupRuns(events) {
  const runs = new Map();
  for (const e of events) {
    if (!runs.has(e.run)) runs.set(e.run, []);
    runs.get(e.run).push(e);
  }
  return [...runs].map(([run, events]) => ({ run, events }));
}

// The state after each successful step, built the way the graph builds it:
// `results` is appended to, every other key is replaced. Mirrors replay.fold().
export function fold(events) {
  const start = events.find((e) => e.node === "plan" && "goal" in e) ?? {};
  const state = {};
  for (const key of ["goal", "max_iterations"]) {
    if (start[key] !== undefined && start[key] !== null) state[key] = start[key];
  }
  const out = [];
  for (const e of events) {
    if (e.event !== "ok") continue;
    for (const [key, value] of Object.entries(e.update)) {
      state[key] = key === "results" ? [...(state[key] ?? []), ...value] : value;
    }
    out.push([e, structuredClone(state)]);
  }
  return out;
}

// A state for every event: pauses and crashes commit nothing, so they repeat
// the state before them.
export function statesAfterEach(events) {
  const committed = new Map(fold(events));
  const start = events.find((e) => e.node === "plan" && "goal" in e);
  let current = start ? { goal: start.goal, max_iterations: start.max_iterations } : {};
  return events.map((e) => (current = committed.get(e) ?? current));
}

export function changedKeys(before, after) {
  const keys = new Set([...Object.keys(before ?? {}), ...Object.keys(after ?? {})]);
  return [...keys].filter((k) => JSON.stringify(before?.[k]) !== JSON.stringify(after?.[k]));
}

function pyRepr(value) {
  return typeof value === "string" ? `'${value}'` : JSON.stringify(value);
}

export function describeCall(call) {
  if (!call) return "";
  const args = Object.entries(call.args ?? {}).map(([k, v]) => `${k}=${pyRepr(v)}`);
  return `${call.tool}(${args.join(", ")})`;
}

// What the timeline shows for one step:
//   "ok" | "failed" | "denied"  a tool step and how it went
//   "paused"                    waiting for a human
//   "error"                     a node crashed
//   "info"                      anything else (plan, reflect)
export function stepStatus(event) {
  if (event.event === "error" || event.event === "paused") return event.event;
  if (event.node !== "act") return "info";
  const result = event.update.results[0];
  if (result.ok) return "ok";
  return result.denied ? "denied" : "failed";
}

// Index of the first crash or unsuccessful tool step, or -1. Mirrors replay.first_failure().
export function firstFailure(events) {
  return events.findIndex(
    (e) => e.event === "error" || (e.event === "ok" && e.node === "act" && !e.update.results[0].ok),
  );
}

export function outcome(events) {
  if (!events.length) return "No steps recorded";
  const last = events.at(-1);
  if (last.event === "error") return `Crashed in ${last.node}: ${last.error.type}`;
  if (last.event === "paused") return "Waiting for approval";
  const state = statesAfterEach(events).at(-1);
  if (state.stop_reason) return `Stopped: ${state.stop_reason}`;
  if (state.verdict !== "done" && state.iterations >= state.max_iterations) {
    return "Stopped at the step limit";
  }
  return `Finished: ${state.verdict}`;
}
