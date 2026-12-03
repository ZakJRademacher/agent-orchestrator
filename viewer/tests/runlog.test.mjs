// How we know the viewer reads runs correctly. Run: node --test "viewer/tests/*.test.mjs"
//
// The fold test is a cross-check: the expected states were computed by the
// Python replay code (tools/record_samples.py), so the page and the Python
// tools must agree on what the state was after every step.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import {
  changedKeys, describeCall, DWELL, dwellMs, firstFailure, fold, groupRuns, outcome, parseJsonl,
  statesAfterEach, stepStatus,
} from "../runlog.js";

const here = new URL(".", import.meta.url);
const read = (path) => readFileSync(new URL(path, here), "utf8");
const run = (name) => parseJsonl(read(`../runs/${name}.jsonl`));
const expected = JSON.parse(read("fixtures/expected_fold.json"));
const index = JSON.parse(read("../runs/index.json"));

// ---------- reading a log -------------------------------------------------------

test("parseJsonl skips blank lines and names the bad line", () => {
  assert.deepEqual(parseJsonl('{"a":1}\n\n{"a":2}\n'), [{ a: 1 }, { a: 2 }]);
  assert.throws(() => parseJsonl('{"a":1}\nnot json\n'), /line 2/);
});

test("groupRuns splits a log holding several runs, keeping their order", () => {
  const events = [{ run: "b", seq: 1 }, { run: "a", seq: 2 }, { run: "b", seq: 3 }];
  assert.deepEqual(groupRuns(events), [
    { run: "b", events: [{ run: "b", seq: 1 }, { run: "b", seq: 3 }] },
    { run: "a", events: [{ run: "a", seq: 2 }] },
  ]);
});

// ---------- the same state as Python --------------------------------------------

for (const { name } of index) {
  test(`fold matches the Python replay for ${name}`, () => {
    assert.deepEqual(fold(run(name)).map(([, state]) => state), expected[name]);
  });
}

test("statesAfterEach gives every event a state, unchanged by pauses and crashes", () => {
  const events = run("bad-decision");
  const states = statesAfterEach(events);
  assert.equal(states.length, events.length);
  assert.deepEqual(states[1], states[0]); // paused: nothing committed
  assert.equal(states[3].results.length, 1); // the approved delete
});

test("changedKeys lists what a step changed", () => {
  assert.deepEqual(changedKeys({ a: 1, b: [1] }, { a: 1, b: [1, 2], c: 3 }), ["b", "c"]);
  assert.deepEqual(changedKeys({}, {}), []);
});

// ---------- what the timeline shows ---------------------------------------------

test("describeCall writes a call the way the Python timeline does", () => {
  assert.equal(describeCall({ tool: "read_file", args: { path: "todo.txt" } }), "read_file(path='todo.txt')");
  assert.equal(describeCall({ tool: "list_files", args: {} }), "list_files()");
});

test("stepStatus labels every kind of step", () => {
  const act = (result) => ({ node: "act", event: "ok", update: { results: [result] } });
  assert.equal(stepStatus(act({ ok: true })), "ok");
  assert.equal(stepStatus(act({ ok: false })), "failed");
  assert.equal(stepStatus(act({ ok: false, denied: true })), "denied");
  assert.equal(stepStatus({ node: "act", event: "paused" }), "paused");
  assert.equal(stepStatus({ node: "plan", event: "error" }), "error");
  assert.equal(stepStatus({ node: "plan", event: "ok", update: { plan: [] } }), "info");
  assert.equal(stepStatus({ node: "reflect", event: "ok", update: { verdict: "done" } }), "info");
});

test("firstFailure finds the failed tool step or the crash", () => {
  assert.equal(firstFailure(run("approved-delete")), -1);
  assert.equal(firstFailure(run("missing-file")), 1);
  assert.equal(firstFailure(run("denied-delete")), 4); // a denial counts, as in Python
  assert.equal(firstFailure([{ node: "plan", event: "error" }]), 0);
});

test("outcome sums up how each run ended", () => {
  assert.equal(outcome(run("approved-delete")), "Finished: done");
  assert.equal(outcome(run("planner-crash")), "Crashed in plan: ValueError");
  assert.equal(outcome(run("approved-delete").slice(0, 6)), "Waiting for approval");
  assert.equal(outcome([]), "No steps recorded");
});

// Minimal hand-written logs for cases the samples don't reach.
const start = { run: "t", node: "plan", event: "ok", goal: "g", update: { plan: [], step_index: 0 } };
const reflect = (update) => ({ run: "t", node: "reflect", event: "ok", update });

test("outcome follows the graph's routing, not just the last verdict", () => {
  // Cut off after reflecting on a refusal: the graph would re-plan next.
  assert.equal(outcome(run("denied-delete").slice(0, 6)), "Log ends mid-run");
  // No max_iterations in the log: the graph's default cap of 10 applies.
  assert.equal(outcome([start, reflect({ verdict: "continue", iterations: 10 })]),
    "Stopped at the step limit");
  assert.equal(outcome([start, reflect({ verdict: "continue", iterations: 3 })]), "Log ends mid-run");
});

test("statesAfterEach seeds the start the way fold does", () => {
  const crash = { run: "t", node: "plan", event: "error", goal: "g", max_iterations: null,
    error: { type: "ValueError" } };
  assert.deepEqual(statesAfterEach([crash]), [{ goal: "g" }]);
});

test("dwellMs lingers on the moments worth reading and scales with speed", () => {
  const events = run("denied-delete");
  const paused = events.find((e) => e.event === "paused");
  const refused = events.find((e) => stepStatus(e) === "denied");
  const worked = events.find((e) => stepStatus(e) === "ok");
  const verdict = events.find((e) => e.node === "reflect");
  for (const e of [paused, refused]) assert.equal(dwellMs(e), DWELL.notable);
  assert.equal(dwellMs(run("planner-crash").at(-1)), DWELL.notable);
  assert.ok(dwellMs(worked) < DWELL.notable);
  assert.equal(dwellMs(verdict), DWELL.reflect);
  // A plan stays longer the more steps it lists.
  const plan = (n) => ({ ...start, update: { plan: Array(n).fill({ tool: "t", args: {} }) } });
  assert.ok(dwellMs(plan(3)) > dwellMs(plan(1)));
  assert.equal(dwellMs(paused, 4), DWELL.notable / 4);
});
