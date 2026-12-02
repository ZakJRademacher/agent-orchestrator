"""Replay a logged run to debug it.

    python -m orchestrator.replay logs/steps.jsonl [--run RUN_ID]

prints a timeline and the first failure. In code:

    events = load_events("logs/steps.jsonl", run="run-1")
    states = fold(events)              # the state after every step, from the log alone
    rerun(events, planner, reflector)  # run again with recorded tool outputs

`rerun` is for "what if": change the planner or reflector and see what the
agent would have done, without running any tool for real. Tool outputs are
served from the recording, matched by call and by how many times that call
was made. A call the recording never saw stops the replay with ReplayMismatch.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from orchestrator.graph import Planner, Reflector, build_graph
from orchestrator.state import StepResult, ToolCall
from orchestrator.steplog import redact


class ReplayMismatch(Exception):
    """The replayed run asked for a tool call the recording doesn't have."""


def load_events(path: str | Path, run: str | None = None) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        events = [json.loads(line) for line in f if line.strip()]
    return [e for e in events if run is None or e["run"] == run]


def fold(events: Iterable[dict]) -> list[tuple[dict, dict]]:
    """Rebuild the state after each successful step from the log alone.

    Applies updates the way the graph does: `results` is appended to,
    every other key is replaced.
    """
    events = list(events)
    start = next((e for e in events if e["node"] == "plan" and "goal" in e), {})
    state: dict = {k: start[k] for k in ("goal", "max_iterations") if start.get(k) is not None}
    out = []
    for e in events:
        if e["event"] != "ok":
            continue
        for key, value in e["update"].items():
            state[key] = state.get(key, []) + value if key == "results" else value
        out.append((e, json.loads(json.dumps(state))))  # a snapshot, not a live reference
    return out


def describe_call(call: ToolCall | None) -> str:
    if not call:
        return ""
    args = ", ".join(f"{k}={v!r}" for k, v in call.get("args", {}).items())
    return f"{call['tool']}({args})"


def timeline(events: Iterable[dict]) -> list[str]:
    lines = []
    for e in events:
        head = f"#{e['seq']:<3} {e['node']:<8} {e['ms']:>8.1f} ms  "
        if e["event"] == "error":
            lines.append(head + f"ERROR {e['error']['type']}: {e['error']['message']}")
        elif e["event"] == "paused":
            lines.append(head + f"PAUSED for approval: {describe_call(e.get('call'))}")
        elif e["node"] == "act":
            result = e["update"]["results"][0]
            status = "ok" if result["ok"] else ("DENIED" if result.get("denied") else "FAILED")
            lines.append(head + f"{describe_call(result['step'])} -> {status}: {result['output']}")
        elif e["node"] == "plan":
            steps = [describe_call(s) for s in e["update"]["plan"]]
            lines.append(head + f"plan: {', '.join(steps) or '(no steps)'}")
        else:
            lines.append(head + f"verdict: {e['update'].get('verdict')}")
    return lines


def first_failure(events: Iterable[dict]) -> dict | None:
    """The first node crash, or the first tool step that didn't succeed."""
    for e in events:
        if e["event"] == "error":
            return e
        if e["event"] == "ok" and e["node"] == "act" and not e["update"]["results"][0]["ok"]:
            return e
    return None


def _key(call: ToolCall) -> str:
    # Redacted like the log, so a call carrying a secret still matches its recording.
    return json.dumps(redact({"tool": call["tool"], "args": call.get("args", {})}), sort_keys=True)


def recorded_actor(events: Iterable[dict]):
    """An actor that returns recorded tool results instead of running tools."""
    recorded: dict[str, list[StepResult]] = defaultdict(list)
    for e in events:
        if e["event"] == "ok" and e["node"] == "act":
            result = e["update"]["results"][0]
            recorded[_key(result["step"])].append(result)
    used: dict[str, int] = defaultdict(int)

    def act(call: ToolCall) -> StepResult:
        key = _key(call)
        n = used[key]
        if n >= len(recorded[key]):
            raise ReplayMismatch(
                f"no recorded result for {describe_call(call)} (call #{n + 1}); "
                f"the recording has {len(recorded[key])}"
            )
        used[key] += 1
        return recorded[key][n]

    return act


def rerun(events: list[dict], planner: Planner, reflector: Reflector) -> dict:
    """Run the agent again from the recorded goal, with tool outputs from the recording."""
    start = next((e for e in events if e["node"] == "plan" and "goal" in e), None)
    if start is None:
        raise ValueError("the log has no plan step to start from")
    graph = build_graph(planner, recorded_actor(events), reflector)
    first = {"goal": start["goal"]}
    if start.get("max_iterations") is not None:
        first["max_iterations"] = start["max_iterations"]
    return graph.invoke(first)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Show what happened in a logged agent run.")
    parser.add_argument("log", help="path to a steps .jsonl file")
    parser.add_argument("--run", help="only this run (thread id)")
    args = parser.parse_args(argv)

    events = load_events(args.log, args.run)
    if not events:
        print("no events found")
        return 1
    for line in timeline(events):
        print(line)
    failure = first_failure(events)
    print()
    if failure is None:
        print("No failures.")
        return 0
    print(f"First failure: step #{failure['seq']} ({failure['node']}, run {failure['run']})")
    if failure["event"] == "error":
        print(failure["error"]["traceback"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
