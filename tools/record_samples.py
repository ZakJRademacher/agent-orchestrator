"""Record the sample runs the viewer shows, by running the real agent code.

    .venv\\Scripts\\python tools\\record_samples.py

Writes viewer/runs/<name>.jsonl, viewer/runs/index.json, and the fixture the
viewer's tests use to check its JavaScript fold against Python's.
Machine paths are replaced with placeholders, and the script refuses to
write anything that still contains one.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import fakeredis
from langgraph.types import Command

from orchestrator.demo import precheck_with, workspace_tools
from orchestrator.graph import build_graph
from orchestrator.redis_saver import RedisSaver
from orchestrator.registry import registry_actor
from orchestrator.replay import fold, load_events
from orchestrator.steplog import StepLogger

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "viewer" / "runs"
FIXTURE = ROOT / "viewer" / "tests" / "fixtures" / "expected_fold.json"


def call(tool, **args):
    return {"tool": tool, "args": args}


def reflector(state):
    last = state["results"][-1]
    if not last["ok"] and not last.get("denied"):
        return "replan"
    return "done" if state["step_index"] >= len(state["plan"]) else "continue"


def planner_from(*plans):
    queue = list(plans)

    def plan(goal, results):
        step = queue.pop(0) if queue else []
        if isinstance(step, Exception):
            raise step
        return step

    return plan


def record(name, planner, decisions, workdir: Path, log: Path, goal: str, expect_crash=False,
           reflect=reflector, client=None):
    """Record one run. With an anthropic client, Claude plans and reflects instead."""
    (workdir / "todo.txt").write_text("ship the demo", encoding="utf-8")
    (workdir / "old.log").write_text("stale", encoding="utf-8")
    reg = workspace_tools(workdir)
    if client is not None:
        from orchestrator.claude_nodes import claude_planner, claude_reflector
        planner, reflect = claude_planner(client, reg), claude_reflector(client)
    graph = build_graph(
        planner, registry_actor(reg), reflect,
        checkpointer=RedisSaver(fakeredis.FakeRedis(), prefix="samples"),
        needs_approval=reg.is_high_risk, precheck=precheck_with(reg),
        wrap=StepLogger(log).wrap,
    )
    config = {"configurable": {"thread_id": name}}
    decisions = list(decisions)
    try:
        out = graph.invoke({"goal": goal, "max_iterations": 8}, config)
        while "__interrupt__" in out:
            request = out["__interrupt__"][0].value
            decision = {"call_id": request["call_id"], "by": "reviewer", **decisions.pop(0)}
            out = graph.invoke(Command(resume=decision), config)
    except Exception:
        # A crash is one of the samples; the log has its traceback. Any other
        # failure (a missing approval, a bug) stops recording instead of saving
        # a cut-off run as if it were a sample.
        if not expect_crash:
            raise


SCENARIOS = [
    {
        "name": "claude-delete-logs",
        "title": "Claude plans, a person approves",
        "summary": "A real Claude run. It lists the folder, plans the delete of old.log, "
                   "waits for a reviewer to approve it, then checks the goal is met.",
        "goal": "delete the log files in the workspace",
        "claude": True,
        "decisions": [{"approved": True}],
    },
    {
        "name": "approved-delete",
        "title": "Delete approved",
        "summary": "Lists and reads the workspace, pauses before deleting old.log, and a reviewer approves.",
        "goal": "tidy the workspace",
        "plans": [[call("list_files"), call("read_file", path="todo.txt"), call("delete_file", path="old.log")]],
        "decisions": [{"approved": True}],
    },
    {
        "name": "denied-delete",
        "title": "Delete denied, agent re-plans",
        "summary": "The reviewer says no to the delete. The router sends the agent back to plan, and it reports instead.",
        "goal": "tidy the workspace",
        "plans": [[call("list_files"), call("delete_file", path="old.log")], [call("list_files")]],
        "decisions": [{"approved": False, "note": "keep logs until Friday"}],
    },
    {
        "name": "bad-decision",
        "title": "Malformed approval, asked again",
        "summary": "The first answer approves a different call, so the agent asks again. The second answer is valid.",
        "goal": "clear out old logs",
        "plans": [[call("delete_file", path="old.log")]],
        "decisions": [{"approved": True, "call_id": "0000000000000000"}, {"approved": True}],
    },
    {
        "name": "missing-file",
        "title": "Tool fails, agent recovers",
        "summary": "Reading a file that doesn't exist fails. Reflect asks for a new plan, which looks first and then reads.",
        "goal": "read my notes",
        "plans": [[call("read_file", path="notes.txt")], [call("list_files"), call("read_file", path="todo.txt")]],
        "decisions": [],
    },
    {
        "name": "planner-crash",
        "title": "Planner crashes",
        "summary": "A step fails, and the planner then crashes while re-planning. The log keeps the full traceback.",
        "goal": "summarise the workspace",
        "plans": [[call("read_file", path="summary.md")],
                  ValueError("planner returned text that is not a list of tool calls")],
        "decisions": [],
    },
]


def _scrub_value(value, places):
    if isinstance(value, str):
        for path, label in places:
            # A path inside a repr() string has doubled backslashes once decoded.
            for form in (path.replace("\\", "\\\\"), path, path.replace("\\", "/")):
                value = value.replace(form, label)
        return value
    if isinstance(value, list):
        return [_scrub_value(v, places) for v in value]
    if isinstance(value, dict):
        return {k: _scrub_value(v, places) for k, v in value.items()}
    return value


def scrub(text: str, workdir: Path) -> str:
    """Swap machine paths for placeholders, longest first so nested paths go cleanly.

    Works on decoded JSON, not raw text: json.dumps writes non-ASCII as \\uXXXX,
    so a raw-text search would miss a path like C:\\Users\\Zoë.
    """
    places = sorted({
        str(workdir.resolve()): "<workspace>", str(workdir): "<workspace>",
        str(Path(sys.prefix)): "<venv>", str(Path(sys.base_prefix)): "<python>",
        str(ROOT): "<repo>", tempfile.gettempdir(): "<temp>",
    }.items(), key=lambda kv: -len(kv[0]))
    lines = [json.dumps(_scrub_value(json.loads(line), places), ensure_ascii=False)
             for line in text.splitlines() if line.strip()]
    return "\n".join(lines) + "\n"


def record_one(s: dict, client) -> str:
    workdir = Path(tempfile.mkdtemp())
    log = Path(tempfile.mkdtemp()) / "steps.jsonl"
    try:
        plans = s.get("plans", [])
        record(s["name"], planner_from(*plans), s["decisions"], workdir, log, s["goal"],
               expect_crash=any(isinstance(p, Exception) for p in plans), client=client)
        return scrub(log.read_text(encoding="utf-8"), workdir)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
        shutil.rmtree(log.parent, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Record the viewer's sample runs.")
    parser.add_argument("--claude", action="store_true",
                        help="also re-record the Claude runs (needs ANTHROPIC_API_KEY; a few cents). "
                             "Without it, the Claude runs already recorded are kept as they are.")
    args = parser.parse_args(argv)
    client = None
    if args.claude:
        import anthropic
        client = anthropic.Anthropic(max_retries=0)

    RUNS.mkdir(parents=True, exist_ok=True)
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    index, expected = [], {}
    for s in SCENARIOS:
        out = RUNS / f"{s['name']}.jsonl"
        if s.get("claude") and client is None:
            if not out.exists():
                raise SystemExit(f"{out.name} has never been recorded: run with --claude once")
            text = out.read_text(encoding="utf-8")  # a model's run can't be re-made for free
        else:
            text = record_one(s, client if s.get("claude") else None)
        home = str(Path.home())
        for leak in (home, home.replace("\\", "\\\\"), Path.home().name):
            if leak in text:
                at = text.index(leak)
                raise SystemExit(f"refusing to write {s['name']}: machine path near "
                                 f"{text[max(0, at - 60):at + 60]!r}")
        out.write_text(text, encoding="utf-8")
        index.append({k: s[k] for k in ("name", "title", "summary")} | {"file": out.name})
        expected[s["name"]] = [state for _, state in fold(load_events(out))]
    (RUNS / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    FIXTURE.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
    print(f"recorded {len(index)} runs into {RUNS.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
