"""A runnable demo: a scripted "tidy the workspace" agent that uses every part.

    python -m orchestrator.demo              # asks you to approve the delete
    python -m orchestrator.demo --approve    # or decide up front
    python -m orchestrator.demo --deny

It uses a scripted planner (no model, no cost), typed tools sandboxed to a
temporary folder, Redis memory (fakeredis unless REDIS_URL is set), a pause
for approval before the delete, and prints the replayed step log at the end.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import uuid
from pathlib import Path

from langgraph.types import Command

from orchestrator.graph import build_graph
from orchestrator.redis_saver import RedisSaver
from orchestrator.registry import ToolError, ToolInput, ToolRegistry, registry_actor
from orchestrator.replay import load_events, timeline
from orchestrator.steplog import StepLogger


class PathInput(ToolInput):
    path: str


class NoInput(ToolInput):
    pass


def workspace_tools(root: Path) -> ToolRegistry:
    """File tools that can only touch files inside `root`."""
    root = root.resolve()
    reg = ToolRegistry()

    def inside(path: str) -> Path:
        target = (root / path).resolve()
        if not target.is_relative_to(root):
            raise PermissionError(f"{path!r} is outside the workspace")
        return target

    @reg.tool(NoInput)
    def list_files(args: NoInput) -> str:
        """List the files in the workspace."""
        return ", ".join(sorted(p.name for p in root.iterdir())) or "(empty)"

    @reg.tool(PathInput)
    def read_file(args: PathInput) -> str:
        """Read one file from the workspace."""
        return inside(args.path).read_text(encoding="utf-8")

    @reg.tool(PathInput, risk="high")
    def delete_file(args: PathInput) -> str:
        """Delete one file from the workspace. Cannot be undone."""
        target = inside(args.path)
        target.unlink()
        return f"deleted {args.path}"

    return reg


def precheck_with(reg: ToolRegistry):
    def check(call):
        try:
            reg.validate(call["tool"], call.get("args", {}))
        except ToolError as e:
            return str(e)
        return None
    return check


def scripted_planner(goal, results):
    """Stands in for a model: one fixed plan, then a cleanup-free retry if denied."""
    if not results:
        return [
            {"tool": "list_files", "args": {}},
            {"tool": "read_file", "args": {"path": "todo.txt"}},
            {"tool": "delete_file", "args": {"path": "old.log"}},
        ]
    if results[-1].get("denied"):
        return [{"tool": "list_files", "args": {}}]  # leave the file, just report
    return []


def reflector(state):
    if not state["results"][-1]["ok"] and not state["results"][-1].get("denied"):
        return "replan"
    return "done" if state["step_index"] >= len(state["plan"]) else "continue"


def redis_client():
    if os.environ.get("REDIS_URL"):
        import redis
        return redis.Redis.from_url(os.environ["REDIS_URL"])
    import fakeredis
    return fakeredis.FakeRedis()


def run(decision: str | None, workdir: Path, out=print, ask=input, *, client=None,
        goal: str = "tidy the workspace", log_path: Path | None = None) -> dict:
    """Run the demo. With an anthropic client, Claude plans and reflects instead of the script.

    The step log lives outside the workspace (next to it by default), so the
    agent can neither see its own audit log nor delete it.
    """
    (workdir / "todo.txt").write_text("ship the demo", encoding="utf-8")
    (workdir / "old.log").write_text("stale", encoding="utf-8")
    reg = workspace_tools(workdir)
    log_path = log_path or workdir.parent / f"{workdir.name}-logs" / "steps.jsonl"
    if log_path.resolve().is_relative_to(workdir.resolve()):
        raise ValueError("the step log must be outside the agent's workspace")

    if client is None:
        planner, reflect = scripted_planner, reflector
    else:
        from .claude_nodes import claude_planner, claude_reflector
        planner, reflect = claude_planner(client, reg), claude_reflector(client)

    graph = build_graph(
        planner, registry_actor(reg), reflect,
        checkpointer=RedisSaver(redis_client(), prefix="demo"),
        needs_approval=reg.is_high_risk, precheck=precheck_with(reg),
        wrap=StepLogger(log_path).wrap,
    )
    config = {"configurable": {"thread_id": f"demo-{uuid.uuid4().hex[:8]}"}}
    result = graph.invoke({"goal": goal, "max_iterations": 8}, config)

    while "__interrupt__" in result:
        request = result["__interrupt__"][0].value
        out(f"\nApproval needed: {request['tool']}({request['args']})  [call {request['call_id']}]")
        answer = decision or ask("Approve? [y/N] ").strip().lower()
        approved = answer in ("y", "yes", "approve")
        result = graph.invoke(Command(resume={"call_id": request["call_id"],
                                              "approved": approved, "by": "demo-user"}), config)

    out("\nStep log, replayed:")
    for line in timeline(load_events(log_path)):
        out("  " + line)
    out(f"\nFiles left: {', '.join(sorted(p.name for p in workdir.iterdir() if p.is_file()))}")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--approve", action="store_const", const="y", dest="decision",
                       help="answer yes to every approval (the demo's own temporary folder only)")
    group.add_argument("--deny", action="store_const", const="n", dest="decision",
                       help="answer no to every approval")
    parser.add_argument("--claude", action="store_true",
                        help="plan and reflect with Claude (needs ANTHROPIC_API_KEY; costs a few cents)")
    parser.add_argument("--goal", help="what to ask for (default: tidy the workspace; "
                        "with --claude: delete the log files in the workspace)")
    args = parser.parse_args(argv)
    if args.goal and not args.claude:
        parser.error("--goal needs --claude: the scripted planner always runs the same plan")
    goal = args.goal or ("delete the log files in the workspace" if args.claude else "tidy the workspace")
    client = None
    if args.claude:
        import anthropic
        client = anthropic.Anthropic()
    with tempfile.TemporaryDirectory() as tmp:
        workspace = Path(tmp) / "workspace"
        workspace.mkdir()
        run(args.decision, workspace, client=client, goal=goal,
            log_path=Path(tmp) / "logs" / "steps.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
