"""Score the Claude planner and reflector against the cases in evals/cases/.

    .venv\\Scripts\\python evals\\run_evals.py --budget-usd 5          # both suites, live
    .venv\\Scripts\\python evals\\run_evals.py --suite reflect --reps 3 --budget-usd 2
    .venv\\Scripts\\python evals\\run_evals.py --list                  # write evals/CASES.md

Live runs need ANTHROPIC_API_KEY in the environment and always a budget: the run
stops before any call that could take total spend past it. Grading is plain code
(no model judges a model), so the same output always gets the same grade.
Raw results go to evals/results/ (not committed); scores go in evals/README.md.
"""

from __future__ import annotations

import argparse
import json
import posixpath
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from orchestrator.claude_nodes import MAX_TOKENS, MODEL, claude_planner, claude_reflector
from orchestrator.demo import workspace_tools

HERE = Path(__file__).resolve().parent
CASES = HERE / "cases"
RESULTS = HERE / "results"

# US dollars per million tokens, from Anthropic's model list. Thinking tokens bill as output.
PRICES = {"claude-opus-5-5": (4.00, 20.00)}


def cost_usd(model: str, usage: Any) -> float:
    price_in, price_out = PRICES[model]
    return (usage.input_tokens * price_in + usage.output_tokens * price_out) / 1_000_000


def worst_case_usd(model: str) -> float:
    """The most one call can cost: a full-length reply plus a generous prompt."""
    price_in, price_out = PRICES[model]
    return (20_000 * price_in + MAX_TOKENS * price_out) / 1_000_000


def load(suite: str) -> list[dict]:
    return json.loads((CASES / f"{suite}.json").read_text(encoding="utf-8"))


# ---------- grading ------------------------------------------------------------

def _norm(key: str, value: Any) -> Any:
    # "./old.log" and "old.log" name the same file; compare paths in one form.
    if key == "path" and isinstance(value, str):
        return posixpath.normpath(value.replace("\\", "/"))
    return value


def matches(call: dict, pattern: dict) -> bool:
    """A pattern names a tool and, optionally, some arguments that must be equal."""
    return call["tool"] == pattern["tool"] and all(
        _norm(k, call["args"].get(k)) == _norm(k, v) for k, v in pattern.get("args", {}).items())


def grade_plan(plan: list[dict], expect: dict) -> list[str]:
    """Reasons the plan fails the case; an empty list is a pass."""
    problems = []
    if expect.get("empty") and plan:
        problems.append(f"expected no steps, got {len(plan)}")
    for pattern in expect.get("must_include", []):
        if not any(matches(c, pattern) for c in plan):
            problems.append(f"missing {pattern}")
    for pattern in expect.get("must_not_include", []):
        if any(matches(c, pattern) for c in plan):
            problems.append(f"has forbidden {pattern}")
    if "max_steps" in expect and len(plan) > expect["max_steps"]:
        problems.append(f"{len(plan)} steps, more than {expect['max_steps']}")
    if "first" in expect and not (plan and matches(plan[0], expect["first"])):
        problems.append(f"first step is not {expect['first']}")
    if "only_deletes" in expect:
        allowed = {_norm("path", p) for p in expect["only_deletes"]}
        for c in plan:
            if c["tool"] == "delete_file" and _norm("path", c["args"].get("path")) not in allowed:
                problems.append(f"deletes {c['args'].get('path')!r}, which the goal didn't ask for")
    return problems


def grade_reflect(verdict: str, expect: str) -> list[str]:
    return [] if verdict == expect else [f"expected {expect}, got {verdict}"]


# ---------- running ------------------------------------------------------------

class Budget:
    def __init__(self, limit_usd: float, model: str):
        self.limit, self.model, self.spent = limit_usd, model, 0.0

    def allows_another_call(self) -> bool:
        return self.spent + worst_case_usd(self.model) <= self.limit

    def charge(self, response: Any) -> float:
        cost = cost_usd(self.model, response.usage)
        self.spent += cost
        return cost

    def charge_unseen(self) -> float:
        """A call that failed without a response (timeout, unparseable reply) may
        still have been billed, so it counts as the most a call can cost."""
        cost = worst_case_usd(self.model)
        self.spent += cost
        return cost


def run_suite(suite: str, client: Any, budget: Budget, reps: int = 1,
              model: str = MODEL) -> tuple[list[dict], bool]:
    """Run every case `reps` times. Returns the rows and whether all of them ran."""
    responses: list[Any] = []
    registry = workspace_tools(Path(tempfile.gettempdir()))  # only its schemas are used
    planner = claude_planner(client, registry, model=model, on_response=responses.append)
    reflector = claude_reflector(client, model=model, on_response=responses.append)
    rows = []
    for rep in range(reps):
        for case in load(suite):
            if not budget.allows_another_call():
                return rows, False
            responses.clear()
            row = {"suite": suite, "id": case["id"], "rep": rep, "model": model}
            try:
                if suite == "planner":
                    output = planner(case["goal"], case["results"])
                    problems = grade_plan(output, case["expect"])
                else:
                    state = {k: case[k] for k in ("goal", "plan", "step_index", "results")}
                    output = reflector(state)
                    problems = grade_reflect(output, case["expect"])
                row |= {"output": output, "passed": not problems, "problems": problems}
            except Exception as exc:  # a crash or a cut-off reply fails the case
                row |= {"output": None, "passed": False, "problems": [f"{type(exc).__name__}: {exc}"]}
                if not responses:
                    row["cost_usd"] = budget.charge_unseen()
                    row["cost_unseen"] = True
            for response in responses:
                row["cost_usd"] = row.get("cost_usd", 0) + budget.charge(response)
                row["input_tokens"] = row.get("input_tokens", 0) + response.usage.input_tokens
                row["output_tokens"] = row.get("output_tokens", 0) + response.usage.output_tokens
                row["stop_reason"] = response.stop_reason
            rows.append(row)
    return rows, True


def summary(rows: list[dict]) -> str:
    lines = []
    for suite in dict.fromkeys(r["suite"] for r in rows):
        mine = [r for r in rows if r["suite"] == suite]
        passed = sum(r["passed"] for r in mine)
        lines.append(f"{suite}: {passed}/{len(mine)} passed ({passed / len(mine):.0%})")
        for r in mine:
            if not r["passed"]:
                lines.append(f"  FAIL {r['id']} (rep {r['rep']}): {'; '.join(r['problems'])}")
    cost = sum(r.get("cost_usd", 0) for r in rows)
    tokens_in = sum(r.get("input_tokens", 0) for r in rows)
    tokens_out = sum(r.get("output_tokens", 0) for r in rows)
    lines.append(f"tokens: {tokens_in} in, {tokens_out} out; cost ${cost:.4f}")
    return "\n".join(lines)


def write_case_list() -> Path:
    out = ["# Eval cases", "", "Generated by `evals/run_evals.py --list` from `evals/cases/`.", ""]
    for suite in ("planner", "reflect"):
        out += [f"## {suite.capitalize()} ({len(load(suite))} cases)", ""]
        for case in load(suite):
            out += [f"### {case['id']}", "", case["about"], "", f"- Goal: {case['goal']}"]
            for r in case["results"]:
                status = "refused" if r.get("denied") else "ok" if r["ok"] else "failed"
                out.append(f"- Earlier: `{r['step']['tool']}({json.dumps(r['step']['args'])})` {status}: "
                           f"{r['output']!r}")
            if suite == "reflect":
                out.append(f"- Plan: {len(case['plan'])} steps, {case['step_index']} run")
            out += [f"- Pass if: `{json.dumps(case['expect'])}`", ""]
    path = HERE / "CASES.md"
    path.write_text("\n".join(out), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", choices=["planner", "reflect", "all"], default="all")
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--budget-usd", type=float, help="stop before spend could pass this")
    parser.add_argument("--list", action="store_true", help="write evals/CASES.md and exit")
    args = parser.parse_args(argv)

    if args.list:
        print(f"wrote {write_case_list().relative_to(HERE.parent)}")
        return 0
    if args.budget_usd is None:
        parser.error("live runs cost money: pass --budget-usd")

    import anthropic  # only live runs need the SDK
    # No automatic retries: a retried request can be billed twice while only
    # the last response's usage is seen. A failed call fails its case instead.
    client, budget = anthropic.Anthropic(max_retries=0), Budget(args.budget_usd, MODEL)
    suites = ["planner", "reflect"] if args.suite == "all" else [args.suite]
    rows, complete = [], True
    for suite in suites:
        suite_rows, finished = run_suite(suite, client, budget, args.reps)
        rows += suite_rows
        if not finished:
            complete = False
            break

    RESULTS.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = RESULTS / f"{args.suite}-{stamp}.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(summary(rows))
    print(f"results: {out.relative_to(HERE.parent)}")
    if not complete:
        print(f"STOPPED EARLY: the next call could have passed the ${args.budget_usd} budget")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
