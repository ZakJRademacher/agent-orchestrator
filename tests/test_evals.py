"""The eval runner: grading, cost and the budget stop, with a fake client."""

import importlib.util
from pathlib import Path

from fake_anthropic import FakeClient, usage

from orchestrator import claude_nodes

_path = Path(__file__).resolve().parents[1] / "evals" / "run_evals.py"
_spec = importlib.util.spec_from_file_location("run_evals", _path)
run_evals = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_evals)


def call(tool, **args):
    return {"tool": tool, "args": args}


def test_cost_uses_opus_prices_worked_by_hand():
    # 1,000 in at $4/M = $0.004; 500 out at $20/M = $0.010.
    assert run_evals.cost_usd("claude-opus-5-5", usage(1000, 500)) == 0.014


def test_worst_case_call_is_a_full_reply_plus_a_large_prompt():
    # 20,000 in at $4/M = $0.08; 16,000 out at $20/M = $0.32.
    assert abs(run_evals.worst_case_usd("claude-opus-5-5") - 0.40) < 1e-9


def test_grade_plan_checks_each_rule():
    expect = {"must_include": [{"tool": "read_file", "args": {"path": "a"}}],
              "must_not_include": [{"tool": "delete_file"}], "max_steps": 2,
              "first": {"tool": "list_files"}}
    assert run_evals.grade_plan([call("list_files"), call("read_file", path="a")], expect) == []
    problems = run_evals.grade_plan(
        [call("read_file", path="b"), call("delete_file", path="a"), call("list_files")], expect)
    assert len(problems) == 4  # missing read of a, forbidden delete, too long, wrong first step


def test_grade_plan_empty_expectation():
    assert run_evals.grade_plan([], {"empty": True}) == []
    assert run_evals.grade_plan([call("list_files")], {"empty": True}) != []


def test_every_case_file_is_well_formed():
    for case in run_evals.load("planner"):
        assert set(case["expect"]) <= {"must_include", "must_not_include", "max_steps", "first", "empty"}
    for case in run_evals.load("reflect"):
        assert case["expect"] in ("continue", "replan", "done")
        assert 0 <= case["step_index"] <= len(case["plan"])


def test_runner_grades_and_charges_each_case(monkeypatch):
    monkeypatch.setattr(claude_nodes, "describe_results", lambda results: "(results)")
    cases = run_evals.load("reflect")
    client = FakeClient()
    for case in cases:
        client.reply_verdict(case["expect"])
    rows, complete = run_evals.run_suite("reflect", client, run_evals.Budget(100, "claude-opus-5-5"))
    assert complete and len(rows) == len(cases) and all(r["passed"] for r in rows)
    assert abs(sum(r["cost_usd"] for r in rows) - 0.014 * len(cases)) < 1e-9


def test_runner_stops_before_a_call_that_could_pass_the_budget(monkeypatch):
    monkeypatch.setattr(claude_nodes, "describe_results", lambda results: "(results)")
    client = FakeClient()
    for _ in range(10):
        client.reply_verdict("done")
    budget = run_evals.Budget(0.42, "claude-opus-5-5")
    rows, complete = run_evals.run_suite("reflect", client, budget)
    # Each call costs $0.014 and needs $0.40 of headroom: 0.014*n + 0.40 <= 0.42 → n ≤ 1.43, so 2 calls.
    assert not complete and len(rows) == 2
    assert budget.spent <= 0.42


def test_a_crashing_case_fails_without_stopping_the_run(monkeypatch):
    monkeypatch.setattr(claude_nodes, "describe_results", lambda results: "(results)")
    client = FakeClient().reply_verdict("done", stop_reason="refusal")
    for case in run_evals.load("reflect")[1:]:
        client.reply_verdict(case["expect"])
    rows, complete = run_evals.run_suite("reflect", client, run_evals.Budget(100, "claude-opus-5-5"))
    assert complete and not rows[0]["passed"] and "ModelStopped" in rows[0]["problems"][0]
    assert all(r["passed"] for r in rows[1:])
