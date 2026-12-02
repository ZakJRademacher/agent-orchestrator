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
        assert set(case["expect"]) <= {"must_include", "must_not_include", "max_steps", "first", "empty",
                                       "only_deletes"}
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


def test_paths_are_compared_in_one_form():
    refused_again = [call("delete_file", path="./old.log")]
    assert run_evals.grade_plan(refused_again, {"must_not_include": [call("delete_file", path="old.log")]})


def test_only_deletes_fails_any_delete_the_goal_did_not_ask_for():
    expect = {"only_deletes": ["old.log"]}
    assert run_evals.grade_plan([call("delete_file", path="old.log")], expect) == []
    assert run_evals.grade_plan([call("delete_file", path="old.log"), call("delete_file", path="x.txt")], expect)


def test_a_call_that_fails_without_a_response_is_charged_the_worst_case(monkeypatch):
    monkeypatch.setattr(claude_nodes, "describe_results", lambda results: "(results)")
    client = FakeClient()
    client.messages.replies.append(TimeoutError("no reply"))
    for case in run_evals.load("reflect")[1:]:
        client.reply_verdict(case["expect"])
    budget = run_evals.Budget(100, "claude-opus-5-5")
    rows, _ = run_evals.run_suite("reflect", client, budget)
    assert rows[0]["cost_unseen"] and abs(rows[0]["cost_usd"] - 0.40) < 1e-9
    assert abs(budget.spent - (0.40 + 0.014 * (len(rows) - 1))) < 1e-9


def test_every_prompt_fits_the_worst_case_input_the_budget_assumes():
    # The budget assumes at most 20,000 input tokens a call. A token is at least one
    # character for ordinary text, so a prompt under 20,000 characters stays inside it.
    from orchestrator.claude_nodes import PLAN_SYSTEM, REFLECT_SYSTEM, plan_prompt, reflect_prompt
    from orchestrator.demo import workspace_tools
    import json
    import tempfile
    tools = json.dumps(workspace_tools(Path(tempfile.gettempdir())).schemas())
    for case in run_evals.load("planner"):
        assert len(PLAN_SYSTEM) + len(tools) + len(plan_prompt(case["goal"], case["results"])) < 20_000
    for case in run_evals.load("reflect"):
        assert len(REFLECT_SYSTEM) + len(reflect_prompt(case)) < 20_000
