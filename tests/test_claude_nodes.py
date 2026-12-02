"""The Claude planner and reflector, with a fake client: what is sent, what comes back."""

import pytest
from fake_anthropic import FakeClient

from orchestrator import claude_nodes
from orchestrator.claude_nodes import (
    MODEL, ModelStopped, claude_planner, claude_reflector, describe_results, plan_prompt)
from orchestrator.demo import workspace_tools
from orchestrator.graph import build_graph
from orchestrator.registry import registry_actor


@pytest.fixture
def registry(tmp_path):
    return workspace_tools(tmp_path)


def test_the_tool_calls_in_one_reply_are_the_plan_in_order(registry):
    client = FakeClient().reply_tools(("list_files", {}), ("read_file", {"path": "todo.txt"}),
                                      text="Look first, then read.")
    plan = claude_planner(client, registry)("read my todo list", [])
    assert plan == [{"tool": "list_files", "args": {}},
                    {"tool": "read_file", "args": {"path": "todo.txt"}}]


def test_planner_sends_every_registry_tool_as_a_strict_schema(registry):
    client = FakeClient().reply_tools()
    claude_planner(client, registry)("anything", [])
    kind, sent = client.messages.requests[0]
    assert kind == "create" and sent["model"] == MODEL == "claude-opus-5-5"
    assert sorted(t["name"] for t in sent["tools"]) == ["delete_file", "list_files", "read_file"]
    assert all(t["strict"] and t["input_schema"]["additionalProperties"] is False for t in sent["tools"])
    assert "tool_choice" not in sent  # forcing a tool returns a 400 on this model


def test_a_reply_with_no_tool_calls_is_an_empty_plan(registry):
    client = FakeClient().reply_tools(text="The goal is already met.")
    assert claude_planner(client, registry)("read todo.txt", []) == []


@pytest.mark.parametrize("stop", ["max_tokens", "refusal", "model_context_window_exceeded", "pause_turn"])
def test_a_reply_that_did_not_finish_is_never_used(registry, stop, monkeypatch):
    client = FakeClient().reply_tools(("delete_file", {"path": "a"}), stop_reason=stop)
    with pytest.raises(ModelStopped):
        claude_planner(client, registry)("x", [])
    monkeypatch.setattr(claude_nodes, "describe_results", lambda results: "(results)")
    client = FakeClient().reply_verdict("done", stop_reason=stop)
    with pytest.raises(ModelStopped):
        claude_reflector(client)({"goal": "g", "plan": [], "step_index": 0, "results": []})


def test_planner_reports_every_response_for_cost_tracking(registry):
    seen = []
    client = FakeClient().reply_tools(("list_files", {}))
    claude_planner(client, registry, on_response=seen.append)("x", [])
    assert len(seen) == 1 and seen[0].usage.output_tokens == 500


def test_first_plan_prompt_says_nothing_has_happened():
    assert plan_prompt("tidy up", []) == "Goal: tidy up\n\nWhat has happened so far:\nNothing yet."


def test_reflector_returns_the_parsed_verdict(monkeypatch):
    monkeypatch.setattr(claude_nodes, "describe_results", lambda results: "(results)")
    client = FakeClient().reply_verdict("replan")
    state = {"goal": "g", "plan": [{"tool": "list_files", "args": {}}], "step_index": 1,
             "results": [{"step": {"tool": "list_files", "args": {}}, "ok": True, "output": "a"}]}
    assert claude_reflector(client)(state) == "replan"
    kind, sent = client.messages.requests[0]
    assert kind == "parse" and sent["output_format"] is claude_nodes.Reflection
    assert "1. list_files() (run)" in sent["messages"][0]["content"]


def test_claude_nodes_drive_the_real_graph(registry, monkeypatch):
    monkeypatch.setattr(claude_nodes, "describe_results", lambda results: "(results)")
    client = (FakeClient()
              .reply_tools(("list_files", {}))   # plan
              .reply_verdict("done"))            # reflect
    graph = build_graph(claude_planner(client, registry), registry_actor(registry),
                        claude_reflector(client))
    out = graph.invoke({"goal": "what's here?", "max_iterations": 4})
    assert out["verdict"] == "done" and out["results"][0]["ok"]


# ---------- describe_results: the contract for the TODO(human) piece ----------

RESULTS = [
    {"step": {"tool": "read_file", "args": {"path": "todo.txt"}}, "ok": True, "output": "ship the demo"},
    {"step": {"tool": "read_file", "args": {"path": "notes.txt"}}, "ok": False,
     "output": "FileNotFoundError: notes.txt"},
    {"step": {"tool": "delete_file", "args": {"path": "old.log"}}, "ok": False, "denied": True,
     "output": "denied by reviewer: keep logs until Friday"},
]


def test_describe_results_names_each_call_and_shows_its_output():
    text = describe_results(RESULTS)
    for name in ("todo.txt", "notes.txt", "old.log", "ship the demo", "keep logs until Friday"):
        assert name in text


def test_describe_results_tells_failed_and_refused_apart():
    lines = describe_results(RESULTS).lower()
    assert "refused" in lines or "denied" in lines
    assert "fail" in lines


def test_describe_results_cuts_very_long_outputs():
    huge = [{"step": {"tool": "read_file", "args": {"path": "big.txt"}}, "ok": True, "output": "x" * 50_000}]
    assert len(describe_results(huge)) < 5_000


def test_demo_with_claude_pauses_for_the_delete_and_runs_it_once_approved(tmp_path, monkeypatch):
    from orchestrator.demo import run
    monkeypatch.setattr(claude_nodes, "describe_results", lambda results: "(results)")
    monkeypatch.delenv("REDIS_URL", raising=False)
    client = (FakeClient()
              .reply_tools(("list_files", {}))                  # plan: look first
              .reply_verdict("replan")                          # the listing alone isn't the goal
              .reply_tools(("delete_file", {"path": "old.log"}))  # plan: delete the log
              .reply_verdict("done"))
    lines = []
    run("y", tmp_path, out=lines.append, client=client, goal="delete the log files")
    assert any("Approval needed: delete_file" in line for line in lines)
    assert not (tmp_path / "old.log").exists() and (tmp_path / "todo.txt").exists()
    assert client.messages.replies == []  # every queued reply was used
