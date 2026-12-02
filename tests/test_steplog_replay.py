"""How we know the step log and replay work.

The log must record every node run in order (with timing, crashes and
approval pauses), rebuild the same state the graph ended with, and let a run
be re-run with recorded tool outputs so no tool runs twice.
"""

import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from orchestrator.graph import build_graph
from orchestrator.registry import ToolInput, ToolRegistry, registry_actor
from orchestrator.replay import (
    ReplayMismatch, first_failure, fold, load_events, main, rerun, timeline,
)
from orchestrator.steplog import StepLogger, redact


def c(tool, **args):
    return {"tool": tool, "args": args}


def reflector(state):
    if not state["results"][-1]["ok"]:
        return "replan"
    return "done" if state["step_index"] >= len(state["plan"]) else "continue"


class CountingActor:
    """Fails 'flaky' the first time, succeeds at everything else; counts real runs."""

    def __init__(self):
        self.runs = 0
        self.seen = set()

    def __call__(self, call):
        self.runs += 1
        if call["tool"] == "flaky" and "flaky" not in self.seen:
            self.seen.add("flaky")
            return {"step": call, "ok": False, "output": "timed out"}
        return {"step": call, "ok": True, "output": f"did {call['tool']}"}


def scripted_planner(*plans):
    queue = list(plans)
    return lambda goal, results: queue.pop(0) if queue else []


CFG = {"configurable": {"thread_id": "run-1"}}


@pytest.fixture
def log_path(tmp_path):
    return tmp_path / "logs" / "steps.jsonl"


def logged_run(log_path, planner, actor, start=None, **kw):
    graph = build_graph(planner, actor, reflector, wrap=StepLogger(log_path).wrap,
                        checkpointer=kw.pop("checkpointer", InMemorySaver()), **kw)
    return graph, graph.invoke(start or {"goal": "ship it", "max_iterations": 10}, CFG)


# ---------- logging -----------------------------------------------------------

def test_every_node_run_is_logged_in_order(log_path):
    _, final = logged_run(log_path, scripted_planner([c("a"), c("b")]), CountingActor())
    events = load_events(log_path)

    assert [e["node"] for e in events] == ["plan", "act", "reflect", "act", "reflect"]
    assert [e["seq"] for e in events] == [1, 2, 3, 4, 5]
    assert all(e["run"] == "run-1" and e["event"] == "ok" and e["ms"] >= 0 for e in events)
    assert events[0]["goal"] == "ship it"
    assert events[1]["call"] == c("a")


def test_a_crashing_node_is_logged_with_its_traceback_and_still_raises(log_path):
    def broken_actor(call):
        raise KeyError("missing config")

    with pytest.raises(KeyError):
        logged_run(log_path, scripted_planner([c("a")]), broken_actor)

    crash = load_events(log_path)[-1]
    assert crash["node"] == "act" and crash["event"] == "error"
    assert crash["error"]["type"] == "KeyError"
    assert "broken_actor" in crash["error"]["traceback"]


def test_an_approval_pause_and_its_resume_are_both_logged(log_path):
    graph, out = logged_run(log_path, scripted_planner([c("delete", path="x")]), CountingActor(),
                            needs_approval=lambda call: True)
    call_id = out["__interrupt__"][0].value["call_id"]
    graph.invoke(Command(resume={"call_id": call_id, "approved": True, "by": "zak"}), CFG)

    events = load_events(log_path)
    assert [(e["node"], e["event"]) for e in events] == [
        ("plan", "ok"), ("act", "paused"), ("act", "ok"), ("reflect", "ok"),
    ]
    assert events[1]["interrupt"][0]["call_id"] == call_id
    assert events[2]["update"]["results"][0]["approved_by"] == "zak"


def test_secrets_never_reach_the_log(log_path):
    logged_run(log_path, scripted_planner([c("call_api", url="u", api_key="sk-live-123")]),
               CountingActor())
    assert "sk-live-123" not in log_path.read_text()
    assert redact({"headers": {"Authorization": "Bearer x"}, "n": [{"password": 1}]}) == {
        "headers": {"Authorization": "***"}, "n": [{"password": "***"}]
    }


def test_numbering_continues_when_a_new_logger_opens_the_same_file(log_path):
    logged_run(log_path, scripted_planner([c("a")]), CountingActor())
    logged_run(log_path, scripted_planner([c("b")]), CountingActor())
    seqs = [e["seq"] for e in load_events(log_path)]
    assert seqs == list(range(1, len(seqs) + 1))


# ---------- reading the log back ---------------------------------------------

def test_fold_rebuilds_the_final_state_from_the_log_alone(log_path):
    planner = scripted_planner([c("flaky")], [c("flaky"), c("b")])
    _, final = logged_run(log_path, planner, CountingActor())

    rebuilt = fold(load_events(log_path))[-1][1]
    for key in ("plan", "step_index", "results", "verdict", "iterations"):
        assert rebuilt[key] == final[key], key


def test_timeline_and_first_failure_point_at_the_broken_step(log_path):
    planner = scripted_planner([c("flaky", n=1)], [c("flaky", n=1)])
    logged_run(log_path, planner, CountingActor())
    events = load_events(log_path)

    failure = first_failure(events)
    assert failure["node"] == "act" and failure["seq"] == 2
    lines = timeline(events)
    assert "flaky(n=1) -> FAILED: timed out" in lines[1]
    assert lines[-1].endswith("verdict: done")


def test_cli_prints_the_timeline_and_the_failure(log_path, capsys):
    logged_run(log_path, scripted_planner([c("flaky")], [c("b")]), CountingActor())
    assert main([str(log_path), "--run", "run-1"]) == 0
    out = capsys.readouterr().out
    assert "plan: flaky()" in out and "First failure: step #2" in out


# ---------- re-running with recorded tools -----------------------------------

def test_rerun_reproduces_the_run_without_running_any_tool(log_path):
    actor = CountingActor()
    planner_plans = ([c("flaky")], [c("flaky"), c("b")])
    _, final = logged_run(log_path, scripted_planner(*planner_plans), actor)
    runs_before = actor.runs

    again = rerun(load_events(log_path), scripted_planner(*planner_plans), reflector)
    assert again["results"] == final["results"]
    assert actor.runs == runs_before  # nothing ran for real


def test_rerun_with_changed_logic_stops_at_a_call_it_never_recorded(log_path):
    logged_run(log_path, scripted_planner([c("a")]), CountingActor())
    with pytest.raises(ReplayMismatch, match="never_ran"):
        rerun(load_events(log_path), scripted_planner([c("never_ran")]), reflector)


def test_events_are_plain_json(log_path):
    logged_run(log_path, scripted_planner([c("a")]), CountingActor())
    for line in log_path.read_text().splitlines():
        json.loads(line)


def test_rerun_matches_calls_whose_secrets_were_redacted(log_path):
    plan = [c("call_api", url="u", api_key="sk-live-123")]
    logged_run(log_path, scripted_planner(plan), CountingActor())
    again = rerun(load_events(log_path), scripted_planner(plan), reflector)
    assert again["verdict"] == "done"


@pytest.mark.parametrize("text", [
    "401 for key sk-live-abcdef123456",
    "sent Authorization: Bearer eyJhbGciOi.payload.sig",
    "login failed: password=hunter2 for user zak",
    'config {"api_key": "abc123xyz"}',
])
def test_secrets_inside_free_text_are_masked(text):
    masked = redact({"output": text})["output"]
    for secret in ("sk-live-abcdef123456", "eyJhbGciOi", "hunter2", "abc123xyz"):
        assert secret not in masked


def test_a_crash_message_with_a_secret_is_masked_in_the_log(log_path):
    def leaky_actor(call):
        raise RuntimeError("upstream rejected token=tok_9f8e7d6c5b")

    with pytest.raises(RuntimeError):
        logged_run(log_path, scripted_planner([c("a")]), leaky_actor)
    assert "tok_9f8e7d6c5b" not in log_path.read_text()


def test_folded_states_start_from_the_recorded_goal(log_path):
    logged_run(log_path, scripted_planner([c("a")]), CountingActor())
    first_state = fold(load_events(log_path))[0][1]
    assert first_state["goal"] == "ship it" and first_state["max_iterations"] == 10
