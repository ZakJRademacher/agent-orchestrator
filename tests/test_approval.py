"""How we know the human approval checkpoint works.

A high-risk call must pause the run before the tool runs, run exactly once
when approved, never run when denied, and refuse a decision meant for a
different call. The pause must survive a restart (Redis).
"""

import fakeredis
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from orchestrator.graph import build_graph
from orchestrator.redis_saver import RedisSaver
from orchestrator.registry import ToolError, ToolInput, ToolRegistry, registry_actor


class PathInput(ToolInput):
    path: str


def make_registry(log):
    reg = ToolRegistry()

    @reg.tool(PathInput)
    def read_file(args: PathInput) -> str:
        """Read a file."""
        log.append(("read", args.path))
        return "contents"

    @reg.tool(PathInput, risk="high")
    def delete_file(args: PathInput) -> str:
        """Delete a file."""
        log.append(("delete", args.path))
        return "deleted"

    return reg


def precheck(reg):
    def check(call):
        try:
            reg.validate(call["tool"], call.get("args", {}))
        except ToolError as e:
            return str(e)
        return None
    return check


def reflector(state):
    last = state["results"][-1]
    if not last["ok"]:
        return "replan"
    return "done" if state["step_index"] >= len(state["plan"]) else "continue"


def agent(plans, log, saver=None):
    """plans: a list of plans the planner hands out, one per (re)plan."""
    reg = make_registry(log)
    queue = list(plans)
    planned = []

    def planner(goal, results):
        planned.append(list(results))
        return queue.pop(0) if queue else []

    graph = build_graph(planner, registry_actor(reg), reflector,
                        checkpointer=saver or InMemorySaver(),
                        needs_approval=reg.is_high_risk, precheck=precheck(reg))
    return graph, planned


CFG = {"configurable": {"thread_id": "run-1"}}
DELETE = {"tool": "delete_file", "args": {"path": "old.txt"}}
READ = {"tool": "read_file", "args": {"path": "notes.txt"}}


def pending_request(out):
    (intr,) = out["__interrupt__"]
    return intr.value


def test_low_risk_calls_run_without_asking():
    log = []
    graph, _ = agent([[READ]], log)
    out = graph.invoke({"goal": "read"}, CFG)
    assert "__interrupt__" not in out
    assert log == [("read", "notes.txt")]


def test_high_risk_call_pauses_before_the_tool_runs():
    log = []
    graph, _ = agent([[READ, DELETE]], log)
    out = graph.invoke({"goal": "tidy"}, CFG)

    request = pending_request(out)
    assert request["tool"] == "delete_file" and request["args"] == {"path": "old.txt"}
    assert log == [("read", "notes.txt")]  # the delete has NOT happened
    assert graph.get_state(CFG).next == ("act",)


def test_approved_call_runs_exactly_once_and_records_who_approved():
    log = []
    graph, _ = agent([[DELETE]], log)
    request = pending_request(graph.invoke({"goal": "tidy"}, CFG))

    final = graph.invoke(Command(resume={"call_id": request["call_id"], "approved": True,
                                         "by": "zak"}), CFG)
    assert log == [("delete", "old.txt")]
    assert final["results"][-1]["approved_by"] == "zak"
    assert final["verdict"] == "done"


def test_denied_call_never_runs_and_forces_a_replan():
    log = []
    graph, planned = agent([[DELETE], [READ]], log)
    request = pending_request(graph.invoke({"goal": "tidy"}, CFG))

    final = graph.invoke(Command(resume={"call_id": request["call_id"], "approved": False,
                                         "by": "zak", "note": "keep it"}), CFG)
    assert ("delete", "old.txt") not in log
    assert len(planned) == 2  # went back to plan
    assert planned[1][0]["output"] == "denied by zak: keep it"
    assert final["results"][-1]["step"] == READ


@pytest.mark.parametrize("bad", [
    {"call_id": "not-this-one", "approved": True, "by": "zak"},  # another call's approval
    {"approved": True, "by": "zak"},                               # no call id
    {"call_id": None, "approved": "yes", "by": "zak"},             # not a real boolean
    {"call_id": None, "approved": True, "by": ""},                 # nobody signed it
    {"call_id": None, "approved": True, "by": "zak", "sudo": 1},   # unexpected field
])
def test_bad_decisions_are_refused_asked_again_and_nothing_runs(bad):
    log = []
    graph, _ = agent([[DELETE]], log)
    request = pending_request(graph.invoke({"goal": "tidy"}, CFG))
    if bad.get("call_id", "") is None:
        bad = {**bad, "call_id": request["call_id"]}

    out = graph.invoke(Command(resume=bad), CFG)
    again = pending_request(out)  # asked again, with the reason
    assert again["call_id"] == request["call_id"] and again["error"]
    assert log == []


def test_a_call_with_bad_arguments_fails_without_bothering_a_human():
    log = []
    graph, _ = agent([[{"tool": "delete_file", "args": {"paht": "typo"}}]], log)
    out = graph.invoke({"goal": "tidy", "max_iterations": 3}, CFG)
    assert "__interrupt__" not in out
    assert "invalid input" in out["results"][0]["output"]
    assert log == []


def test_an_approval_survives_a_restart():
    server = fakeredis.FakeServer()
    log = []
    graph, _ = agent([[DELETE]], log, RedisSaver(fakeredis.FakeRedis(server=server)))
    request = pending_request(graph.invoke({"goal": "tidy"}, CFG))
    del graph  # the process that asked is gone

    later, _ = agent([], log, RedisSaver(fakeredis.FakeRedis(server=server)))
    final = later.invoke(Command(resume={"call_id": request["call_id"], "approved": True,
                                         "by": "zak"}), CFG)
    assert log == [("delete", "old.txt")]
    assert final["verdict"] == "done"


def test_approvals_require_a_checkpointer():
    reg = make_registry([])
    with pytest.raises(ValueError, match="checkpointer"):
        build_graph(lambda g, r: [], registry_actor(reg), reflector,
                    needs_approval=reg.is_high_risk)


# ---------- guards before acting ---------------------------------------------

def test_empty_plan_ends_the_run_without_acting():
    log = []
    graph, _ = agent([[]], log)
    final = graph.invoke({"goal": "nothing to do"}, CFG)
    assert final["stop_reason"] == "planner returned no steps"
    assert final.get("results", []) == [] and log == []


def test_zero_iteration_budget_never_acts():
    log = []
    graph, _ = agent([[READ]], log)
    graph.invoke({"goal": "read", "max_iterations": 0}, CFG)
    assert log == []


def test_after_a_refused_decision_the_run_can_still_be_approved():
    log = []
    graph, _ = agent([[DELETE]], log)
    request = pending_request(graph.invoke({"goal": "tidy"}, CFG))
    graph.invoke(Command(resume={"call_id": "wrong", "approved": True, "by": "zak"}), CFG)
    graph.invoke(Command(resume={"call_id": request["call_id"], "approved": "y", "by": "zak"}), CFG)

    final = graph.invoke(Command(resume={"call_id": request["call_id"], "approved": True,
                                         "by": "zak"}), CFG)
    assert log == [("delete", "old.txt")]
    assert final["verdict"] == "done"


def test_resuming_the_same_pause_twice_runs_the_tool_once():
    """Two resumes of one paused checkpoint (a race, or re-running from history)."""
    server = fakeredis.FakeServer()
    saver = RedisSaver(fakeredis.FakeRedis(server=server))
    log = []
    graph, _ = agent([[DELETE]], log, saver)
    request = pending_request(graph.invoke({"goal": "tidy"}, CFG))
    paused = graph.get_state(CFG).config  # pinned to the paused checkpoint
    ok = {"call_id": request["call_id"], "approved": True, "by": "zak"}

    graph.invoke(Command(resume=ok), paused)
    # A second process, sharing only Redis, resumes the same pause.
    other, _ = agent([], log, RedisSaver(fakeredis.FakeRedis(server=server)))
    second = other.invoke(Command(resume=ok), paused)
    assert log == [("delete", "old.txt")]
    assert "already" in second["results"][-1]["output"]


def test_an_approval_from_another_thread_is_not_accepted():
    log = []
    saver = InMemorySaver()
    graph, _ = agent([[DELETE], [DELETE]], log, saver)
    other = {"configurable": {"thread_id": "run-2"}}
    req_1 = pending_request(graph.invoke({"goal": "tidy"}, CFG))
    req_2 = pending_request(graph.invoke({"goal": "tidy"}, other))
    assert req_1["call_id"] != req_2["call_id"]


def test_an_unknown_tool_fails_the_step_instead_of_crashing():
    log = []
    graph, _ = agent([[{"tool": "launch", "args": {}}]], log)
    out = graph.invoke({"goal": "x", "max_iterations": 2}, CFG)
    assert "unknown tool" in out["results"][0]["output"]
