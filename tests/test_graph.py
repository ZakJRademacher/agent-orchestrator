"""How we know the plan -> act -> reflect graph works.

No model is called here: each node's "brain" is a small fake function.
"""

import pytest

from orchestrator.graph import build_graph, route_after_reflect


# ---------- fakes -------------------------------------------------------------

def c(name):
    """A tool call with no arguments; the graph doesn't care what the tool is."""
    return {"tool": name, "args": {}}


def tools(results):
    return [r["step"]["tool"] for r in results]


def ok_actor(step):
    return {"step": step, "ok": True, "output": f"did {step}"}


def finished_when_plan_runs_out(state):
    """Reflector: done once every step has run, otherwise keep going."""
    if not state["results"][-1]["ok"]:
        return "replan"
    if state["step_index"] >= len(state["plan"]):
        return "done"
    return "continue"


def node_order(graph, start):
    """Run the graph and list which node ran at each step."""
    order = []
    for update in graph.stream(start, stream_mode="updates"):
        order.extend(update.keys())
    return order


# ---------- the graph's shape -------------------------------------------------

def test_graph_has_plan_act_and_reflect_nodes():
    graph = build_graph(lambda goal, results: [c("a")], ok_actor, finished_when_plan_runs_out)
    assert {"plan", "act", "reflect"} <= set(graph.get_graph().nodes)


# ---------- whole runs --------------------------------------------------------

def test_three_step_plan_runs_each_step_once_in_order():
    graph = build_graph(
        lambda goal, results: [c("a"), c("b"), c("c")], ok_actor, finished_when_plan_runs_out
    )
    start = {"goal": "do three things", "max_iterations": 10}

    assert node_order(graph, start) == [
        "plan", "act", "reflect", "act", "reflect", "act", "reflect",
    ]
    final = graph.invoke(start)
    assert tools(final["results"]) == ["a", "b", "c"]
    assert final["verdict"] == "done"


def test_failed_step_sends_agent_back_to_plan():
    plans = iter([[c("risky way")], [c("safe way")]])
    planner_saw = []

    def planner(goal, results):
        planner_saw.append(list(results))
        return next(plans)

    def actor(step):
        return {"step": step, "ok": step["tool"] == "safe way", "output": ""}

    final = build_graph(planner, actor, finished_when_plan_runs_out).invoke(
        {"goal": "get there", "max_iterations": 10}
    )

    assert len(planner_saw) == 2
    assert planner_saw[1][0]["ok"] is False  # the replan could see what failed
    assert tools(final["results"]) == ["risky way", "safe way"]
    assert final["verdict"] == "done"


def test_iteration_cap_stops_an_agent_that_never_finishes():
    def always_fails(step):
        return {"step": step, "ok": False, "output": "nope"}

    final = build_graph(
        lambda goal, results: [c("try")], always_fails, finished_when_plan_runs_out
    ).invoke({"goal": "impossible", "max_iterations": 4})

    assert final["iterations"] == 4
    assert len(final["results"]) == 4


# ---------- the router on its own --------------------------------------------

def state(verdict, step_index=1, plan_len=3, iterations=1, max_iterations=10, denied=False):
    return {
        "results": [{"step": c("s"), "ok": not denied, "output": "", "denied": denied}],
        "verdict": verdict,
        "plan": ["s"] * plan_len,
        "step_index": step_index,
        "iterations": iterations,
        "max_iterations": max_iterations,
    }


@pytest.mark.parametrize(
    "given, expected",
    [
        (state("continue"), "act"),             # more steps to run
        (state("done"), "end"),                 # reflect says the goal is met
        (state("replan"), "plan"),              # reflect says the plan is wrong
        (state("continue", step_index=3), "plan"),  # steps ran out, goal not met
        (state("continue", iterations=10), "end"),  # cap reached: stop
        (state("replan", iterations=10), "end"),    # cap beats a replan, too
        (state("continue", denied=True), "plan"),   # a human said no: replan
        (state("done", denied=True), "plan"),       # ...even if reflect is happy
    ],
)
def test_route_after_reflect(given, expected):
    assert route_after_reflect(given) == expected
