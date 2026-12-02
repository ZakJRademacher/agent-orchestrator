"""The plan -> act -> reflect graph.

    START -> plan --> act -> reflect --(router)--> act | plan | END
                 `--> END (no steps, or the cap is reached)

Each node takes its "brain" as a plain function, so tests can pass fakes and
a real model can be plugged in later without changing the wiring.
"""

from typing import Callable, Literal

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from orchestrator.approval import ApprovalError, approval_request, parse_decision

from orchestrator.state import AgentState, StepResult, ToolCall, Verdict

Planner = Callable[[str, list[StepResult]], list[ToolCall]]  # (goal, results so far) -> steps
Actor = Callable[[ToolCall], StepResult]                      # (one step) -> its result
Reflector = Callable[[AgentState], Verdict]              # (whole state) -> verdict

DEFAULT_MAX_ITERATIONS = 10


def route_after_reflect(state: AgentState) -> Literal["act", "plan", "end"]:
    """Decide where the agent goes after reflecting on the last step.

    The iteration cap is checked first, so no verdict can keep a run going.
    """
    if state.get("iterations", 0) >= state.get("max_iterations", DEFAULT_MAX_ITERATIONS):
        return "end"
    if state.get("results") and state["results"][-1].get("denied"):
        return "plan"  # a human said no: never carry on with the same plan
    if state["verdict"] == "done":
        return "end"
    if state["verdict"] == "replan":
        return "plan"
    if state["step_index"] < len(state["plan"]):
        return "act"
    return "plan"  # "continue", but the plan ran out before the goal was met


def route_after_plan(state: AgentState) -> Literal["act", "end"]:
    """Only act if there is a step to run and the cap allows it."""
    if not state["plan"]:
        return "end"
    if state.get("iterations", 0) >= state.get("max_iterations", DEFAULT_MAX_ITERATIONS):
        return "end"
    return "act"


def build_graph(planner: Planner, actor: Actor, reflector: Reflector, *, checkpointer=None,
                needs_approval: Callable[[ToolCall], bool] | None = None,
                precheck: Callable[[ToolCall], str | None] | None = None,
                wrap: Callable[[str, Callable], Callable] | None = None):
    """Wire the three nodes together and return a compiled, runnable graph.

    checkpointer    saves state after every step (e.g. RedisSaver); required
                    for approvals, since a paused run resumes from it.
    needs_approval  says which calls must wait for a human.
    precheck        returns a problem (str) for a call that can't run, so a
                    human is never asked to approve a call that would fail.
    wrap            wraps each node, e.g. with the step logger.
    """
    if needs_approval and checkpointer is None:
        raise ValueError("approvals need a checkpointer to pause and resume the run")

    def plan(state: AgentState) -> dict:
        steps = planner(state["goal"], state.get("results", []))
        update: dict = {"plan": steps, "step_index": 0}
        if not steps:
            update["stop_reason"] = "planner returned no steps"
        return update

    def act(state: AgentState) -> dict:
        # On resume after an approval, LangGraph runs this node again from the
        # top, so nothing before interrupt() may have side effects.
        step = state["plan"][state["step_index"]]
        attempt = state.get("iterations", 0)
        if needs_approval and needs_approval(step):
            problem = precheck(step) if precheck else None
            if problem:
                result = {"step": step, "ok": False, "output": problem}
            else:
                request = approval_request(step, attempt)
                # A bad decision isn't an error that kills the run: ask again,
                # saying what was wrong. Each interrupt() in a node consumes the
                # next resume value, so the loop also replays correctly on resume.
                raw = interrupt(request)
                while True:
                    try:
                        decision = parse_decision(raw, request["call_id"])
                        break
                    except ApprovalError as e:
                        raw = interrupt({**request, "error": str(e)})
                if decision.approved:
                    result = {**actor(step), "approved_by": decision.by}
                else:
                    note = f": {decision.note}" if decision.note else ""
                    result = {"step": step, "ok": False, "denied": True,
                              "output": f"denied by {decision.by}{note}"}
        else:
            result = actor(step)
        return {
            "results": [result],  # appended, thanks to the reducer
            "step_index": state["step_index"] + 1,
            "iterations": attempt + 1,
        }

    def reflect(state: AgentState) -> dict:
        return {"verdict": reflector(state)}

    wrap = wrap or (lambda name, fn: fn)
    graph = StateGraph(AgentState)
    graph.add_node("plan", wrap("plan", plan))
    graph.add_node("act", wrap("act", act))
    graph.add_node("reflect", wrap("reflect", reflect))

    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", route_after_plan, {"act": "act", "end": END})
    graph.add_edge("act", "reflect")
    graph.add_conditional_edges(
        "reflect", route_after_reflect, {"act": "act", "plan": "plan", "end": END}
    )
    return graph.compile(checkpointer=checkpointer)
