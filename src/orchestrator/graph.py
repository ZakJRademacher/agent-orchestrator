"""The plan -> act -> reflect graph.

    START -> plan -> act -> reflect --(router)--> act | plan | END

Each node takes its "brain" as a plain function, so tests can pass fakes and
a real model can be plugged in later without changing the wiring.
"""

from typing import Callable, Literal

from langgraph.graph import END, START, StateGraph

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
    if state["verdict"] == "done":
        return "end"
    if state["verdict"] == "replan":
        return "plan"
    if state["step_index"] < len(state["plan"]):
        return "act"
    return "plan"  # "continue", but the plan ran out before the goal was met


def build_graph(planner: Planner, actor: Actor, reflector: Reflector, *, checkpointer=None):
    """Wire the three nodes together and return a compiled, runnable graph.

    With a checkpointer (for example RedisSaver), the state is saved after every
    step, so a run can be paused and resumed by its `thread_id`.
    """

    def plan(state: AgentState) -> dict:
        steps = planner(state["goal"], state.get("results", []))
        return {"plan": steps, "step_index": 0}

    def act(state: AgentState) -> dict:
        step = state["plan"][state["step_index"]]
        return {
            "results": [actor(step)],  # appended, thanks to the reducer
            "step_index": state["step_index"] + 1,
            "iterations": state.get("iterations", 0) + 1,
        }

    def reflect(state: AgentState) -> dict:
        return {"verdict": reflector(state)}

    graph = StateGraph(AgentState)
    graph.add_node("plan", plan)
    graph.add_node("act", act)
    graph.add_node("reflect", reflect)

    graph.add_edge(START, "plan")
    graph.add_edge("plan", "act")
    graph.add_edge("act", "reflect")
    graph.add_conditional_edges(
        "reflect", route_after_reflect, {"act": "act", "plan": "plan", "end": END}
    )
    return graph.compile(checkpointer=checkpointer)
