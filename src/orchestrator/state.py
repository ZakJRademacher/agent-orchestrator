"""The agent's state: everything the graph passes from one node to the next."""

import operator
from typing import Annotated, Literal, NotRequired, TypedDict

Verdict = Literal["continue", "replan", "done"]


class ToolCall(TypedDict):
    tool: str      # a name in the tool registry
    args: dict     # checked against that tool's input model before it runs


class StepResult(TypedDict):
    step: ToolCall  # which plan step ran
    ok: bool        # did it succeed?
    output: str     # what it produced (or why it failed)
    denied: NotRequired[bool]        # a human refused this call
    approved_by: NotRequired[str]    # who approved a high-risk call


class AgentState(TypedDict, total=False):
    goal: str                  # what the user asked for
    plan: list[ToolCall]       # the current list of steps
    step_index: int            # the next step to run in `plan`
    # Annotated with operator.add: a node returns only its NEW results,
    # and LangGraph appends them to the list instead of replacing it.
    results: Annotated[list[StepResult], operator.add]
    verdict: Verdict           # reflect's judgement after each step
    iterations: int            # how many steps have run in total
    max_iterations: int        # hard stop, whatever reflect says
    stop_reason: str           # set when the run ends early (e.g. an empty plan)
