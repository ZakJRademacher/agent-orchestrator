"""The agent's state: everything the graph passes from one node to the next."""

import operator
from typing import Annotated, Literal, TypedDict

Verdict = Literal["continue", "replan", "done"]


class StepResult(TypedDict):
    step: str      # which plan step ran
    ok: bool       # did it succeed?
    output: str    # what it produced (or why it failed)


class AgentState(TypedDict, total=False):
    goal: str                  # what the user asked for
    plan: list[str]            # the current list of steps
    step_index: int            # the next step to run in `plan`
    # Annotated with operator.add: a node returns only its NEW results,
    # and LangGraph appends them to the list instead of replacing it.
    results: Annotated[list[StepResult], operator.add]
    verdict: Verdict           # reflect's judgement after each step
    iterations: int            # how many steps have run in total
    max_iterations: int        # hard stop, whatever reflect says
