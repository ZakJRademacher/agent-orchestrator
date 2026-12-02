"""Tool registry: every tool declares a typed input model, a description and a risk level.

    reg = ToolRegistry()

    class DeleteFileInput(ToolInput):
        path: str

    @reg.tool(DeleteFileInput, risk="high")
    def delete_file(args: DeleteFileInput) -> str:
        "Delete one file from the workspace."
        ...

Arguments are validated against the model before the tool runs, so a tool body
only ever sees well-typed input. `schemas()` returns the definitions in the
shape the Claude Messages API expects (name, description, input_schema).
"""

from dataclasses import dataclass
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from orchestrator.state import StepResult, ToolCall

Risk = Literal["low", "high"]


class ToolInput(BaseModel):
    """Base class for tool inputs. Unknown fields are an error, not silently dropped."""

    model_config = ConfigDict(extra="forbid")


class ToolError(Exception):
    """A call that can't run: unknown tool or invalid arguments."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_model: type[ToolInput]
    func: Callable[[Any], str]
    risk: Risk = "low"

    def schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_model.model_json_schema(),
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def tool(self, input_model: type[ToolInput], *, name: str | None = None,
             description: str | None = None, risk: Risk = "low"):
        """Decorator that registers a function as a tool."""
        if not (isinstance(input_model, type) and issubclass(input_model, ToolInput)):
            raise TypeError(f"{input_model!r} must subclass ToolInput")

        def register(func: Callable[[Any], str]) -> Callable[[Any], str]:
            tool_name = name or func.__name__
            text = (description or func.__doc__ or "").strip()
            if not text:
                raise ValueError(f"tool {tool_name!r} needs a description (docstring)")
            if tool_name in self._tools:
                raise ValueError(f"tool {tool_name!r} is already registered")
            self._tools[tool_name] = Tool(tool_name, text, input_model, func, risk)
            return func

        return register

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError:
            raise ToolError(f"unknown tool {name!r}") from None

    def names(self) -> list[str]:
        return sorted(self._tools)

    def schemas(self) -> list[dict]:
        return [self._tools[n].schema() for n in self.names()]

    def is_high_risk(self, call: ToolCall) -> bool:
        # An unknown tool can't run at all; the actor reports it as a failed step.
        tool = self._tools.get(call["tool"])
        return tool is not None and tool.risk == "high"

    def validate(self, name: str, args: dict) -> ToolInput:
        tool = self.get(name)
        try:
            return tool.input_model.model_validate(args)
        except ValidationError as e:
            problems = "; ".join(
                f"{'.'.join(map(str, err['loc'])) or '(input)'}: {err['msg']}"
                for err in e.errors()
            )
            raise ToolError(f"invalid input for {name!r}: {problems}") from None


def registry_actor(registry: ToolRegistry) -> Callable[[ToolCall], StepResult]:
    """An actor for the graph: validate the call, run the tool, never raise."""

    def act(call: ToolCall) -> StepResult:
        try:
            args = registry.validate(call["tool"], call.get("args", {}))
        except ToolError as e:
            return {"step": call, "ok": False, "output": str(e)}
        try:
            output = registry.get(call["tool"]).func(args)
        except Exception as e:  # a tool's failure is data for reflect, not a crash
            return {"step": call, "ok": False, "output": f"{type(e).__name__}: {e}"}
        return {"step": call, "ok": True, "output": str(output)}

    return act
