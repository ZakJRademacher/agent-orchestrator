"""How we know the tool registry works: typed inputs are enforced before any tool runs."""

import pytest

from orchestrator.registry import ToolError, ToolInput, ToolRegistry, registry_actor


class AddInput(ToolInput):
    a: int
    b: int


class WipeInput(ToolInput):
    target: str


def make_registry():
    reg = ToolRegistry()
    calls = []

    @reg.tool(AddInput)
    def add(args: AddInput) -> str:
        """Add two whole numbers."""
        calls.append(args)
        return str(args.a + args.b)

    @reg.tool(WipeInput, risk="high")
    def wipe(args: WipeInput) -> str:
        """Erase everything at a target."""
        raise RuntimeError("disk on fire")

    return reg, calls


# ---------- registering -------------------------------------------------------

def test_schema_uses_the_typed_input_model():
    reg, _ = make_registry()
    schemas = {s["name"]: s for s in reg.schemas()}

    assert schemas["add"]["description"] == "Add two whole numbers."
    props = schemas["add"]["input_schema"]["properties"]
    assert props["a"]["type"] == "integer" and props["b"]["type"] == "integer"
    assert set(schemas["add"]["input_schema"]["required"]) == {"a", "b"}
    assert schemas["add"]["input_schema"]["additionalProperties"] is False


def test_duplicate_names_are_refused():
    reg, _ = make_registry()
    with pytest.raises(ValueError, match="already registered"):
        @reg.tool(AddInput)
        def add(args: AddInput) -> str:
            """Again."""
            return ""


def test_a_tool_needs_a_description():
    reg = ToolRegistry()
    with pytest.raises(ValueError, match="description"):
        @reg.tool(AddInput)
        def nameless(args: AddInput) -> str:
            return ""


def test_input_model_must_be_a_tool_input():
    from pydantic import BaseModel

    class Loose(BaseModel):
        x: int

    reg = ToolRegistry()
    with pytest.raises(TypeError, match="ToolInput"):
        @reg.tool(Loose)
        def loose(args) -> str:
            """Loose."""
            return ""


def test_risk_is_recorded():
    reg, _ = make_registry()
    assert reg.is_high_risk({"tool": "wipe", "args": {}}) is True
    assert reg.is_high_risk({"tool": "add", "args": {}}) is False


# ---------- validating --------------------------------------------------------

@pytest.mark.parametrize(
    "args, mentions",
    [
        ({"a": 1}, "b"),                       # missing field
        ({"a": 1, "b": "two"}, "b"),           # wrong type
        ({"a": 1, "b": 2, "c": 3}, "c"),       # unexpected field
    ],
)
def test_bad_arguments_are_rejected_with_the_field_named(args, mentions):
    reg, _ = make_registry()
    with pytest.raises(ToolError, match=mentions):
        reg.validate("add", args)


def test_unknown_tool_is_a_tool_error():
    reg, _ = make_registry()
    with pytest.raises(ToolError, match="unknown tool"):
        reg.validate("launch_rockets", {})


# ---------- running through the actor ----------------------------------------

def test_actor_runs_a_valid_call():
    reg, calls = make_registry()
    result = registry_actor(reg)({"tool": "add", "args": {"a": 2, "b": 3}})
    assert result == {"step": {"tool": "add", "args": {"a": 2, "b": 3}}, "ok": True, "output": "5"}
    assert len(calls) == 1


def test_actor_never_runs_a_tool_with_bad_arguments():
    reg, calls = make_registry()
    result = registry_actor(reg)({"tool": "add", "args": {"a": "x", "b": 3}})
    assert result["ok"] is False
    assert "invalid input" in result["output"]
    assert calls == []


def test_actor_turns_a_crash_into_a_failed_result():
    reg, _ = make_registry()
    result = registry_actor(reg)({"tool": "wipe", "args": {"target": "/"}})
    assert result["ok"] is False
    assert "RuntimeError: disk on fire" in result["output"]
