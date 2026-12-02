"""How we know the demo works end to end, and that its tools stay in their sandbox."""

import pytest

from orchestrator.demo import run, workspace_tools
from orchestrator.registry import registry_actor


def test_approved_demo_deletes_the_file(tmp_path):
    lines = []
    final = run("y", tmp_path, out=lines.append)
    assert not (tmp_path / "old.log").exists()
    assert final["verdict"] == "done"
    assert any("delete_file(path='old.log') -> ok" in line for line in lines)


def test_denied_demo_keeps_the_file_and_replans(tmp_path):
    lines = []
    final = run("n", tmp_path, out=lines.append)
    assert (tmp_path / "old.log").exists()
    assert any("DENIED" in line for line in lines)
    assert final["results"][-1]["step"]["tool"] == "list_files"


def test_interactive_answer_is_used(tmp_path):
    run(None, tmp_path, out=lambda s: None, ask=lambda prompt: "yes")
    assert not (tmp_path / "old.log").exists()


def test_tools_cannot_escape_the_workspace(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (tmp_path / "secret.txt").write_text("keep out")
    act = registry_actor(workspace_tools(workspace))

    for tool in ("read_file", "delete_file"):
        result = act({"tool": tool, "args": {"path": "../secret.txt"}})
        assert result["ok"] is False and "outside the workspace" in result["output"]
    assert (tmp_path / "secret.txt").exists()


def test_the_step_log_is_kept_outside_the_workspace(tmp_path):
    # The agent lists and deletes files in its workspace; its own audit log must not be one of them.
    workspace, logs = tmp_path / "workspace", tmp_path / "logs"
    workspace.mkdir()
    run("y", workspace, out=lambda s: None, log_path=logs / "steps.jsonl")
    assert sorted(p.name for p in workspace.iterdir()) == ["todo.txt"]
    assert (logs / "steps.jsonl").exists()


def test_a_step_log_inside_the_workspace_is_refused(tmp_path):
    with pytest.raises(ValueError, match="outside"):
        run("y", tmp_path, out=lambda s: None, log_path=tmp_path / "logs" / "steps.jsonl")


def test_a_custom_goal_needs_claude():
    from orchestrator.demo import main
    with pytest.raises(SystemExit):
        main(["--goal", "delete everything"])
