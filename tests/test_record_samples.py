"""The sample recorder must never publish a machine path, whatever characters it has."""

import importlib.util
import json
from pathlib import Path

import pytest

_path = Path(__file__).resolve().parents[1] / "tools" / "record_samples.py"
_spec = importlib.util.spec_from_file_location("record_samples", _path)
record_samples = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(record_samples)


def test_scrub_catches_paths_json_wrote_as_unicode_escapes(tmp_path):
    work = tmp_path / "Zoë" / "workspace"
    # json.dumps escapes non-ASCII by default, so the raw line holds "Zoë".
    line = json.dumps({"output": f"read {work / 'a.txt'}", "error": repr(str(work))})
    assert "\\u00eb" in line

    out = record_samples.scrub(line + "\n", work)

    assert "Zoë" not in out and "\\u00eb" not in out
    assert json.loads(out)["output"].startswith("read <workspace>")


def test_an_unexpected_recording_failure_is_not_swallowed(tmp_path):
    # One approval needed, none supplied: recording must fail, not save a cut-off run.
    plans = record_samples.planner_from([record_samples.call("delete_file", path="old.log")])
    with pytest.raises(IndexError):
        record_samples.record("t", plans, [], tmp_path, tmp_path / "steps.jsonl", "g")
