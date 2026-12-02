"""Step log: one JSON line per node run, for replaying and debugging a run.

LangGraph's checkpoints (see redis_saver.py) already hold the committed state
after each step. This log adds what checkpoints don't keep: how long each step
took, the full traceback when a node crashes, and when a run paused for a
human. Pass `StepLogger(...).wrap` to `build_graph(wrap=...)`.

Each line looks like:

    {"run": "run-1", "seq": 4, "ts": "...", "node": "act", "event": "ok",
     "ms": 3.1, "call": {...}, "update": {...}}

`event` is "ok", "error" (with "error": {type, message, traceback}) or
"paused" (with "interrupt": the approval request).
"""

from __future__ import annotations

import json
import re
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphInterrupt

SECRET_KEYS = re.compile(r"pass(word)?|secret|token|api[_-]?key|authorization", re.I)


# Secrets that turn up inside free text, e.g. an error message echoing a request.
SECRET_TEXT = [
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}"), "sk-***"),
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/\-]+=*"), "Bearer ***"),
    (re.compile(r"""(?i)\b(pass(?:word)?|passwd|secret|token|api[_-]?key)(\W{0,3}[=:]\s*['"]?)[^\s'",;&]+"""),
     r"\1\2***"),
]


def redact(value: Any) -> Any:
    """Mask secrets: values under secret-looking keys, and secret-looking text,
    anywhere in nested dicts and lists."""
    if isinstance(value, dict):
        return {k: "***" if SECRET_KEYS.search(str(k)) else redact(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(v) for v in value]
    if isinstance(value, str):
        for pattern, mask in SECRET_TEXT:
            value = pattern.sub(mask, value)
    return value


class StepLogger:
    def __init__(self, path: str | Path, *, redactor: Callable[[Any], Any] = redact) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.redactor = redactor
        # Continue numbering if the file exists (e.g. a run resumed in a new process).
        self.seq = sum(1 for _ in self.path.open(encoding="utf-8")) if self.path.exists() else 0

    def _write(self, event: dict) -> None:
        self.seq += 1
        line = {"seq": self.seq, "ts": datetime.now(timezone.utc).isoformat(), **event}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(self.redactor(line), default=str) + "\n")

    def wrap(self, name: str, fn: Callable[[dict], dict]) -> Callable:
        def logged(state: dict, config: RunnableConfig) -> dict:
            base: dict = {"run": config.get("configurable", {}).get("thread_id", "-"), "node": name}
            if name == "plan":
                base["goal"] = state.get("goal")
                base["max_iterations"] = state.get("max_iterations")
            if name == "act" and state.get("plan") and state.get("step_index", 0) < len(state["plan"]):
                base["call"] = state["plan"][state["step_index"]]
            start = time.perf_counter()

            def ms() -> float:
                return round((time.perf_counter() - start) * 1000, 3)

            try:
                update = fn(state, config)
            except GraphInterrupt as e:
                waiting = [getattr(i, "value", i) for i in (e.args[0] if e.args else [])]
                self._write({**base, "event": "paused", "ms": ms(), "interrupt": waiting})
                raise
            except Exception as e:
                self._write({**base, "event": "error", "ms": ms(), "error": {
                    "type": type(e).__name__, "message": str(e),
                    "traceback": traceback.format_exc(),
                }})
                raise
            self._write({**base, "event": "ok", "ms": ms(), "update": update})
            return update

        logged.__name__ = name
        return logged
