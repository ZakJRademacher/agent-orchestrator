# Agent Orchestrator

![The run viewer on a real Claude run, paused while a person approves a file delete](docs/viewer.png)

I built an agent on [LangGraph](https://github.com/langchain-ai/langgraph) that plans with Claude, runs tools with typed inputs, saves its state to Redis after every step, and stops for a person before anything risky. Every step is logged, so a failed run can be replayed and debugged.

Claude's planner and reflector are scored by code-graded evals, four of them prompt-injection checks. They pass **22 of 22 cases, and 66 of 66 over three repeats**. Approvals are tied to one exact call and can run it at most once.

**[Open the live run viewer](https://zakjrademacher.github.io/agent-orchestrator/)** · [Design decisions](docs/decisions.md) · [Evals and scores](evals/README.md)

```
START ─▶ plan ─▶ act ─▶ reflect ─┬─▶ act      (more steps to run)
           │      ▲              ├─▶ plan     (step failed, or a human said no)
           ▼      │              └─▶ END      (done, or the iteration cap is reached)
          END     └── pauses here for approval when the next call is high-risk
   (empty plan)
```

| Part | Where | What it does |
|---|---|---|
| Agent graph | [`graph.py`](src/orchestrator/graph.py) | Plan, act and reflect nodes. Each node's logic is a function passed in, so a model can be plugged in without changing the wiring. The router is plain code and enforces an iteration cap. |
| Typed tools | [`registry.py`](src/orchestrator/registry.py) | Every tool declares a pydantic input model, a description and a risk level. Arguments are checked before the tool runs, and the schemas come out in Claude's tool format. |
| Redis memory | [`redis_saver.py`](src/orchestrator/redis_saver.py) | A LangGraph checkpointer on plain Redis commands. State is saved after every step, so a run can stop and resume in another process. |
| Human approval | [`approval.py`](src/orchestrator/approval.py) | High-risk calls pause the run. A decision must name the exact call it approves, an approved call runs at most once, and a denial always sends the agent back to plan. |
| Claude planner and reflector | [`claude_nodes.py`](src/orchestrator/claude_nodes.py) | Claude (through the official `anthropic` SDK) plans by calling the registry's tools with strict schemas. The calls are collected as the plan, not run, so high-risk ones still wait for approval. Reflect returns a verdict as structured output. Scored by an [evals set](evals/README.md). |
| Step log and replay | [`steplog.py`](src/orchestrator/steplog.py), [`replay.py`](src/orchestrator/replay.py) | One JSON line per node run (timing, crashes with tracebacks, approval pauses, secrets masked). Replay prints a timeline and the first failure, and re-runs with recorded tool outputs. |

Why each part is built the way it is: [docs/decisions.md](docs/decisions.md).

## Run viewer

[`viewer/`](viewer) is a static page for stepping through recorded runs, like a debugger. A track map shows the run moving between the plan, act and reflect lines, with markers for failed tools, approval pauses, refusals and crashes. Beside each other under it are what happened at the selected step and the memory after it, with changed keys marked and their old values shown. Press play to watch a run unfold, use the arrow keys to step, or jump to the first failure. You can also open your own `steps.jsonl`; it is read in the browser and never uploaded.

The sample runs come from the real agent code (`tools/record_samples.py`): one with Claude planning and reflecting, recorded once with `--claude` and kept as it is after that, and five with scripted planners, so each kind of failure can be shown on purpose. Machine paths are replaced by placeholders. The page's state rebuilding is tested against the Python replay code on every sample. It shares its look with my data reports: the same palette, side rail and section numbering.

```
.venv/bin/python -m http.server 8765 --directory viewer
node --test "viewer/tests/*.test.mjs"
```

## Run it

Needs Python 3.12+. The commands are written for macOS and Linux; on Windows, use `.venv\Scripts\python` in place of `.venv/bin/python`.

```
python -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m orchestrator.demo
```

The demo is a scripted agent that tidies a temporary folder. It lists and reads files, then asks before deleting one:

```
Approval needed: delete_file({'path': 'old.log'})  [call 35333eef72dc561b]
Approve? [y/N] n

Step log, replayed:
  #6   act    0.1 ms  PAUSED for approval: delete_file(path='old.log')
  #7   act    0.1 ms  delete_file(path='old.log') -> DENIED: denied by demo-user
  #8   reflect 0.0 ms verdict: done
  #9   plan   0.0 ms  plan: list_files()
  ...
Files left: old.log, todo.txt
```

It uses an in-memory Redis stand-in ([fakeredis](https://github.com/cunla/fakeredis-py)) unless `REDIS_URL` points at a real server.

To let Claude plan and reflect instead of the script (needs `ANTHROPIC_API_KEY`, costs a few cents):

```
.venv/bin/python -m pip install -e ".[dev,claude]"
.venv/bin/python -m orchestrator.demo --claude --goal "delete the log files in the workspace"
```

To read a saved log: `python -m orchestrator.replay path/to/steps.jsonl --run <thread id>`.

## Tests

```
.venv/bin/python -m pytest
```

The tests use fake planners and a fake Anthropic client, so they call no model and need no server. The Redis checkpointer is tested against LangGraph's own `InMemorySaver`: same graph, both savers, and the state and history must match exactly. One test runs against a real Redis server when `REDIS_URL` is set.

## Not built yet, and known limits

- Async versions of the Redis checkpointer's methods.
- Tool output reaches Claude quoted and labelled as data, which makes it harder, not impossible, for text in a file to steer the agent. The real guard is structural: a planned delete still waits for a person, and the worst a fooled reflect can do is end a run early. The evals include four injection cases.
- The demo's sandbox checks paths before each file operation. It keeps a planner inside the folder, but it is not a defence against another process swapping a folder for a link at the same moment.
- Replay matches calls with secrets masked, so two calls that differ only in a secret are treated as the same call.
