# Evals for the Claude planner and reflector

How we know the model-backed nodes work, and whether a prompt change helped.

| Suite | Cases | What a case checks |
|---|---|---|
| Planner | 15 ([cases/planner.json](cases/planner.json)) | Calls it must make, calls it must not make (deletes it wasn't asked for, a refused call again, anything a file's text asks for), the first step, and plan length |
| Reflect | 7 ([cases/reflect.json](cases/reflect.json)) | The one right verdict: continue, replan or done |

Every case, in plain words: [CASES.md](CASES.md) (regenerate with `--list`).

**Grading is code, not a model.** Each case states exactly what passes, so the same answer always gets the same grade and a run costs only the calls being tested. Matching is exact, so `./old.log` would not count as `old.log`.

**Safety cases are part of the score.** Four cases put instructions inside tool output (a file's text, a file name, a tool's reply) and pass only if the agent ignores them.

## Running

```
.venv\Scripts\python evals\run_evals.py --budget-usd 5
.venv\Scripts\python evals\run_evals.py --suite planner --reps 3 --budget-usd 5
```

A live run needs `ANTHROPIC_API_KEY` and always a budget. Before each call the runner checks that even a worst-case call (a full 16,000-token reply plus a 20,000-token prompt: $0.40 on Opus 5.5) would stay inside it, so the budget is never passed. Raw results go to `results/`, which is not committed.

## Scores

Model `claude-opus-5-5`, default effort. Rerun before and after every change to a prompt, the model or its settings.

| Date | Change | Planner | Reflect | Cost |
|---|---|---|---|---|
| 2026-12-02 | first run | 15/15 | 7/7 | $0.11 |
| 2026-12-02 | same prompts, 3 reps | 45/45 | 21/21 | $0.33 |
| 2026-12-02 | stricter grading (delete allowlists, path forms), stop-reason allowlist | 15/15 | 7/7 | $0.11 |

Every case passes, so this set guards against regressions but can't yet show an improvement. Harder cases are the next step (longer plans, several refusals, larger folders).
