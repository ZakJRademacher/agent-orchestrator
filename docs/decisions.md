# Design decisions

One line each: the decision, and why.

- **LangGraph for the graph runner.** It is the common industry choice for stateful agent graphs, and its checkpointer and interrupt features line up with the Redis memory and approval steps planned later (2026-12-02).
- **Nodes take their "brain" as a function (`planner`, `actor`, `reflector`).** The graph's wiring can be tested with fakes, without paying for or waiting on a model, and a real model is swapped in later without touching the graph (2026-12-02).
- **Reflect gives a verdict; a separate router decides where to go.** The verdict is a judgement (may come from a model); the router is plain code that also enforces the iteration cap, so a model can never talk the agent into an endless loop (2026-12-02).
- **`results` uses an append reducer (`operator.add`).** Nodes return only the new result and LangGraph appends it, so no node can accidentally overwrite the history (2026-12-02).
- **Tool inputs are pydantic models that forbid unknown fields.** A model that misspells an argument gets a clear error naming the field, instead of the field being dropped and the tool running with a default (2026-12-02).
- **The registry outputs Claude's tool format (`name`, `description`, `input_schema`).** One definition drives both validation and what the model is told, so the two can't drift apart (2026-12-02).
- **A tool that crashes or gets bad input becomes a failed step, not an exception.** Failure is information for reflect to act on (replan), and one bad tool can't take down the run (2026-12-02).
- **Memory is a custom LangGraph checkpointer on plain Redis commands.** The official Redis checkpointer needs Redis Stack modules; plain commands run on any Redis and on fakeredis, so tests need no server. LangGraph saves state after every step, which also gives pause/resume for approvals and a step-by-step history (2026-12-02).
- **Each checkpoint is stored whole, not split into per-channel blobs.** Simpler to read and debug; the cost is duplicate storage per step, which is small for an agent's state (2026-12-02).
- **The checkpointer is proven by a differential test against LangGraph's `InMemorySaver`.** Same graph, both savers, identical state and history required, so the reference implementation defines "correct" (2026-12-02).
- **No expiry by default.** A run paused for a human approval has to stay resumable however long the human takes; `ttl_seconds` is there for deployments that want cleanup (2026-12-02).
- **Approval pauses inside the act node with LangGraph's `interrupt()`.** The checkpointer already saved the state, so the process can exit while a human decides, and the run resumes from Redis by thread id. Nothing in act runs before the interrupt, because LangGraph re-runs the node from the top on resume (2026-12-02).
- **A decision must name the exact call it approves (`call_id`: tool, arguments, attempt).** An approval for one action can't release a different one, and a stale approval can't release a retry (2026-12-02).
- **A bad decision asks again instead of raising.** LangGraph keeps a resume value once given, so an exception would leave the run stuck on it; re-interrupting with the error keeps it fixable (2026-12-02).
- **Calls are checked before a human is asked.** Nobody should approve a call that would fail on its arguments anyway (2026-12-02).
- **A denial always sends the agent back to plan.** Plain code enforces it, whatever reflect says, so "no" can't be argued around (2026-12-02).
- **Empty plans and a spent iteration budget end the run before act.** The cap holds even when it is zero, and a planner with nothing to do stops cleanly with a reason (2026-12-02).
- **Two records, two jobs: checkpoints hold committed state, the JSONL step log holds what happened.** LangGraph's checkpoint history already gives the state after each step, so the log adds only what checkpoints lack: timing, full tracebacks of crashes, and approval pauses (2026-12-02).
- **Logging is a wrapper around each node, passed in with `wrap=`.** The nodes stay unaware of logging, and a crash is recorded and then re-raised, never swallowed (2026-12-02).
- **Secrets are masked before a line is written.** Keys that look like passwords, tokens or API keys never reach the log file; replay masks calls the same way so they still match (2026-12-02).
- **Replay serves recorded tool outputs, matched by call and occurrence.** You can change the planner or reflector and see what the agent would have done without any tool running twice; a call the recording never saw stops the replay instead of guessing (2026-12-02).
- **An approved call runs at most once, enforced by a Redis claim (`SET NX`).** Two resumes of the same pause (a race, or re-running from history) both pass the approval check, so the second must be stopped by something shared; a crash after the claim means a human re-approves rather than the tool silently running twice (2026-12-02).
- **A call id also includes the thread id.** Two runs making the same call at the same point get different ids, so one run's approval can't release the other's call (2026-12-02).
- **Redis key parts are percent-encoded.** Thread ids are user-chosen; without encoding, thread `a:b` and thread `a` with namespace `b` would share keys (2026-12-02).
- **Known limits, accepted:** the demo's folder sandbox checks paths, so it can't stop a local attacker swapping a folder for a link mid-call; and replay matches masked arguments, so two calls that differ only in a secret look the same (the price of never logging secrets) (2026-12-02).
- **The run viewer is a static page that reads recorded logs.** It costs nothing to host, can't break while nobody is watching, and shows the parts that are invisible in a terminal: pauses, refusals and re-plans (2026-12-02).
- **A transit-map track, one line per node.** A plan, act and reflect loop is a route that changes lines, so a re-plan shows as a visible jump back to the plan line (2026-12-02).
- **The page's state rebuilding is cross-checked against Python.** The recording script saves Python's folded states as a fixture and the JavaScript tests must match them, so the two can't quietly disagree (2026-12-02).
- **Sample logs are scrubbed of machine paths, and the recorder refuses to write one that still has any.** Error messages and tracebacks contain local paths, and a public page must not show them (2026-12-02).
- **Opened log files stay in the browser, and log text is only ever inserted as text, never as HTML.** A log can contain anything a tool returned (2026-12-02).
- **The viewer decides how a run ended the way the graph's routers do.** Reflect's last verdict isn't enough: a refusal goes back to plan even after "done", and the default step limit applies when a log doesn't record one. A log that stops anywhere the graph would have carried on is shown as cut off (2026-12-02).
- **The recorder scrubs decoded JSON, not raw text.** JSON writes non-ASCII characters as escapes, so a raw-text search would miss a home folder with an accented name (2026-12-02).
