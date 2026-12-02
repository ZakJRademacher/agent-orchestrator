"""How we know Redis memory works: it behaves exactly like LangGraph's own
in-memory checkpointer (a differential test), and it survives a "restart".

fakeredis stands in for a Redis server, so no server is needed to run these.
"""

import fakeredis
import pytest
from langgraph.checkpoint.memory import InMemorySaver

from orchestrator.graph import build_graph
from orchestrator.redis_saver import RedisSaver


def c(name):
    return {"tool": name, "args": {}}


def ok_actor(step):
    return {"step": step, "ok": True, "output": f"did {step['tool']}"}


def reflector(state):
    if not state["results"][-1]["ok"]:
        return "replan"
    return "done" if state["step_index"] >= len(state["plan"]) else "continue"


def three_steps(saver):
    return build_graph(lambda g, r: [c("a"), c("b"), c("c")], ok_actor, reflector,
                       checkpointer=saver)


def cfg(thread):
    return {"configurable": {"thread_id": thread}}


@pytest.fixture
def server():
    return fakeredis.FakeServer()


@pytest.fixture
def redis_saver(server):
    return RedisSaver(fakeredis.FakeRedis(server=server))


def history(graph, thread):
    """What a debugger sees: each saved step's state and what runs next."""
    return [(snap.values, snap.next, snap.metadata.get("step"))
            for snap in graph.get_state_history(cfg(thread))]


# ---------- same behaviour as the reference checkpointer ---------------------

def test_final_state_and_full_history_match_in_memory_saver(redis_saver):
    reference, ours = three_steps(InMemorySaver()), three_steps(redis_saver)
    start = {"goal": "three things", "max_iterations": 10}

    assert ours.invoke(start, cfg("t1")) == reference.invoke(start, cfg("t1"))
    assert history(ours, "t1") == history(reference, "t1")
    assert len(history(ours, "t1")) > 5  # one checkpoint per step, not just the end


def test_list_filter_before_and_limit_match_in_memory_saver(redis_saver):
    ref_saver = InMemorySaver()
    for saver in (ref_saver, redis_saver):
        three_steps(saver).invoke({"goal": "x"}, cfg("t1"))
        three_steps(saver).invoke({"goal": "y"}, cfg("t2"))

    def steps(saver, **kw):
        return [t.metadata["step"] for t in saver.list(cfg("t1"), **kw)]

    assert steps(redis_saver) == steps(ref_saver)
    assert steps(redis_saver, limit=2) == steps(ref_saver, limit=2)
    assert steps(redis_saver, filter={"source": "input"}) == steps(ref_saver, filter={"source": "input"})
    middle = list(ref_saver.list(cfg("t1")))[3]
    ours_middle = [t for t in redis_saver.list(cfg("t1")) if t.metadata["step"] == middle.metadata["step"]][0]
    assert steps(redis_saver, before=ours_middle.config) == steps(ref_saver, before=middle.config)
    assert len(list(redis_saver.list(None))) == len(list(ref_saver.list(None)))


def test_pending_writes_come_back_in_the_same_order(redis_saver):
    ref_saver = InMemorySaver()
    out = []
    for saver in (ref_saver, redis_saver):
        three_steps(saver).invoke({"goal": "x"}, cfg("t1"))
        latest = saver.get_tuple(cfg("t1")).config
        saver.put_writes(latest, [("results", 2), ("plan", 1)], task_id="task-b", task_path="~b")
        saver.put_writes(latest, [("results", 9)], task_id="task-a", task_path="~a")
        saver.put_writes(latest, [("results", 99)], task_id="task-a", task_path="~a")  # retry: ignored
        out.append(saver.get_tuple(latest).pending_writes)
    assert out[0] == out[1]
    assert ("task-a", "results", 9) in out[1] and ("task-a", "results", 99) not in out[1]


# ---------- memory outlives the process --------------------------------------

def test_a_new_process_sees_the_saved_state(server):
    first = three_steps(RedisSaver(fakeredis.FakeRedis(server=server)))
    first.invoke({"goal": "three things"}, cfg("t1"))

    # Fresh client, fresh saver, fresh graph: only Redis connects them.
    later = three_steps(RedisSaver(fakeredis.FakeRedis(server=server)))
    state = later.get_state(cfg("t1")).values
    assert [r["step"]["tool"] for r in state["results"]] == ["a", "b", "c"]
    assert state["verdict"] == "done"


def test_threads_are_kept_apart(redis_saver):
    graph = three_steps(redis_saver)
    graph.invoke({"goal": "one"}, cfg("t1"))
    assert graph.get_state(cfg("t2")).values == {}


# ---------- housekeeping -----------------------------------------------------

def test_delete_thread_removes_every_key(server, redis_saver):
    three_steps(redis_saver).invoke({"goal": "x"}, cfg("t1"))
    redis_saver.delete_thread("t1")
    assert fakeredis.FakeRedis(server=server).keys("*") == []


def test_ttl_is_applied_when_configured(server):
    saver = RedisSaver(fakeredis.FakeRedis(server=server), ttl_seconds=3600)
    three_steps(saver).invoke({"goal": "x"}, cfg("t1"))
    r = fakeredis.FakeRedis(server=server)
    assert all(0 < r.ttl(k) <= 3600 for k in r.keys("*"))


def test_no_ttl_by_default(server, redis_saver):
    three_steps(redis_saver).invoke({"goal": "x"}, cfg("t1"))
    r = fakeredis.FakeRedis(server=server)
    assert all(r.ttl(k) == -1 for k in r.keys("*"))


# ---------- a real server, when one is available ------------------------------

@pytest.mark.skipif("not __import__('os').environ.get('REDIS_URL')",
                    reason="set REDIS_URL to run against a real Redis server")
def test_round_trip_on_a_real_redis_server():
    import os
    import uuid

    import redis

    saver = RedisSaver(redis.Redis.from_url(os.environ["REDIS_URL"]), prefix=f"test-{uuid.uuid4()}")
    try:
        three_steps(saver).invoke({"goal": "x"}, cfg("t1"))
        assert saver.get_tuple(cfg("t1")).checkpoint["channel_values"]["verdict"] == "done"
    finally:
        saver.delete_thread("t1")


# ---------- fixes from review --------------------------------------------------

def test_colons_in_ids_cannot_make_threads_collide(server, redis_saver):
    graph = three_steps(redis_saver)
    graph.invoke({"goal": "x"}, cfg("a:b"))
    graph.invoke({"goal": "y"}, cfg("a"))
    redis_saver.delete_thread("a")
    assert graph.get_state(cfg("a:b")).values["verdict"] == "done"
    assert graph.get_state(cfg("a")).values == {}
    assert {t.config["configurable"]["thread_id"] for t in redis_saver.list(None)} == {"a:b"}


def test_delete_thread_also_removes_writes_whose_index_expired(server, redis_saver):
    three_steps(redis_saver).invoke({"goal": "x"}, cfg("t1"))
    r = fakeredis.FakeRedis(server=server)
    for key in r.keys("agent:idx:*") + r.keys("agent:ns:*"):
        r.delete(key)  # as if these expired first
    redis_saver.delete_thread("t1")
    assert r.keys("*") == []


def test_claim_succeeds_once_across_processes(server):
    first = RedisSaver(fakeredis.FakeRedis(server=server))
    second = RedisSaver(fakeredis.FakeRedis(server=server))
    assert first.claim("t1", "call-1") is True
    assert second.claim("t1", "call-1") is False
    assert second.claim("t2", "call-1") is True
