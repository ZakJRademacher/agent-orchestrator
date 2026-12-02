"""A LangGraph checkpointer that keeps the agent's memory in Redis.

LangGraph calls `put` after every step (a "super-step") with the whole state,
and `put_writes` with each node's pending output. Saving those to Redis means
a run can stop (a crash, or waiting for a human) and carry on later, even in
another process, from exactly where it was.

Key layout, under a configurable prefix `p`:

    {p}:ckpt:{thread}:{ns}:{id}     hash: checkpoint, metadata, parent id
    {p}:idx:{thread}:{ns}           sorted set of checkpoint ids (newest = highest)
    {p}:writes:{thread}:{ns}:{id}   hash: "task_id|idx" -> one pending write
    {p}:ns:{thread}                 sorted set of the thread's namespaces, first-seen order
    {p}:claim:{thread}:{call_id}    set once when an approved call starts (at most once)

Every id in a key is percent-encoded, so ':' inside an id is safe.

Only plain Redis commands are used, so it runs on any Redis and on fakeredis
in tests. Each checkpoint is stored whole (state included) rather than split
into per-channel blobs: simpler, at the cost of some duplicate storage.
"""

from __future__ import annotations

import base64
import time
import json
from collections.abc import Iterator, Sequence
from typing import Any
from urllib.parse import quote, unquote

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
    get_checkpoint_metadata,
    writes_sort_key,
)


def _q(part: str) -> str:
    return quote(part, safe="")


def _pack(typed: tuple[str, bytes]) -> str:
    kind, data = typed
    return json.dumps([kind, base64.b64encode(data).decode("ascii")])


def _unpack(raw: bytes | str) -> tuple[str, bytes]:
    kind, data = json.loads(raw)
    return kind, base64.b64decode(data)


class RedisSaver(BaseCheckpointSaver[int]):
    def __init__(self, client, *, prefix: str = "agent", ttl_seconds: int | None = None,
                 serde=None) -> None:
        super().__init__(serde=serde)
        self.r = client
        self.prefix = prefix
        self.ttl = ttl_seconds  # None = keep forever (a paused approval stays resumable)

    # ---------- keys ----------------------------------------------------------

    # Every id is percent-encoded, so a ':' (or a glob character) inside a
    # thread id or namespace can never make two different keys collide.

    def _ckpt_key(self, thread: str, ns: str, cid: str) -> str:
        return f"{self.prefix}:ckpt:{_q(thread)}:{_q(ns)}:{_q(cid)}"

    def _idx_key(self, thread: str, ns: str) -> str:
        return f"{self.prefix}:idx:{_q(thread)}:{_q(ns)}"

    def _writes_key(self, thread: str, ns: str, cid: str) -> str:
        return f"{self.prefix}:writes:{_q(thread)}:{_q(ns)}:{_q(cid)}"

    def _ns_key(self, thread: str) -> str:
        return f"{self.prefix}:ns:{_q(thread)}"

    def _claim_key(self, thread: str, call_id: str) -> str:
        return f"{self.prefix}:claim:{_q(thread)}:{_q(call_id)}"

    @staticmethod
    def _cfg(thread: str, ns: str, cid: str) -> RunnableConfig:
        return {"configurable": {"thread_id": thread, "checkpoint_ns": ns, "checkpoint_id": cid}}

    # ---------- reading -------------------------------------------------------

    def _pending_writes(self, thread: str, ns: str, cid: str) -> list[tuple[str, str, Any]]:
        stored = [json.loads(v) for v in self.r.hvals(self._writes_key(thread, ns, cid))]
        stored.sort(key=lambda w: writes_sort_key(w["task_path"], w["task_id"], w["idx"]))
        return [
            (w["task_id"], w["channel"], self.serde.loads_typed((w["type"], base64.b64decode(w["data"]))))
            for w in stored
        ]

    def _load(self, thread: str, ns: str, cid: str) -> CheckpointTuple | None:
        saved = self.r.hgetall(self._ckpt_key(thread, ns, cid))
        if not saved:
            return None
        saved = {k.decode() if isinstance(k, bytes) else k: v for k, v in saved.items()}
        parent = saved["parent"].decode() if isinstance(saved["parent"], bytes) else saved["parent"]
        return CheckpointTuple(
            config=self._cfg(thread, ns, cid),
            checkpoint=self.serde.loads_typed(_unpack(saved["checkpoint"])),
            metadata=self.serde.loads_typed(_unpack(saved["metadata"])),
            parent_config=self._cfg(thread, ns, parent) if parent else None,
            pending_writes=self._pending_writes(thread, ns, cid),
        )

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        thread = config["configurable"]["thread_id"]
        ns = config["configurable"].get("checkpoint_ns", "")
        cid = get_checkpoint_id(config)
        if not cid:
            newest = self.r.zrange(self._idx_key(thread, ns), -1, -1)
            if not newest:
                return None
            cid = newest[0].decode() if isinstance(newest[0], bytes) else newest[0]
        return self._load(thread, ns, cid)

    def list(self, config: RunnableConfig | None, *, filter: dict[str, Any] | None = None,
             before: RunnableConfig | None = None, limit: int | None = None
             ) -> Iterator[CheckpointTuple]:
        if config:
            threads = [config["configurable"]["thread_id"]]
        else:  # every thread: find them from the namespace sets
            start = len(f"{self.prefix}:ns:")
            threads = [unquote(k[start:])
                       for k in self._decode_all(self.r.scan_iter(match=f"{self.prefix}:ns:*"))]
        only_ns = config["configurable"].get("checkpoint_ns") if config else None
        only_id = get_checkpoint_id(config) if config else None
        before_id = get_checkpoint_id(before) if before else None

        for thread in threads:
            for ns in self._decode_all(self.r.zrange(self._ns_key(thread), 0, -1)):
                if only_ns is not None and ns != only_ns:
                    continue
                ids = self._decode_all(self.r.zrange(self._idx_key(thread, ns), 0, -1))
                for cid in reversed(ids):  # newest first
                    if only_id and cid != only_id:
                        continue
                    if before_id and cid >= before_id:
                        continue
                    found = self._load(thread, ns, cid)
                    if found is None:  # expired: tidy the index as we go
                        self.r.zrem(self._idx_key(thread, ns), cid)
                        continue
                    if filter and any(found.metadata.get(k) != v for k, v in filter.items()):
                        continue
                    if limit is not None:
                        if limit <= 0:
                            return
                        limit -= 1
                    yield found

    @staticmethod
    def _decode_all(items) -> list[str]:
        return [i.decode() if isinstance(i, bytes) else i for i in items]

    # ---------- writing -------------------------------------------------------

    def put(self, config: RunnableConfig, checkpoint: Checkpoint, metadata: CheckpointMetadata,
            new_versions: ChannelVersions) -> RunnableConfig:
        thread = config["configurable"]["thread_id"]
        ns = config["configurable"].get("checkpoint_ns", "")
        cid = checkpoint["id"]
        parent = config["configurable"].get("checkpoint_id") or ""
        key = self._ckpt_key(thread, ns, cid)

        pipe = self.r.pipeline(transaction=True)
        pipe.hset(key, mapping={
            "checkpoint": _pack(self.serde.dumps_typed(checkpoint)),
            "metadata": _pack(self.serde.dumps_typed(get_checkpoint_metadata(config, metadata))),
            "parent": parent,
        })
        pipe.zadd(self._idx_key(thread, ns), {cid: 0})
        pipe.zadd(self._ns_key(thread), {ns: time.time_ns()}, nx=True)
        if self.ttl:
            for k in (key, self._idx_key(thread, ns), self._ns_key(thread)):
                pipe.expire(k, self.ttl)
        pipe.execute()
        return self._cfg(thread, ns, cid)

    def put_writes(self, config: RunnableConfig, writes: Sequence[tuple[str, Any]],
                   task_id: str, task_path: str = "") -> None:
        thread = config["configurable"]["thread_id"]
        ns = config["configurable"].get("checkpoint_ns", "")
        cid = config["configurable"]["checkpoint_id"]
        key = self._writes_key(thread, ns, cid)

        pipe = self.r.pipeline(transaction=True)
        for i, (channel, value) in enumerate(writes):
            idx = WRITES_IDX_MAP.get(channel, i)
            kind, data = self.serde.dumps_typed(value)
            record = json.dumps({
                "task_id": task_id, "channel": channel, "idx": idx, "task_path": task_path,
                "type": kind, "data": base64.b64encode(data).decode("ascii"),
            })
            field = f"{task_id}|{idx}"
            # Normal writes are kept from the first attempt (a retried task can't
            # change them); special channels (errors, interrupts) always overwrite.
            (pipe.hsetnx if idx >= 0 else pipe.hset)(key, field, record)
        if self.ttl:
            pipe.expire(key, self.ttl)
        pipe.execute()

    def delete_thread(self, thread_id: str) -> None:
        """Remove everything stored for a thread, including claims and any
        writes whose index entry already expired."""
        t = _q(thread_id)
        doomed = [self._ns_key(thread_id)]
        for kind in ("ckpt", "idx", "writes", "claim"):
            doomed += self._decode_all(self.r.scan_iter(match=f"{self.prefix}:{kind}:{t}:*"))
        if doomed:
            self.r.delete(*doomed)

    # ---------- approvals -----------------------------------------------------

    def claim(self, thread_id: str, call_id: str) -> bool:
        """True only for the first caller, across every process sharing this Redis."""
        return bool(self.r.set(self._claim_key(thread_id, call_id), 1, nx=True, ex=self.ttl))
