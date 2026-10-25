"""Patch 11: the queue on demand, for the bot's live view.

What a replica holds right now: the waiting queue in its current run order,
the running batch, the continuing chunked prefill, KV and GDN-slot use, and
for every request its key, size, wait and progress. Upstream publishes only
per-replica totals (/metrics, /v1/loads), and a request's queue wait is
recorded only once it starts, so a user stuck in the queue is invisible until
they get out.

Nothing runs unless someone asks. GET /metrics/queue on the engine sends
upstream's GetInternalStateReq over the existing tokenizer -> scheduler IPC;
the scheduler answers it between two forward steps, and this patch adds the
queue to that answer. Upstream's only HTTP user of the request is
/server_info, which nothing called in the 24 h before 2026-10-25, so with
nobody watching the patch does no work. (A snapshot written every second would
be work in the scheduler loop that nobody reads 99% of the time.)

1. SCHEDULER. Scheduler.get_internal_state is wrapped: upstream's reply, plus
   internal_state["queue_snapshot"]. Built from objects the scheduler already
   holds, O(waiting + running), no GPU call. Ages are perf_counter differences
   taken in the scheduler, the clock its time_stats use, so no cross-process
   skew. A failure is reported inside the snapshot ({"error": ...}) and never
   breaks upstream's reply. The router's 1-token health probes (rid
   HEALTH_CHECK_*) are counted, not listed.

2. HTTP. GET /metrics/queue in the engine's HTTP process asks for the state
   (TIMEOUT_S, default 3 s; a wedged scheduler gets 503, which is itself the
   stall signal), then names each request's key from rid_to_state ->
   obj.custom_labels, the same labels patch 5 reads. Under /metrics because
   upstream exempts that prefix from --api-key, like /metrics itself; the
   engines are reachable only on the backend network, and the snapshot holds
   key names, sizes and times, never prompt content. The route goes in front
   of the app's routes: upstream's Prometheus mount matches ^/metrics.* and is
   appended at server start.

The communicator serializes callers. A caller that times out leaves its reply
to arrive late, and the next caller receives that one; every snapshot carries
its scheduler wall time (`at`) and the endpoint reports `age_s`, so a reader
can tell.

SGLANG_PATCH_QUEUE=0 turns both off (the route answers 404).
SGLANG_PATCH_QUEUE_TIMEOUT_S sets TIMEOUT_S.
"""

import os
import sys
import time

ENABLED = os.environ.get("SGLANG_PATCH_QUEUE", "1") != "0"
TIMEOUT_S = float(os.environ.get("SGLANG_PATCH_QUEUE_TIMEOUT_S", "3"))
ROUTE = "/metrics/queue"
KEY = "queue_snapshot"
VERSION = 1
HEALTH_PREFIX = "HEALTH_CHECK"
LOG_INTERVAL = 60.0

_logged = {"at": float("-inf")}


def _int_or_none(v):
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def _age(now, t):
    return round(now - t, 2) if t else None


def _req(r, now, phase):
    """phase: "waiting", "prefill" or "decode". Passed in, not inferred from
    time_stats: both stamps are set once, so a retracted request back in the
    queue still carries its first forward_entry_time."""
    ts = getattr(r, "time_stats", None)
    entered = getattr(ts, "wait_queue_entry_time", 0.0) or 0.0
    started = getattr(ts, "forward_entry_time", 0.0) or 0.0
    prompt = len(r.origin_input_ids)
    d = {
        "rid": str(r.rid),
        "priority": _int_or_none(getattr(r, "priority", None)),
        "prompt": prompt,
        "out": len(r.output_ids),
        "cached": int(getattr(r, "cached_tokens", 0) or 0),
        "retractions": int(getattr(r, "retraction_count", 0) or 0),
    }
    rk = getattr(r, "routing_key", None)  # patch 11b: the key, set by patch 5
    if isinstance(rk, str) and rk.startswith("key:"):
        d["key"] = rk[4:] or None
    if getattr(r, "_park_count", 0):
        d["parks"] = int(r._park_count)  # patch 12
    if phase == "waiting":
        d["waited_s"] = _age(now, entered)
        return d
    d["phase"] = phase
    d["waited_s"] = round(started - entered, 2) if entered and started else None
    d["run_s"] = _age(now, started)
    if phase == "prefill":
        done = getattr(getattr(r, "kv", None), "kv_committed_len", None)
        d["prefilled"] = min(prompt, done) if isinstance(done, int) else None
    return d


def _pool(sched):
    stats = sched.pool_stats_observer.get_pool_stats()
    used, usage = stats.get_kv_token_stats()
    out = {"kv": {"used": int(used), "total": int(sched.max_total_num_tokens),
                  "usage": round(float(usage), 4)}}
    if getattr(stats, "mamba_num_used", None) is not None:
        out["gdn"] = {"used": int(stats.mamba_num_used),
                      "usage": round(float(stats.mamba_usage or 0.0), 4)}
    return out


def snapshot(sched):
    """The queue as the scheduler holds it now. Plain builtins only: the reply
    crosses the IPC as msgpack."""
    t0 = time.perf_counter()
    chunked = getattr(sched, "chunked_req", None)
    last = getattr(sched, "last_batch", None)
    mode = getattr(last, "forward_mode", None)
    extend = list(getattr(last, "reqs", None) or []) \
        if mode is not None and mode.is_extend() else []
    decode = list(getattr(getattr(sched, "running_batch", None), "reqs", None) or [])

    probes = 0
    running, seen = [], set()
    for r in ([chunked] if chunked is not None else []) + extend + decode:
        if id(r) in seen:
            continue
        seen.add(id(r))
        if str(r.rid).startswith(HEALTH_PREFIX):
            probes += 1
            continue
        prefill = r is chunked or len(r.output_ids) == 0
        running.append(_req(r, t0, "prefill" if prefill else "decode"))
    running.sort(key=lambda d: -(d.get("run_s") or 0))

    waiting = []
    for r in list(getattr(sched, "waiting_queue", None) or []):
        if str(r.rid).startswith(HEALTH_PREFIX):
            probes += 1
            continue
        d = _req(r, t0, "waiting")
        d["position"] = len(waiting) + 1
        waiting.append(d)

    # Patch 12 holds a just-parked request out of the queue for one step.
    for r, _ in list(getattr(sched, "_park_held", None) or []):
        d = _req(r, t0, "waiting")
        d["parked"] = True
        d["position"] = len(waiting) + 1
        waiting.append(d)

    snap = {"v": VERSION, "at": time.time(),
            "max_running": int(getattr(sched, "max_running_requests", 0) or 0),
            "running": running, "waiting": waiting, "probes": probes}
    snap.update(_pool(sched))
    ds = sys.modules.get("decodeshare")  # patch 13: the scheduling knobs in force
    if ds is not None:
        snap["tunables"] = ds.tunables(sched)
    snap["build_ms"] = round((time.perf_counter() - t0) * 1000, 3)
    return snap


def wrap_get_internal_state(original):
    def get_internal_state(self, recv_req):
        out = original(self, recv_req)
        state = getattr(out, "internal_state", None)
        if isinstance(state, dict):
            try:
                state[KEY] = snapshot(self)
            except Exception as exc:
                state[KEY] = {"v": VERSION, "at": time.time(), "error": repr(exc)[:300]}
                now = time.monotonic()
                if now - _logged["at"] >= LOG_INTERVAL:
                    _logged["at"] = now
                    print(f"[queuesnap] snapshot failed: {exc!r}", file=sys.stderr, flush=True)
        return out

    return get_internal_state


def make_route(get_tm, consumer_of, json_response):
    """The /metrics/queue handler. `get_tm` returns the TokenizerManager,
    `consumer_of` is patch 5's labels -> key, `json_response` is fastapi's
    JSONResponse."""

    # Imported here: sitecustomize imports this module at the start of every
    # Python process in the container, and only the HTTP process needs asyncio.
    import asyncio

    async def queue_view():
        if not ENABLED:
            return json_response({"v": VERSION, "ok": False, "error": "disabled"}, status_code=404)
        tm = get_tm()
        t0 = time.time()
        try:
            states = await asyncio.wait_for(tm.get_internal_state(), TIMEOUT_S)
        except asyncio.TimeoutError:
            return json_response(
                {"v": VERSION, "ok": False,
                 "error": f"scheduler did not answer within {TIMEOUT_S:g} s"},
                status_code=503)
        snap = next((s.get(KEY) for s in states or [] if isinstance(s, dict) and KEY in s), None)
        if snap is None:
            return json_response(
                {"v": VERSION, "ok": False,
                 "error": "the scheduler sent no queue snapshot (patch 11 not active there)"},
                status_code=503)
        if "error" in snap:
            return json_response({**snap, "ok": False}, status_code=500)

        states_by_rid = getattr(tm, "rid_to_state", None) or {}
        for d in snap["running"] + snap["waiting"]:
            if d.get("key"):  # from the scheduler (patch 11b): right in any worker
                continue
            st = states_by_rid.get(d["rid"])  # fallback: only this worker's requests
            obj = getattr(st, "obj", None)
            d["key"] = consumer_of(getattr(obj, "custom_labels", None)) if obj is not None else None
        snap["ok"] = True
        snap["age_s"] = round(time.time() - snap["at"], 3)
        snap["answer_ms"] = round((time.time() - t0) * 1000, 1)
        return json_response(snap)

    return queue_view
