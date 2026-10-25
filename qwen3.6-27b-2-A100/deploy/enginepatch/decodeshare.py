"""Patch 13: decode time for normal requests while a low-priority prompt
prefills, and the scheduling knobs at runtime.

1. DECODE SHARE. With --prefill-decode-interval 1 the scheduler runs one
   prefill chunk, one decode round, the next chunk. A 4096-token chunk of a long
   prompt takes ~1.7 s and a decode round ~60 ms, so a normal-priority request
   that is answering while tenant-a prefills gets ~2.5 tokens per 1.7 s (patch
   12 trial 2026-10-25: 16 tokens in 10.4 s, ~60 tok/s alone). Mixed chunks are
   no way out: v0.5.22 degrades the running requests of a mixed step to a plain
   1-token decode (no DFLASH) and the step still takes the chunk's time.

   Upstream already defers prefill: _should_defer_prefill() is asked at every
   step and, after a prefill batch, says yes for prefill_decode_interval decode
   rounds; the chunked request simply waits (the boundary is stashed once:
   checkpoint_kv_cache sets prefix_len = extend_end, and the step only stashes
   while extend_end > prefix_len). This patch extends that deferral, only while
   - a labelled priority >= 0 request is decoding (running batch, or the
     prefill batch that just ran), and
   - the prefill that would run next is low priority: the chunked request is
     priority < 0, and nothing but priority < 0 requests and health probes is
     waiting. A waiting normal or unlabelled request is never deferred.
   The deferral after a low chunk lasts SHARE x that chunk's time, at most
   MAX_S. Since patch 15 the share also shrinks with pressure: when the
   oldest low request has waited over PRESSURE_LO_S (30) it falls linearly
   to PRESSURE_MIN (0.25) of itself at PRESSURE_HI_S (90): tenant-a's client
   hangs up at 120 s, so a backed-up low queue gets the GPU back. The chunk's time is read from the step clock: steps are paced by the
   GPU, and the gap between step entries covers the chunk within the next two
   steps, with or without the overlap scheduler, so the longer of those two
   gaps is the chunk. SHARE 1 gives the decoding requests half the time while
   a low prompt prefills; the low prompt then takes up to 2x as long, and only
   while a normal request is answering.

   Also, at every prefill decision, patch 12's park is checked again
   (prefillpark.try_park): a normal request that arrived during the decode
   rounds after a boundary was stashed is let in now, not one chunk later.

2. KNOBS AT RUNTIME. Upstream's POST /set_internal_state (auth: the engine's
   --api-key) accepts only the keys its scheduler lists; this adds
     prefill_decode_interval  int 0..64      upstream's interval, live
     decode_share             0..8           1 above; 0 = off
     decode_share_max_s       0.1..30
     pressure_lo_s, pressure_hi_s 0..600, pressure_min 0..1
     low_chunk_*              patch 15 (lowchunk.py)
     park                     0 | 1          patch 12 on/off
     park_min_left            1024..262144
     park_min_chunks          1..64
     park_backoff_s           0..600
   e.g. {"server_args": {"decode_share": 0.5}}. A change lasts until the
   process restarts; the defaults come from the environment. The values in
   force are in GET /metrics/queue under "tunables" (patch 11).

SGLANG_PATCH_DECODE_SHARE (default 1), SGLANG_PATCH_DECODE_SHARE_MAX_S (4).
"""

import os
import sys
import time

import prefillpark as pp

SHARE = float(os.environ.get("SGLANG_PATCH_DECODE_SHARE", "1"))
MAX_S = float(os.environ.get("SGLANG_PATCH_DECODE_SHARE_MAX_S", "4"))
# Pressure: the share shrinks as the oldest low request ages (tenant-a's
# client hangs up at 120 s): full below PRESSURE_LO_S, PRESSURE_MIN of it from
# PRESSURE_HI_S on, linear between.
PRESSURE_LO_S = float(os.environ.get("SGLANG_PATCH_PRESSURE_LO_S", "30"))
PRESSURE_HI_S = float(os.environ.get("SGLANG_PATCH_PRESSURE_HI_S", "90"))
PRESSURE_MIN = float(os.environ.get("SGLANG_PATCH_PRESSURE_MIN", "0.25"))
LOG_INTERVAL = 60.0

_state = {"cycles": 0, "deferred": 0, "logged_at": float("-inf")}


def _log(msg, force=False):
    now = time.monotonic()
    if force or now - _state["logged_at"] >= LOG_INTERVAL:
        _state["logged_at"] = now
        print(f"[decodeshare] {msg}", file=sys.stderr, flush=True)


def _low(req):
    p = pp._prio(req)
    return p is not None and p < 0


def _finished(req):
    f = getattr(req, "finished", None)
    return bool(f()) if callable(f) else False


def normal_decoding(sched):
    reqs = list(getattr(getattr(sched, "running_batch", None), "reqs", None) or [])
    last = getattr(sched, "last_batch", None)
    mode = getattr(last, "forward_mode", None)
    if mode is not None and mode.is_extend():
        reqs += list(getattr(last, "reqs", None) or [])
    chunked = getattr(sched, "chunked_req", None)
    return any(r is not chunked and pp.is_normal(r) and not _finished(r) for r in reqs)


def prefill_is_low(sched):
    chunked = getattr(sched, "chunked_req", None)
    if chunked is not None and not _low(chunked):
        return False
    queue = getattr(sched, "waiting_queue", None) or []
    for r in queue:
        if not (_low(r) or str(getattr(r, "rid", "")).startswith(pp.HEALTH_PREFIX)):
            return False
    return chunked is not None or any(_low(r) for r in queue)


def oldest_low_wait(sched):
    """Seconds the oldest priority < 0 request (chunked or waiting) has been
    in the queue."""
    now = time.perf_counter()
    reqs = list(getattr(sched, "waiting_queue", None) or [])
    chunked = getattr(sched, "chunked_req", None)
    if chunked is not None:
        reqs.append(chunked)
    oldest = 0.0
    for r in reqs:
        if _low(r):
            t = getattr(getattr(r, "time_stats", None), "wait_queue_entry_time", 0.0) or 0.0
            if t > 0:
                oldest = max(oldest, now - t)
    return oldest


def pressure(sched):
    w = oldest_low_wait(sched)
    if w <= PRESSURE_LO_S:
        return 1.0
    if w >= PRESSURE_HI_S or PRESSURE_HI_S <= PRESSURE_LO_S:
        return PRESSURE_MIN
    return 1.0 - (1.0 - PRESSURE_MIN) * (w - PRESSURE_LO_S) / (PRESSURE_HI_S - PRESSURE_LO_S)


def wrap_next_batch(original):
    """Step clock, and arm a deferral after a batch that prefills a low request."""

    def get_next_batch_to_run(self, running_batch, last_batch):
        now = time.monotonic()
        prev, self._ds_prev = getattr(self, "_ds_prev", None), now
        arm = getattr(self, "_ds_arm", None)
        if arm is not None and arm["chunk_s"] is None and prev is not None:
            arm["gaps"].append(now - prev)
            if len(arm["gaps"]) == 2:
                arm["chunk_s"], arm["end"] = max(arm["gaps"]), now
                tokens = arm.get("tokens")
                if tokens and arm["chunk_s"] > 0:  # patch 15 sizes low chunks from this
                    rate = tokens / arm["chunk_s"]
                    old = getattr(self, "_lc_rate", None)
                    self._lc_rate = rate if old is None else 0.5 * old + 0.5 * rate
        plan = original(self, running_batch, last_batch)
        batch = getattr(plan, "batch_to_run", None)
        mode = getattr(batch, "forward_mode", None)
        if mode is not None and mode.is_extend() and any(_low(r) for r in (batch.reqs or [])):
            tokens = getattr(batch, "extend_num_tokens", None)
            self._ds_arm = {"gaps": [], "chunk_s": None, "end": None, "at": now, "counted": False,
                            "tokens": tokens if isinstance(tokens, int) else None}
        return plan

    return get_next_batch_to_run


def wrap_defer(original):
    def _should_defer_prefill(self):
        now = time.monotonic()
        parked = pp.try_park(self, now) if getattr(self, "chunked_req", None) is not None else False
        upstream = original(self)  # always asked: it counts its own rounds down
        if parked:
            return False  # the normal request that caused the park prefills now
        if upstream:
            return True
        arm = getattr(self, "_ds_arm", None)
        if arm is None or SHARE <= 0:
            return False
        try:
            wanted = normal_decoding(self) and prefill_is_low(self)
        except Exception as exc:  # a bad decision must not stop the scheduler
            _log(f"decision failed, not deferring: {exc!r}", force=True)
            return False
        if not wanted:
            return False
        if arm["chunk_s"] is not None:
            budget = min(SHARE * pressure(self) * arm["chunk_s"], MAX_S)
            if now - arm["end"] >= budget:
                self._ds_arm = None
                return False
        elif now - arm["at"] > 2 * MAX_S + 10:  # no step clock: never defer forever
            self._ds_arm = None
            return False
        _state["deferred"] += 1
        if not arm["counted"]:
            arm["counted"] = True
            _state["cycles"] += 1
            _log(f"deferring low prefill for a decoding normal request "
                 f"(share {SHARE:g}, chunk {arm['chunk_s'] or 0:.2f}s); "
                 f"{_state['cycles']} cycles, {_state['deferred']} deferred steps so far")
        return True

    return _should_defer_prefill


# --- 2. knobs ------------------------------------------------------------------
def _int(lo, hi):
    def check(v):
        return isinstance(v, int) and not isinstance(v, bool) and lo <= v <= hi
    return check, int


def _num(lo, hi):
    def check(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and lo <= v <= hi
    return check, float


def _set_interval(sched, v):
    sched.prefill_decode_interval = v
    sched._prefill_decode_interval_remaining = min(
        getattr(sched, "_prefill_decode_interval_remaining", 0), v)


def _set_module(module, name):
    def apply(sched, v):
        setattr(module, name, v)
    return apply


_this = sys.modules[__name__]
KNOBS = {
    "prefill_decode_interval": (_int(0, 64), _set_interval,
                                lambda s: int(getattr(s, "prefill_decode_interval", 0) or 0)),
    "decode_share": (_num(0, 8), _set_module(_this, "SHARE"), lambda s: SHARE),
    "decode_share_max_s": (_num(0.1, 30), _set_module(_this, "MAX_S"), lambda s: MAX_S),
    "pressure_lo_s": (_num(0, 600), _set_module(_this, "PRESSURE_LO_S"), lambda s: PRESSURE_LO_S),
    "pressure_hi_s": (_num(0, 600), _set_module(_this, "PRESSURE_HI_S"), lambda s: PRESSURE_HI_S),
    "pressure_min": (_num(0, 1), _set_module(_this, "PRESSURE_MIN"), lambda s: PRESSURE_MIN),
    "park": (_int(0, 1), lambda s, v: setattr(pp, "ENABLED", bool(v)), lambda s: int(pp.ENABLED)),
    "park_min_left": (_int(1024, 262144), _set_module(pp, "MIN_LEFT"), lambda s: pp.MIN_LEFT),
    "park_min_chunks": (_int(1, 64), _set_module(pp, "MIN_CHUNKS"), lambda s: pp.MIN_CHUNKS),
    "park_backoff_s": (_num(0, 600), _set_module(pp, "BACKOFF_S"), lambda s: pp.BACKOFF_S),
}


def tunables(sched):
    out = {name: get(sched) for name, (_, _, get) in KNOBS.items()}
    out["deferring"] = getattr(sched, "_ds_arm", None) is not None
    rate = getattr(sched, "_lc_rate", None)
    out["low_chunk_rate_tps"] = round(rate) if rate else None   # patch 15's measured rate
    out["low_chunk_last"] = getattr(sched, "_lc_last", None)
    return out


def handlers(controller, rejected, handler_cls):
    """Entries for SchedulerInternalStateController._update_handlers.
    `rejected` is upstream's UpdateRejected, `handler_cls` its _UpdateHandler."""
    out = {}
    for name, ((check, cast), apply, get) in KNOBS.items():
        def validate(key, value, check=check):
            if not check(value):
                raise rejected(f"Updating {key} to {value!r} is rejected: out of range or wrong type.")

        def do_apply(key, value, cast=cast, apply=apply, get=get):
            sched = controller.scheduler
            before = get(sched)
            apply(sched, cast(value))
            _log(f"{key} = {get(sched)} (was {before}) via /set_internal_state", force=True)
            return None  # applied directly; nothing for upstream's config override

        out[name] = handler_cls(validate, do_apply)
    return out
