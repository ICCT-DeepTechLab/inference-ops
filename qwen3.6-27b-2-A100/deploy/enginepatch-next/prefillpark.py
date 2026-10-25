"""Patch 12: park a low-priority prefill between chunks.

The engine holds ONE request mid-prefill at a time (Scheduler.chunked_req): a
prompt over --chunked-prefill-size (4096) is computed one chunk per step, and
another long prompt cannot start until it is done. Patch 10 sorts the waiting
queue by priority, but a low-priority prompt that has already started keeps the
prefill steps until its last chunk. From 2026-10-22 12:11 to 10-25 09:00 UTC,
183 normal-key requests waited while a tenant-a prefill ran on their replica,
906 s in all (tenant-b 395 s, tenant-c 338 s, owner 130 s on 4K prompts).

What v0.5.22 already provides (read at the pinned tag):
  - Every chunk boundary is published to the prefix cache: get_next_batch_to_run
    calls stash_chunked_request -> checkpoint_kv_cache, which inserts the KV and
    donates the GDN state tracked at the chunk's end (extra_buffer strategy; the
    track seqlen is set in prepare_for_extend, so the checkpoint covers the chunk
    still in flight under the overlap scheduler).
  - A request mid-prefill can be taken back: pause_generation(mode="retract")
    retracts chunked_req with release_req, and the abort path clears chunked_req
    at the top of a step while its last chunk is in flight. The batch result
    processor skips a request with is_retracted set.

So a parked request resumes as an ordinary prefix-cache hit at its last boundary.

1. PARK. stash_chunked_request is wrapped: after upstream's checkpoint, if the
   chunked request has priority < 0 (patch 5/10), at least MIN_LEFT prompt
   tokens to go, has run MIN_CHUNKS chunks since its last park, carries no
   images, no back-off is active, and a labelled request with priority >= 0
   (not a health probe) is waiting, the request is released with upstream's
   release_req (KV row and GDN slots freed; the published prefix stays in the
   tree), chunked_req is cleared and the seat is given back (batch_is_full).
   The same get_next_batch_to_run then builds its prefill batch from the
   waiting queue, normal priority first.

2. HOLD ONE STEP. The parked request's last chunk is still in flight and its
   result is processed after the next batch launches. prepare_for_extend clears
   is_retracted, so re-admitting it in that next batch would make the result
   processor apply the old chunk's result to the resumed request. It is held
   out of the queue and appended back at the following get_next_batch_to_run,
   by which point that result has been processed (and skipped). Appended
   directly, not through _add_request_to_queue: that path's
   --max-queued-requests check can abort a request, and parking must never
   abort anything.

3. BACK-OFF. If the batch built right after a park admits no priority >= 0
   request (it did not fit: KV, seats), parking pauses for BACKOFF_S, so a
   normal request that cannot start does not halve the low request's progress.
   MIN_CHUNKS bounds how often one request is parked: it always progresses.

   A client abort that arrives during the hold is honoured: abort_request is
   wrapped to hand a matching held request back to the waiting queue first.

4. RESUME LOG. When a parked request is admitted again, the prefix it matched
   is compared with the boundary it was parked at; the difference is what was
   recomputed (0 unless its prefix was evicted while it waited). One log
   line per park and per resume.
   Parked requests show retraction_count + 1 (engine.requests num_retractions)
   and appear in /metrics/queue (patch 11) as parked.

SGLANG_PATCH_PARK=0 turns it off. SGLANG_PATCH_PARK_MIN_LEFT (default 8192),
SGLANG_PATCH_PARK_MIN_CHUNKS (2), SGLANG_PATCH_PARK_BACKOFF_S (10). All four
can be changed at runtime through /set_internal_state (patch 13).
"""

import os
import sys
import time

ENABLED = os.environ.get("SGLANG_PATCH_PARK", "1") != "0"
MIN_LEFT = int(os.environ.get("SGLANG_PATCH_PARK_MIN_LEFT", "8192"))
MIN_CHUNKS = max(1, int(os.environ.get("SGLANG_PATCH_PARK_MIN_CHUNKS", "2")))
BACKOFF_S = float(os.environ.get("SGLANG_PATCH_PARK_BACKOFF_S", "10"))
LOG_INTERVAL = 10.0
HEALTH_PREFIX = "HEALTH_CHECK"

_state = {"backoff_until": float("-inf"), "logged_at": float("-inf"),
          "parks": 0, "resumes": 0, "recomputed": 0, "backoffs": 0}


def _log(msg, force=False):
    now = time.monotonic()
    if force or now - _state["logged_at"] >= LOG_INTERVAL:
        _state["logged_at"] = now
        print(f"[prefillpark] {msg}", file=sys.stderr, flush=True)


def _prio(req):
    p = getattr(req, "priority", None)
    return p if isinstance(p, int) and not isinstance(p, bool) else None


def is_normal(req):
    """A key's request at priority >= 0. Unlabelled requests (patch 5 leaves
    them at None) and the router's health probes do not count."""
    p = _prio(req)
    return p is not None and p >= 0 and not str(getattr(req, "rid", "")).startswith(HEALTH_PREFIX)


def waiting_normal(queue):
    for r in queue:
        if is_normal(r):
            return r
    return None


def should_park(sched, req, now):
    """The waiting normal request this park would let in, or None."""
    if not ENABLED:
        return None
    p = _prio(req)
    if p is None or p >= 0:
        return None
    if req.finished() or getattr(req, "multimodal_inputs", None) is not None:
        return None
    if getattr(sched, "enable_hisparse", False) or getattr(sched, "dllm_config", None) is not None:
        return None
    if getattr(req, "extend_end", None) is None:
        return None
    if len(req.origin_input_ids) - req.extend_end < MIN_LEFT:
        return None
    if getattr(req, "_park_chunks", MIN_CHUNKS) < MIN_CHUNKS:
        return None
    if now < _state["backoff_until"]:
        return None
    return waiting_normal(getattr(sched, "waiting_queue", None) or [])


def park(sched, req, normal, now, release):
    """`release` is upstream's release_req."""
    boundary = req.extend_end
    release(req=req, remaing_req_count=1,
            req_to_token_pool=sched.req_to_token_pool,
            token_to_kv_pool_allocator=sched.token_to_kv_pool_allocator,
            tree_cache=sched.tree_cache,
            hisparse_coordinator=getattr(sched, "hisparse_coordinator", None),
            offload_kv=False)
    sched.chunked_req = None
    running = getattr(sched, "running_batch", None)
    if running is not None:
        running.batch_is_full = False
    req._park_boundary = boundary
    req._park_count = getattr(req, "_park_count", 0) + 1
    req._park_chunks = 0
    req._park_awaiting = True
    held = getattr(sched, "_park_held", None)
    if held is None:
        held = sched._park_held = []
    held.append((req, getattr(sched, "_park_step", 0)))
    sched._park_this_step = True
    _state["parks"] += 1
    ts = getattr(normal, "time_stats", None)
    entered = getattr(ts, "wait_queue_entry_time", 0.0) or 0.0
    waited = f"{time.perf_counter() - entered:.1f}s" if entered else "?"
    _log(f"parked {str(req.rid)[:12]} at {boundary}/{len(req.origin_input_ids)} "
         f"(park {req._park_count}) for a priority-{_prio(normal)} request waiting {waited}; "
         f"{_state['parks']} parks, {_state['resumes']} resumes, {_state['recomputed']} tokens recomputed so far", force=True)


_release = []  # upstream's release_req, kept by wrap_stash for try_park


def try_park(sched, now, release=None):
    """Park sched.chunked_req if should_park says so. Called at the chunk
    boundary (stash) and, by patch 13, at every prefill decision: a boundary
    is stashed once, so a normal request that arrives during the decode
    rounds after it would otherwise wait out one more low chunk."""
    req = getattr(sched, "chunked_req", None)
    release = release or (_release[0] if _release else None)
    if req is None or release is None:
        return False
    try:
        normal = should_park(sched, req, now)
    except Exception as exc:  # a bad decision must not stop the scheduler
        _log(f"decision failed, not parking: {exc!r}")
        return False
    if normal is None:
        return False
    park(sched, req, normal, now, release)
    return True


def wrap_stash(original, release):
    _release[:] = [release]

    def stash_chunked_request(self, req):
        original(self, req)
        req._park_chunks = getattr(req, "_park_chunks", MIN_CHUNKS) + 1
        if self.chunked_req is req:
            try_park(self, time.monotonic(), release)

    return stash_chunked_request


def release_held(sched, step):
    """Put back requests parked at an earlier step (their in-flight chunk's
    result has been processed by now)."""
    held = getattr(sched, "_park_held", None)
    if not held:
        return
    keep = []
    for req, at in held:
        if at < step:
            sched.waiting_queue.append(req)
        else:
            keep.append((req, at))
    sched._park_held = keep


def wrap_abort(original):
    """A client that leaves while its request is held must still abort it.
    Upstream looks in chunked_req, the waiting queue and the running batch; a
    held request is in none of them, so it is handed back to the waiting queue
    first, where the waiting-queue abort pops it before anything can admit it.
    Without this it would run on for a client that is gone (the 2026-09-16
    orphan stall)."""

    def abort_request(self, recv_req):
        held = getattr(self, "_park_held", None)
        if held:
            keep = []
            for req, at in held:
                if recv_req.abort_all or str(req.rid).startswith(recv_req.rid):
                    self.waiting_queue.append(req)
                else:
                    keep.append((req, at))
            self._park_held = keep
        return original(self, recv_req)

    return abort_request


def after_batch(plan, now):
    batch = getattr(plan, "batch_to_run", None)
    reqs = list(getattr(batch, "reqs", None) or [])
    mode = getattr(batch, "forward_mode", None)
    if mode is None or not mode.is_extend():
        return
    for r in reqs:
        if getattr(r, "_park_awaiting", False):
            r._park_awaiting = False
            lost = max(0, r._park_boundary - (getattr(r, "prefix_len", 0) or 0))
            _state["resumes"] += 1
            _state["recomputed"] += lost
            _log(f"resumed {str(r.rid)[:12]} from {r.prefix_len} (parked at {r._park_boundary}): "
                 f"{lost} tokens recomputed", force=True)


def wrap_next_batch(original):
    def get_next_batch_to_run(self, running_batch, last_batch):
        step = self._park_step = getattr(self, "_park_step", 0) + 1
        release_held(self, step)
        self._park_this_step = False
        plan = original(self, running_batch, last_batch)
        now = time.monotonic()
        if self._park_this_step:
            batch = getattr(plan, "batch_to_run", None)
            if not any(is_normal(r) for r in (getattr(batch, "reqs", None) or [])):
                _state["backoff_until"] = now + BACKOFF_S
                _state["backoffs"] += 1
                _log(f"the park admitted no normal request (it did not fit); not parking for {BACKOFF_S:.0f} s")
        after_batch(plan, now)
        return plan

    return get_next_batch_to_run
