"""Patch 10: a low-priority lane inside shortest-prefill-first.

Upstream priority scheduling cannot be used here. v0.5.22 asserts at boot
unless --schedule-policy is fcfs or lof (arg_groups/validation_hook.py:280),
and the shortest-prefill-first sort ignores Req.priority. SPF is what lets a
short prompt share a chunk with a long prefill and serves the router's
1-token health probe at once (UPGRADE_v0.5.21.md, step 2), so it stays, and
this patch adds the lane to it instead. --enable-priority-scheduling stays
off, so upstream's preemption and priority aborts never run.

Where the priority comes from: patch 5 (keypolicy.py) sets every request's
priority from its key's policy entry, default 0, and overwrites whatever the
client sent, so a client cannot pick its own lane. Without the scheduler
hooks below a priority changes nothing (upstream ignores it with priority
scheduling off).

1. ORDER. The SPF sort key gains the priority in front:
   (-priority, deferred duplicate prefix, prefill work, arrival). Higher
   values go first. With every priority 0 the order is exactly upstream's.

2. SEATS. While the cap is on, a request with priority < 0 is admitted only
   while fewer than LOW_MAX of the replica's running requests (the decode
   batch, plus this round's admissions including the continuing chunk) are
   low-priority. The cap is on only while other keys use this replica: a
   request with priority >= 0 was waiting or running here within the last
   ACTIVE_S seconds. Only keys count: patch 5 leaves unlabelled requests at
   None (the engine's warm-up held the cap on for the first 10 minutes of
   every boot), and health probes (rid HEALTH_CHECK_*) are skipped too. Off-peak the low lane gets every seat; measured on r1 2026-10-22,
   a cap that held the seat with nobody else around only made tenant-a
   wait (queue p50 5.6 s against 0.0 s on r0, 2 other requests in 26 min).

   TOKENS. While the cap is on, a low-priority request is also admitted only
   if the low lane's context tokens (prompt + output of its running and
   admitted requests) plus its own stay within LOW_TOKENS. A seat is the
   wrong unit for 110-140K agent contexts: on r1 2026-10-22 three of them
   filled the 381,504-token pool, and other keys' 72-81K requests waited
   32-73 s with the fourth seat free. LOW_TOKENS 260,000 leaves ~120K for
   everyone else. A low request is always admitted when no other low request
   holds a seat, so one context larger than the budget cannot stall the lane.
   Because the queue is sorted by priority first, the first refused
   low-priority request is followed only by other low-priority ones, so
   returning OTHER (stop admitting this round) skips nobody who could run.
   No running request is ever evicted.

3. CHUNK RESERVATION. SPF shrinks a continuing chunk to leave room for
   shorter waiting requests. While the cap is on and the low seats or tokens are full, low-priority
   requests cannot be admitted, so they are left out of that reservation;
   otherwise the chunk would shrink for requests the seat cap then refuses.

SGLANG_PATCH_LANE=0 turns 1-3 off. SGLANG_PATCH_LANE_LOW_MAX sets LOW_MAX
(default 3 of --max-running-requests 4; at or above max-running the cap
never binds; values below 1 are raised to 1 so the lane cannot starve).
SGLANG_PATCH_LANE_ACTIVE_S sets ACTIVE_S (default 600; 0 = cap never on).
SGLANG_PATCH_LANE_LOW_TOKENS sets LOW_TOKENS (default 260000; 0 = no token
budget, seats only).
"""

import os
import sys
import time

ENABLED = os.environ.get("SGLANG_PATCH_LANE", "1") != "0"
LOW_MAX = max(1, int(os.environ.get("SGLANG_PATCH_LANE_LOW_MAX", "3")))
ACTIVE_S = float(os.environ.get("SGLANG_PATCH_LANE_ACTIVE_S", "600"))
LOW_TOKENS = int(os.environ.get("SGLANG_PATCH_LANE_LOW_TOKENS", "260000"))
LOG_INTERVAL = 60.0
HEALTH_PREFIX = "HEALTH_CHECK"

_stats = {"logged_at": 0.0, "capped": 0}
# Monotonic time a request with priority >= 0 was last seen waiting or
# running; whether the cap is on, as last logged.
_lane = {"normal_at": float("-inf"), "on": False}


def prio(req):
    p = getattr(req, "priority", None)
    return p if isinstance(p, int) else 0


def is_low(req):
    return prio(req) < 0


def tokens(req):
    return len(req.origin_input_ids) + len(req.output_ids)


def low_usage(reqs):
    """(seats, context tokens) held by low-priority requests."""
    seen = set()
    n = t = 0
    for r in reqs:
        if id(r) in seen or not is_low(r):
            continue
        seen.add(id(r))
        n += 1
        t += tokens(r)
    return n, t


def low_seats(reqs):
    return low_usage(reqs)[0]


def lane_full(seats, held, incoming=0):
    """Whether one more low request (of `incoming` tokens) must wait."""
    if seats >= LOW_MAX:
        return True
    return bool(LOW_TOKENS) and seats > 0 and held + incoming > LOW_TOKENS


def note_normal(reqs):
    """Called every admission round with the waiting and running requests.
    Only a key's request counts: an int priority >= 0 (unlabelled is None)."""
    for r in reqs:
        p = getattr(r, "priority", None)
        if isinstance(p, int) and p >= 0 \
                and not str(getattr(r, "rid", "")).startswith(HEALTH_PREFIX):
            _lane["normal_at"] = time.monotonic()
            if not _lane["on"]:
                _lane["on"] = True
                print(f"[prioritylane] cap on: another key is active "
                      f"(low lane held to {LOW_MAX} seats for {ACTIVE_S:.0f} s after its last request)",
                      file=sys.stderr, flush=True)
            return


def cap_on():
    on = time.monotonic() - _lane["normal_at"] < ACTIVE_S
    if _lane["on"] and not on:
        _lane["on"] = False
        print("[prioritylane] cap off: no other key active, the low lane may use every seat",
              file=sys.stderr, flush=True)
    return on


def sort_shortest_prefill(work):
    """The SPF sort with the priority in front. `work` is upstream's
    SchedulePolicy._shortest_prefill_work."""

    def _sort(waiting_queue, temporary_deprioritized):
        waiting_queue.sort(
            key=lambda r: (
                -prio(r),
                r.rid in temporary_deprioritized,
                work(r),
                r.time_stats.wait_queue_entry_time,
            )
        )

    return _sort


def wrap_calc_priority(original):
    def calc_priority(self, waiting_queue, running_batch=None, *args, **kwargs):
        reqs = getattr(running_batch, "reqs", None) or []
        note_normal(waiting_queue)
        note_normal(reqs)
        self._lane_low_running, self._lane_low_tokens = low_usage(reqs)
        return original(self, waiting_queue, running_batch, *args, **kwargs)

    return calc_priority


def wrap_chunk_limit(original):
    def shortest_prefill_chunk_limit(self, chunked_req, waiting_queue, budget, page_size):
        seats = getattr(self, "_lane_low_running", 0)
        held = getattr(self, "_lane_low_tokens", 0)
        if is_low(chunked_req):
            seats += 1
            held += tokens(chunked_req)
        if cap_on() and lane_full(seats, held):
            waiting_queue = [r for r in waiting_queue if not is_low(r)]
        return original(self, chunked_req, waiting_queue, budget, page_size)

    return shortest_prefill_chunk_limit


def wrap_add_one_req(original, refuse):
    """`refuse` is AddReqResult.OTHER."""

    def add_one_req(self, req, *args, **kwargs):
        if is_low(req) and cap_on():
            running = getattr(getattr(self, "running_batch", None), "reqs", None) or []
            seats, held = low_usage(list(running) + list(self.can_run_list))
            if lane_full(seats, held, tokens(req)):
                _note_capped(seats, held)
                return refuse
        return original(self, req, *args, **kwargs)

    return add_one_req


def _note_capped(seats, held):
    _stats["capped"] += 1
    now = time.monotonic()
    if now - _stats["logged_at"] >= LOG_INTERVAL:
        _stats["logged_at"] = now
        print(f"[prioritylane] low-priority lane full ({seats}/{LOW_MAX} seats, "
              f"{held}/{LOW_TOKENS} tokens): {_stats['capped']} admissions deferred so far",
              file=sys.stderr, flush=True)
