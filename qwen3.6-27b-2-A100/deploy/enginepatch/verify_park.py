"""Offline check of patch 12 (prefillpark.py) in the pinned image, no GPU.

    IMG=$(docker inspect qwen36-27b-r1 --format '{{.Image}}')
    docker run --rm --cpuset-cpus 48-55 --network none -e HF_HUB_OFFLINE=1 \\
      -e PYTHONPATH=/opt/enginepatch -e PROMETHEUS_MULTIPROC_DIR=/tmp/prom \\
      -v $PWD/deploy/enginepatch-next:/opt/enginepatch:ro \\
      --entrypoint python3 $IMG /opt/enginepatch/verify_park.py

1. The hooks install on the real Scheduler (stash, step entry, abort).
2. The decision on real Reqs: only a priority < 0 chunked prompt with MIN_LEFT
   to go, MIN_CHUNKS since its last park, no images, no back-off, and a
   labelled priority >= 0 request waiting (not a probe, not unlabelled).
3. A park through upstream's checkpoint_kv_cache and the real
   Req.reset_for_retract: the boundary is checkpointed first, chunked_req is
   cleared, the seat is freed, the request is retracted and held.
4. Hold one step: not back in the queue in the step that parked it, back at the
   next; resumed from its boundary (0 recomputed) or not (counted).
5. Back-off when the park let no normal request in; MIN_CHUNKS between parks.
6. A client abort during the hold reaches the request.
7. Patch 11's snapshot lists a held request as parked.
8. Everything else is untouched: a normal chunked prompt is only stashed.
"""

import json
import os
import sys
import time
from array import array
from types import SimpleNamespace

os.makedirs(os.environ.setdefault("PROMETHEUS_MULTIPROC_DIR", "/tmp/prom"), exist_ok=True)

import sglang.srt.managers.scheduler as sched  # noqa: E402
from sglang.srt.managers.schedule_batch import Req  # noqa: E402
from sglang.srt.mem_cache.common import checkpoint_kv_cache  # noqa: E402
from sglang.srt.model_executor.forward_batch_info import ForwardMode  # noqa: E402
from sglang.srt.sampling.sampling_params import SamplingParams  # noqa: E402
import prefillpark as pp  # noqa: E402
import queuesnap as qs  # noqa: E402

fails = 0


def check(label, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {label}{'  ' + str(detail)[:200] if detail else ''}")


# --- 1. hooks -------------------------------------------------------------------
S = sched.Scheduler
check("park hooks installed", getattr(S, "_prefill_park", False))
# The step entry is patch 13's (decodeshare) when it is loaded, wrapping this one.
check("stash, step entry and abort are the patch's",
      S.stash_chunked_request.__module__ == "prefillpark" and S.abort_request.__module__ == "prefillpark"
      and S.get_next_batch_to_run.__module__ in ("prefillpark", "decodeshare"),
      [getattr(S, n).__module__ for n in ("stash_chunked_request", "get_next_batch_to_run", "abort_request")])
check("defaults: 8192 left, 2 chunks, 10 s back-off",
      (pp.MIN_LEFT, pp.MIN_CHUNKS, pp.BACKOFF_S) == (8192, 2, 10.0))


# --- helpers ----------------------------------------------------------------------
def req(rid, prompt, priority=None, extend_end=None, waited=None):
    r = Req(rid, "", array("q", [1] * prompt), SamplingParams())
    r.priority = priority
    r.extend_end = extend_end
    if waited is not None:
        r.time_stats.wait_queue_entry_time = time.perf_counter() - waited
    return r


class Tree:
    def __init__(self):
        self.checkpoints = []

    def checkpoint(self, r, *, up_to):
        self.checkpoints.append((r.rid, up_to))


def scheduler(chunked, waiting):
    s = object.__new__(S)
    s.__dict__.update(chunked_req=chunked, waiting_queue=list(waiting), tree_cache=Tree(),
                      running_batch=SimpleNamespace(batch_is_full=True, reqs=[]),
                      req_to_token_pool="pool", token_to_kv_pool_allocator="alloc",
                      hisparse_coordinator=None, enable_hisparse=False, dllm_config=None)
    return s


released = []


def fake_release(**kw):
    """What upstream's release_req does to the Req itself, without real pools."""
    released.append(kw)
    kw["req"].reset_for_retract()


def upstream_stash(self, r):
    checkpoint_kv_cache(r, self.tree_cache)  # non-disagg branch of the real stash


stash = pp.wrap_stash(upstream_stash, fake_release)


def reset_state():
    pp._state.update(backoff_until=float("-inf"), parks=0, resumes=0, recomputed=0, backoffs=0)
    released.clear()


# --- 2. decision --------------------------------------------------------------------
now = time.monotonic()
normal = req("n1", 4000, priority=0, waited=3)


def decide(chunk, waiting, **state):
    reset_state()
    pp._state.update(state)
    return pp.should_park(scheduler(chunk, waiting), chunk, now)


low = lambda **kw: req("low", 118000, priority=-10, extend_end=kw.pop("at", 61440), **kw)  # noqa: E731
check("low prompt, 56K to go, normal waiting -> park", decide(low(), [normal]) is normal)
check("normal-priority chunked prompt -> no", decide(req("x", 118000, priority=0, extend_end=4096), [normal]) is None)
check("unlabelled chunked prompt -> no", decide(req("x", 118000, priority=None, extend_end=4096), [normal]) is None)
check("under MIN_LEFT to go -> no", decide(low(at=118000 - 8000), [normal]) is None)
check("exactly MIN_LEFT to go -> park", decide(low(at=118000 - 8192), [normal]) is normal)
r_mm = low()
r_mm.multimodal_inputs = object()
check("carries images -> no", decide(r_mm, [normal]) is None)
check("only low, unlabelled and probe requests waiting -> no",
      decide(low(), [req("l2", 9000, priority=-10), req("u", 900), req("HEALTH_CHECK_1", 1, priority=0)]) is None)
check("normal behind them in the queue -> park",
      decide(low(), [req("u", 900), req("HEALTH_CHECK_1", 1, priority=0), normal]) is normal)
r_recent = low()
r_recent._park_chunks = 1
check("parked one chunk ago -> no", decide(r_recent, [normal]) is None)
check("back-off active -> no", decide(low(), [normal], backoff_until=now + 5) is None)
saved, pp.ENABLED = pp.ENABLED, False
check("SGLANG_PATCH_PARK=0 -> no", decide(low(), [normal]) is None)
pp.ENABLED = saved


# --- 3. a park ------------------------------------------------------------------------
reset_state()
r = low()
s = scheduler(r, [normal])
s._park_step = 1
stash(s, r)
check("upstream checkpoint ran first, at the boundary", s.tree_cache.checkpoints == [("low", 61440)])
check("released through upstream's release_req args",
      len(released) == 1 and released[0]["req"] is r and released[0]["offload_kv"] is False
      and released[0]["tree_cache"] is s.tree_cache and released[0]["remaing_req_count"] == 1)
check("chunked_req cleared, seat freed", s.chunked_req is None and s.running_batch.batch_is_full is False)
check("request retracted (result of its in-flight chunk will be skipped)",
      r.is_retracted and r.inflight_middle_chunks == 0 and r.retraction_count == 1)
check("held, not in the queue", [x for x, _ in s._park_held] == [r] and r not in s.waiting_queue)
check("boundary remembered", r._park_boundary == 61440 and r._park_count == 1 and r._park_awaiting)


# --- 4./5. steps around the park through the real step-entry wrapper ------------
def batch(*reqs, mode=ForwardMode.EXTEND):
    return SimpleNamespace(batch_to_run=SimpleNamespace(reqs=list(reqs), forward_mode=mode))


reset_state()
r = low()
s = scheduler(r, [normal])
steps = []


def step_park(self, running, last):
    stash(self, self.chunked_req)          # where upstream's get_next_batch_to_run stashes
    steps.append([x.rid for x in self.waiting_queue])
    return batch(normal)                    # the normal request got the prefill step


def step_resume(self, running, last):
    steps.append([x.rid for x in self.waiting_queue])
    assert r in self.waiting_queue
    self.waiting_queue.remove(r)
    r.prefix_len = 61440                    # matched its whole published prefix
    return batch(r)


nxt = pp.wrap_next_batch(step_park)
nxt(s, None, None)
check("step 1: parked, held out of the queue for this step", steps[0] == ["n1"] and len(s._park_held) == 1)
check("step 1: a normal request was admitted -> no back-off", pp._state["backoffs"] == 0)
nxt2 = pp.wrap_next_batch(step_resume)
nxt2(s, None, None)
check("step 2: back in the queue", steps[1] == ["n1", "low"] and not s._park_held)
check("step 2: resumed at its boundary, 0 recomputed",
      pp._state["resumes"] == 1 and pp._state["recomputed"] == 0 and not r._park_awaiting)

reset_state()
r2 = low()
r2._park_boundary, r2._park_awaiting, r2.prefix_len = 61440, True, 4096
pp.after_batch(batch(r2), time.monotonic())
check("prefix evicted while parked: recompute counted", pp._state["recomputed"] == 61440 - 4096)

reset_state()
r = low()
s = scheduler(r, [normal])
nobody = pp.wrap_next_batch(lambda self, a, b: (stash(self, self.chunked_req), batch())[1])
nobody(s, None, None)
check("park that admitted no normal request -> back-off", pp._state["backoffs"] == 1
      and pp._state["backoff_until"] > time.monotonic() + 9)
s2 = scheduler(low(), [normal])
check("during the back-off nothing is parked", pp.should_park(s2, s2.chunked_req, time.monotonic()) is None)

reset_state()
r = low()
s = scheduler(r, [normal])
stash(s, r)
s.chunked_req = r                           # resumed and chunking again
r.is_retracted = False
r.extend_end = 65536
stash(s, r)
check("one chunk after a park: not parked again", len(released) == 1 and s.chunked_req is r)
r.extend_end = 69632
stash(s, r)
check("two chunks after: parked again", len(released) == 2 and s.chunked_req is None and r._park_count == 2)


# --- 6. abort during the hold -------------------------------------------------------
reset_state()
r = low()
s = scheduler(r, [normal])
stash(s, r)
seen = {}


def upstream_abort(self, recv):
    seen["in_queue"] = r in self.waiting_queue


pp.wrap_abort(upstream_abort)(s, SimpleNamespace(rid="low", abort_all=False))
check("abort during the hold finds the request in the waiting queue", seen.get("in_queue") and not s._park_held)
r3 = low()
s = scheduler(r3, [normal])
stash(s, r3)
pp.wrap_abort(lambda self, recv: None)(s, SimpleNamespace(rid="other", abort_all=False))
check("an abort for another rid leaves it held", [x for x, _ in s._park_held] == [r3])


# --- 7. snapshot ----------------------------------------------------------------------
s.max_running_requests, s.max_total_num_tokens, s.last_batch = 4, 381504, None
s.pool_stats_observer = SimpleNamespace(get_pool_stats=lambda: SimpleNamespace(
    get_kv_token_stats=lambda: (1000, 0.01), mamba_num_used=None))
snap = qs.snapshot(s)
held = [d for d in snap["waiting"] if d.get("parked")]
check("snapshot lists the held request as parked, with its park count",
      len(held) == 1 and held[0]["rid"] == "low" and held[0]["parks"] == 1, json.dumps(held))
json.dumps(snap)


# --- 8. everything else untouched ------------------------------------------------------
reset_state()
rn = req("big-normal", 118000, priority=0, extend_end=4096)
s = scheduler(rn, [normal])
stash(s, rn)
check("normal chunked prompt: only stashed", not released and s.chunked_req is rn
      and s.tree_cache.checkpoints == [("big-normal", 4096)])

print(f"\n{'ALL PASS' if not fails else f'{fails} FAILED'}")
sys.exit(1 if fails else 0)
