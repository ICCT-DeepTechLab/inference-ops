"""Offline check of patch 13 (decodeshare.py) in the pinned image, no GPU.

    IMG=$(docker inspect qwen36-27b-r1 --format '{{.Image}}')
    docker run --rm --cpuset-cpus 48-55 --network none -e HF_HUB_OFFLINE=1 \\
      -e PYTHONPATH=/opt/enginepatch -e PROMETHEUS_MULTIPROC_DIR=/tmp/prom \\
      -v $PWD/deploy/enginepatch-next:/opt/enginepatch:ro \\
      --entrypoint python3 $IMG /opt/enginepatch/verify_share.py

1. Hooks: the real Scheduler's step entry and _should_defer_prefill, and the
   real SchedulerInternalStateController's handler table.
2. When: only a decoding priority >= 0 request and a low next prefill defer.
3. How long: SHARE x the chunk, read from the step clock with and without the
   overlap scheduler's one-step lag; capped at MAX_S; upstream's own deferral
   still wins.
4. Patch 12's park is retried at the prefill decision.
5. Knobs through upstream's set_internal_state: applied, range-checked,
   unknown keys still refused; shown in the queue snapshot.
"""

import os
import sys
import time
from array import array
from types import SimpleNamespace

os.makedirs(os.environ.setdefault("PROMETHEUS_MULTIPROC_DIR", "/tmp/prom"), exist_ok=True)

import sglang.srt.managers.scheduler as sched  # noqa: E402
import sglang.srt.managers.scheduler_components.internal_state as ist  # noqa: E402
from sglang.srt.managers.io_struct import SetInternalStateReq  # noqa: E402
from sglang.srt.managers.schedule_batch import Req  # noqa: E402
from sglang.srt.model_executor.forward_batch_info import ForwardMode  # noqa: E402
from sglang.srt.sampling.sampling_params import SamplingParams  # noqa: E402
import decodeshare as ds  # noqa: E402
import prefillpark as pp  # noqa: E402
import queuesnap as qs  # noqa: E402

fails = 0


def check(label, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {label}{'  ' + str(detail)[:200] if detail else ''}")


# --- 1. hooks -------------------------------------------------------------------
S = sched.Scheduler
check("decode share hooks installed", getattr(S, "_decode_share", False)
      and S._should_defer_prefill.__module__ == "decodeshare"
      and S.get_next_batch_to_run.__module__ == "decodeshare")
check("knobs joined the internal-state handler table",
      getattr(ist.SchedulerInternalStateController, "_patch_knobs", False))
check("defaults: share 1, at most 4 s", (ds.SHARE, ds.MAX_S) == (1.0, 4.0))


# --- helpers ------------------------------------------------------------------------
def req(rid, prompt, priority=None):
    r = Req(rid, "", array("q", [1] * prompt), SamplingParams())
    r.priority = priority
    return r


class Clock:
    t = 1000.0

    def __call__(self):
        return self.t


clock = Clock()
ds.time = SimpleNamespace(monotonic=clock, perf_counter=time.perf_counter)  # the step clock only


def scheduler(chunked=None, waiting=(), decoding=()):
    s = object.__new__(S)
    s.__dict__.update(chunked_req=chunked, waiting_queue=list(waiting), last_batch=None,
                      running_batch=SimpleNamespace(reqs=list(decoding), batch_is_full=False))
    return s


def batch(*reqs, mode):
    return SimpleNamespace(batch_to_run=SimpleNamespace(reqs=list(reqs), forward_mode=mode))


low = req("low", 118000, priority=-10)
talker = req("talk", 3000, priority=0)
normal_wait = req("nw", 3000, priority=0)

# --- 2. when ------------------------------------------------------------------------
check("normal decoding + low chunked prefill -> wanted",
      ds.normal_decoding(scheduler(low, [], [talker])) and ds.prefill_is_low(scheduler(low, [], [talker])))
check("only low requests decoding -> not wanted",
      not ds.normal_decoding(scheduler(low, [], [req("l2", 10, priority=-10)])))
check("unlabelled decoding -> not wanted", not ds.normal_decoding(scheduler(low, [], [req("u", 10)])))
check("normal waiting -> the prefill is not low", not ds.prefill_is_low(scheduler(low, [normal_wait], [talker])))
check("unlabelled waiting -> the prefill is not low", not ds.prefill_is_low(scheduler(low, [req("u", 10)], [talker])))
check("probe waiting behind a low chunk -> still low",
      ds.prefill_is_low(scheduler(low, [req("HEALTH_CHECK_1", 1, priority=0)], [talker])))
check("normal chunked prefill -> not low", not ds.prefill_is_low(scheduler(req("nc", 9000, priority=0), [], [talker])))
check("low waiting, nothing chunked -> low", ds.prefill_is_low(scheduler(None, [req("l3", 900, priority=-10)], [talker])))
check("nothing to prefill -> not low", not ds.prefill_is_low(scheduler(None, [], [talker])))
fresh = req("fresh", 3000, priority=0)
s_last = scheduler(low, [], [])
s_last.last_batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND, reqs=[low, fresh])
check("a normal request whose prefill just ran counts as decoding", ds.normal_decoding(s_last))


# --- 3. how long --------------------------------------------------------------------
def upstream_interval_1():
    """Upstream's _should_defer_prefill with --prefill-decode-interval 1."""
    def defer(self):
        if self._remaining == 0:
            return False
        self._remaining -= 1
        return True
    return defer


def run(chunk_s, decode_s, overlap, steps=200, normal_waiting_at=None):
    """Drive the wrapped step entry and deferral through a fake GPU timeline.
    Returns the decode seconds between the first two low chunks."""
    clock.t = 1000.0
    s = scheduler(low, [], [talker])
    s._remaining = 0
    defer = ds.wrap_defer(upstream_interval_1())
    timeline = []
    pending = [None]  # overlap: the previous batch's duration lands one step late

    def original(self, running_batch, last_batch):
        if defer(self):
            kind = "decode"
        else:
            kind = "low"
        if kind == "low":
            self._remaining = 1
        timeline.append((clock.t, kind))
        return batch(low, mode=ForwardMode.EXTEND) if kind == "low" else batch(talker, mode=ForwardMode.DECODE)

    step = ds.wrap_next_batch(original)
    for i in range(steps):
        if normal_waiting_at is not None and i == normal_waiting_at:
            s.waiting_queue.append(normal_wait)
        plan = step(s, None, None)
        dur = chunk_s if plan.batch_to_run.forward_mode.is_extend() else decode_s
        if overlap:
            prev, pending[0] = pending[0], dur
            clock.t += prev if prev is not None else decode_s
        else:
            clock.t += dur
    lows = [t for t, k in timeline if k == "low"]
    return timeline, lows


for overlap in (False, True):
    tl, lows = run(1.6, 0.06, overlap)
    n_dec = sum(1 for t, k in tl if k == "decode" and lows[0] < t < lows[1])
    gap = lows[1] - lows[0]
    check(f"{'overlap' if overlap else 'plain'}: decode rounds between low chunks ~ chunk / decode",
          24 <= n_dec <= 30, f"{n_dec} rounds, {gap:.2f}s between chunk starts")
    check(f"{'overlap' if overlap else 'plain'}: low prefill still gets ~half the time",
          2.9 <= gap <= 3.6, f"{gap:.2f}s per cycle for a 1.6s chunk")

saved = ds.SHARE
ds.SHARE = 0.5
tl, lows = run(1.6, 0.06, False)
check("share 0.5 -> about half as many decode rounds",
      11 <= sum(1 for t, k in tl if k == "decode" and lows[0] < t < lows[1]) <= 16)
ds.SHARE = 0
tl, lows = run(1.6, 0.06, False)
check("share 0 -> upstream's one decode round per chunk",
      sum(1 for t, k in tl if k == "decode" and lows[0] < t < lows[1]) == 1)
ds.SHARE = saved
tl, lows = run(10.0, 0.06, False)
gap = lows[1] - lows[0]
check("a 10 s chunk defers at most MAX_S", 13.9 <= gap <= 14.3, f"{gap:.2f}s")

# a normal request arrives mid-deferral: the next decision prefills it
clock.t = 1000.0
s = scheduler(low, [], [talker])
s._remaining = 0
s._ds_arm = {"gaps": [1.6, 0.06], "chunk_s": 1.6, "end": clock.t, "at": clock.t - 1.7, "counted": True}
d = ds.wrap_defer(upstream_interval_1())
check("deferring while only low waits", d(s))
s.waiting_queue.append(normal_wait)
check("normal request waiting -> no deferral", not d(s))
s.waiting_queue.clear()
s.running_batch.reqs = []
check("the normal request finished decoding -> no deferral", not d(s))
s.running_batch.reqs = [talker]
s._remaining = 1
ds.SHARE = 0
check("upstream's own deferral still answers yes", d(s))
ds.SHARE = saved

# --- 4. the park retried at the decision ------------------------------------------
released = []


def fake_release(**kw):
    released.append(kw["req"].rid)
    kw["req"].reset_for_retract()


pp._release[:] = [fake_release]
pp._state.update(backoff_until=float("-inf"))
lowp = req("lowp", 118000, priority=-10)
lowp.extend_end = 61440
lowp.prefix_len = 61440   # stashed already: no new stash this step
lowp._park_chunks = 2
s = scheduler(lowp, [normal_wait], [talker])
s.__dict__.update(tree_cache=None, req_to_token_pool=None, token_to_kv_pool_allocator=None,
                  hisparse_coordinator=None, enable_hisparse=False, dllm_config=None, _remaining=0)
check("normal arrives after the stash -> parked at the decision, prefill runs now",
      d(s) is False and released == ["lowp"] and s.chunked_req is None
      and [x for x, _ in s._park_held] == [lowp])

# --- 5. knobs -----------------------------------------------------------------------
ctl = object.__new__(ist.SchedulerInternalStateController)
fake = SimpleNamespace(prefill_decode_interval=1, _prefill_decode_interval_remaining=1, max_running_requests=4)
ctl.scheduler = fake


def put(**kw):
    return ctl.set_internal_state(SetInternalStateReq(server_args=kw)).updated


check("prefill_decode_interval set live", put(prefill_decode_interval=0) and fake.prefill_decode_interval == 0
      and fake._prefill_decode_interval_remaining == 0)
check("decode_share set live", put(decode_share=0.5) and ds.SHARE == 0.5)
check("several at once", put(decode_share_max_s=2.5, park_min_left=16384) and ds.MAX_S == 2.5 and pp.MIN_LEFT == 16384)
check("park off and on", put(park=0) and pp.ENABLED is False and put(park=1) and pp.ENABLED is True)
check("out of range refused, nothing applied", not put(decode_share=9) and ds.SHARE == 0.5)
check("one bad key refuses the whole update", not put(decode_share=0.25, park_min_chunks=0) and ds.SHARE == 0.5)
check("unknown key still refused", not put(max_running_requests=8))
check("upstream's own keys still there", "speculative_accept_threshold_single" in ctl._update_handlers())
t = ds.tunables(fake)
check("tunables report the values in force", t["decode_share"] == 0.5 and t["prefill_decode_interval"] == 0
      and t["park_min_left"] == 16384 and t["park"] == 1, t)
put(decode_share=1, decode_share_max_s=4, park_min_left=8192, prefill_decode_interval=1)

s = scheduler(None, [], [])
s.max_running_requests, s.max_total_num_tokens, s.prefill_decode_interval = 4, 381504, 1
s.pool_stats_observer = SimpleNamespace(get_pool_stats=lambda: SimpleNamespace(
    get_kv_token_stats=lambda: (1000, 0.01), mamba_num_used=None))
snap = qs.snapshot(s)
check("queue snapshot carries the tunables", snap.get("tunables", {}).get("decode_share") == 1.0, snap.get("tunables"))


# --- 6. patch 15: low chunk size, pressure ---------------------------------------
import lowchunk as lc  # noqa: E402

check("low chunk hook installed", getattr(S, "_low_chunk", False)
      and S.get_new_batch_prefill.__module__ == "lowchunk")
check("defaults: 0.4 s target, 512 minimum, pressure 30/90 s -> x0.25",
      (lc.TARGET_S, lc.MIN_TOKENS, ds.PRESSURE_LO_S, ds.PRESSURE_HI_S, ds.PRESSURE_MIN) == (0.4, 512, 30.0, 90.0, 0.25))


def lsched(rate=None, waiting=(), decoding=(talker,)):
    s = scheduler(low, list(waiting), list(decoding))
    s.chunked_prefill_size = 4096
    if rate:
        s._lc_rate = rate
    return s


check("nobody normal decoding -> configured size", lc.choose(lsched(decoding=())) is None)
check("normal decoding, no rate yet -> 1024", lc.choose(lsched()) == 1024)
check("rate 6000 tok/s -> 0.4 s = 2304 (256-aligned)", lc.choose(lsched(6000)) == 2304)
check("fast rate -> capped at the configured size (None)", lc.choose(lsched(20000)) is None)
check("slow rate -> the minimum 512", lc.choose(lsched(500)) == 512)
check("normal waiting -> configured size", lc.choose(lsched(6000, waiting=[normal_wait])) is None)
check("normal chunked prompt -> configured size",
      lc.choose(SimpleNamespace(**{**lsched(6000).__dict__, "chunked_req": req("nc", 9000, priority=0)})) is None)
lc.FIXED = 2048
check("low_chunk_tokens 2048 -> 2048", lc.choose(lsched(6000)) == 2048)
lc.FIXED, lc.FORCE = 1024, True
check("low_chunk_force -> applies with nobody decoding", lc.choose(lsched(decoding=())) == 1024)
lc.FIXED, lc.FORCE, saved_t = 0, False, lc.TARGET_S
lc.TARGET_S = 0
check("target 0 -> off", lc.choose(lsched(6000)) is None)
lc.TARGET_S = saved_t

seen = {}


def fake_prefill(self, running_batch):
    seen["size"] = self.chunked_prefill_size
    return "plan"


sp = lsched(6000)
wrapped = lc.wrap_prefill(fake_prefill)
check("the step sees the chosen size, and the configured one is restored",
      wrapped(sp, None) == "plan" and seen["size"] == 2304 and sp.chunked_prefill_size == 4096)

# measured rate from patch 13's step clock
clock.t = 1000.0
s = scheduler(low, [], [talker])
s._remaining = 0
step = ds.wrap_next_batch(lambda self, a, b: SimpleNamespace(batch_to_run=SimpleNamespace(
    reqs=[low], forward_mode=ForwardMode.EXTEND, extend_num_tokens=4096)))
step(s, None, None)
clock.t += 1.6
step2 = ds.wrap_next_batch(lambda self, a, b: batch(talker, mode=ForwardMode.DECODE))
step2(s, None, None)
clock.t += 0.06
step2(s, None, None)
check("low chunk rate measured: 4096 tokens / 1.6 s", abs((s._lc_rate or 0) - 2560) < 1, s._lc_rate)

# pressure
def aged(seconds):
    r = req(f"old{seconds}", 9000, priority=-10)
    r.time_stats.wait_queue_entry_time = time.perf_counter() - seconds
    return r


check("oldest low waiting 10 s -> full share", ds.pressure(scheduler(low, [aged(10)], [talker])) == 1.0)
check("60 s -> 0.625", abs(ds.pressure(scheduler(low, [aged(60)], [talker])) - 0.625) < 0.01)
check("100 s -> 0.25", ds.pressure(scheduler(low, [aged(100)], [talker])) == 0.25)
check("normal requests' age does not count", ds.pressure(scheduler(low, [], [talker])) == 1.0)

ctl.scheduler = fake
check("patch 15 knobs through set_internal_state",
      put(low_chunk_target_s=0.25, low_chunk_tokens=2048, pressure_hi_s=120) and lc.TARGET_S == 0.25
      and lc.FIXED == 2048 and ds.PRESSURE_HI_S == 120)
check("low_chunk_tokens out of range refused", not put(low_chunk_tokens=-1))
t = ds.tunables(fake)
check("tunables list patch 15", t["low_chunk_target_s"] == 0.25 and "low_chunk_rate_tps" in t, t)
put(low_chunk_target_s=0.4, low_chunk_tokens=0, pressure_hi_s=90)

# --- 7. patch 16: block verification knob -------------------------------------------
import blockverify as bv  # noqa: E402

dflash = SimpleNamespace(_block_verification=False)
ctl.scheduler = SimpleNamespace(draft_worker=dflash)
check("block_verification on live", put(block_verification=1) and dflash._block_verification is True)
check("block_verification off live", put(block_verification=0) and dflash._block_verification is False)
check("block_verification 2 refused", not put(block_verification=2) and dflash._block_verification is False)
nested = SimpleNamespace(inner=SimpleNamespace(_block_verification=False))
ctl.scheduler = SimpleNamespace(draft_worker=nested)
check("worker found one level in", put(block_verification=1) and nested.inner._block_verification is True)
ctl.scheduler = SimpleNamespace(draft_worker=None)
check("no draft worker: accepted, nothing raised, reported None",
      put(block_verification=1) and ds.tunables(ctl.scheduler)["block_verification"] is None)
ctl.scheduler = fake

# --- 8. patch 18: draft window knob --------------------------------------------------
import draftwindow as dw  # noqa: E402

compact = SimpleNamespace(use_compact_draft_cache=True, draft_window_size=4096)
ctl.scheduler = SimpleNamespace(draft_worker=compact)
check("draft_window set live", put(draft_window=8192) and compact.draft_window_size == 8192)
check("draft_window below 512 refused", not put(draft_window=100) and compact.draft_window_size == 8192)
check("tunables report the window", ds.tunables(ctl.scheduler)["draft_window"] == 8192)
ctl.scheduler = SimpleNamespace(draft_worker=SimpleNamespace(use_compact_draft_cache=False, draft_window_size=None))
check("no compact cache: accepted, nothing raised, reported None",
      put(draft_window=4096) and ds.tunables(ctl.scheduler)["draft_window"] is None)
ctl.scheduler = fake

print(f"\n{'ALL PASS' if not fails else f'{fails} FAILED'}")
sys.exit(1 if fails else 0)
