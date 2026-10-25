"""Offline check of patch 10 (prioritylane.py) in the pinned image, no GPU.

    docker run --rm --cpuset-cpus 48-55 --network none -e HF_HUB_OFFLINE=1 \
      -e PYTHONPATH=/opt/enginepatch -e KEYPOLICY_PATH=/tmp/kp/policy.json \
      -v $PWD/deploy/enginepatch-next:/opt/enginepatch:ro \
      --entrypoint python3 <pinned image> /opt/enginepatch/verify_lane.py

1. The hooks install on the real SchedulePolicy / PrefillAdder.
2. Order: with every priority 0 (or None) the patched SPF sort equals
   upstream's; mixed, higher priority first and SPF inside each priority.
3. Seats: while the cap is on, the real patched PrefillAdder.add_one_req
   refuses a low-priority request (OTHER, without calling upstream) once
   LOW_MAX low requests run or were admitted this round, and passes
   everything else through. The cap is on only within ACTIVE_S of a
   priority >= 0 request; health probes do not turn it on. While on, a low
   request must also fit LOW_TOKENS of low-lane context, unless no other low
   request holds a seat.
4. Chunk reservation: the real shortest_prefill_chunk_limit, patched, leaves
   low-priority requests out while the low seats are full and is unchanged
   otherwise.
5. Patch 5 stamps the key's priority on the request and overwrites the
   client's own.
"""

import json
import os
import sys
import time
from types import SimpleNamespace

os.makedirs("/tmp/kp", exist_ok=True)
PATH = os.environ["KEYPOLICY_PATH"]
with open(PATH, "w") as f:
    json.dump({"version": 1, "default": {"context": 169000},
               "consumers": {"bulk": {"priority": "low"}, "vip": {"priority": 5},
                             "ctx": {"context": 262144}}}, f)

import sglang.srt.managers.schedule_policy as sp  # noqa: E402
import sglang.srt.managers.tokenizer_manager as tmm  # noqa: E402
from sglang.srt.managers.io_struct import GenerateReqInput  # noqa: E402
import prioritylane as pl  # noqa: E402

fails = 0


def check(label, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {label}{'  ' + detail if detail else ''}")


# --- 1. hooks -----------------------------------------------------------------
check("lane hooks installed", getattr(sp.SchedulePolicy, "_priority_lane", False))
check("LOW_MAX is 3 by default", pl.LOW_MAX == 3, str(pl.LOW_MAX))


# --- 2. order -----------------------------------------------------------------
def R(rid, prompt, cached=0, priority=None, t=0.0, out=0):
    return SimpleNamespace(rid=rid, origin_input_ids=[0] * prompt, output_ids=[0] * out,
                           num_matched_prefix_tokens=cached, priority=priority,
                           full_untruncated_fill_ids=[0] * (prompt + out), prefix_len=cached,
                           time_stats=SimpleNamespace(wait_queue_entry_time=t))


def upstream_order(q, deferred):
    return [r.rid for r in sorted(q, key=lambda r: (
        r.rid in deferred, sp.SchedulePolicy._shortest_prefill_work(r),
        r.time_stats.wait_queue_entry_time))]


same = [R("a", 9000, t=1), R("b", 500, t=2), R("c", 500, t=0), R("d", 3000, 2900, t=3),
        R("e", 70000, 60000, priority=0, t=4), R("f", 100, t=5)]
for deferred in (set(), {"b"}):
    q = list(same)
    sp.SchedulePolicy._sort_by_shortest_prefill(q, deferred)
    check(f"all priority 0 / None: upstream order (deferred={sorted(deferred)})",
          [r.rid for r in q] == upstream_order(same, deferred), "".join(r.rid for r in q))

mixed = [R("L1", 200, priority=-10, t=0), R("N1", 9000, priority=0, t=1),
         R("L2", 50, priority=-10, t=2), R("N2", 300, priority=None, t=3),
         R("H1", 20000, priority=5, t=4)]
q = list(mixed)
sp.SchedulePolicy._sort_by_shortest_prefill(q, set())
check("mixed: high, then normal (SPF), then low (SPF)",
      [r.rid for r in q] == ["H1", "N2", "N1", "L2", "L1"], " ".join(r.rid for r in q))

# --- 3. seats -----------------------------------------------------------------
calls = []
other = sp.AddReqResult.OTHER


def fake_adder(running, admitted):
    a = object.__new__(sp.PrefillAdder)
    a.running_batch = SimpleNamespace(reqs=running)
    a.can_run_list = admitted
    return a


# The real patched method; the upstream body it wraps is swapped for a recorder
# so admission itself does not run.
patched = sp.PrefillAdder.add_one_req
wrapped = pl.wrap_add_one_req(lambda self, req, *a, **k: calls.append(req.rid) or "CONTINUE", other)

low = lambda i: R(f"l{i}", 100, priority=-10)  # noqa: E731
norm = lambda i: R(f"n{i}", 100, priority=0)  # noqa: E731
cases = [
    ("2 low running, low arrives", [low(1), low(2)], [], low(3), "CONTINUE"),
    ("3 low running, low arrives", [low(1), low(2), low(3)], [], low(4), other),
    ("2 low running + 1 low admitted this round", [low(1), low(2)], [low(3)], low(4), other),
    ("2 low running + low continuing chunk", [low(1), norm(2)], [low(3)], low(4), "CONTINUE"),
    ("3 low running, normal arrives", [low(1), low(2), low(3)], [], norm(9), "CONTINUE"),
    ("no low running, low arrives", [norm(1), norm(2), norm(3)], [], low(1), "CONTINUE"),
]
pl.note_normal([R("someone", 100, priority=0)])  # another key is active: cap on
for label, running, admitted, req, want in cases:
    calls.clear()
    got = wrapped(fake_adder(running, admitted), req, has_chunked_req=False, truncation_align_size=None)
    passed = (got == want) and ((req.rid in calls) == (want == "CONTINUE"))
    check(f"seats: {label}", passed, f"{got} upstream_called={bool(calls)}")
# Cap off: nobody else active, or only health probes, or the window expired.
three_low = ([low(1), low(2), low(3)], [], low(4))
pl._lane["normal_at"] = float("-inf")
calls.clear()
got = wrapped(fake_adder(*three_low[:2]), three_low[2])
check("cap off (no other key seen): 4th low admitted", got == "CONTINUE" and bool(calls), str(got))
pl.note_normal([R("HEALTH_CHECK_abc", 1, priority=0), low(7)])
check("health probe and low requests do not turn the cap on", not pl.cap_on())
pl.note_normal([R("warmup", 8, priority=None), low(7)])
check("an unlabelled request (priority None, e.g. the warm-up) does not turn the cap on", not pl.cap_on())
pl.note_normal([low(7), R("user-req", 500, priority=0)])
check("a normal key's request (priority 0) turns the cap on", pl.cap_on())
pl._lane["normal_at"] = time.monotonic() - pl.ACTIVE_S - 1
check(f"cap turns off {pl.ACTIVE_S:.0f} s after the last normal request", not pl.cap_on())
calls.clear()
got = wrapped(fake_adder(*three_low[:2]), three_low[2])
check("cap expired: 4th low admitted", got == "CONTINUE" and bool(calls), str(got))
check("ACTIVE_S is 600 by default", pl.ACTIVE_S == 600.0, str(pl.ACTIVE_S))
check("real SchedulePolicy.calc_priority is the lane wrapper",
      sp.SchedulePolicy.calc_priority.__qualname__.endswith("wrap_calc_priority.<locals>.calc_priority"))
pl.note_normal([R("someone", 100, priority=0)])  # cap on again

# Token budget (LOW_TOKENS of low-lane context while the cap is on).
check("LOW_TOKENS is 260000 by default", pl.LOW_TOKENS == 260_000, str(pl.LOW_TOKENS))
big = lambda rid, n: R(rid, n, priority=-10)  # noqa: E731
tok_cases = [
    ("140K + 110K low running, 30K low arrives (280K)", [big("a", 140_000), big("b", 110_000)], [], big("c", 30_000), other),
    ("140K + 110K low running, 5K low arrives (255K)", [big("a", 140_000), big("b", 110_000)], [], big("c", 5_000), "CONTINUE"),
    ("140K running + 110K admitted this round, 30K arrives", [big("a", 140_000)], [big("b", 110_000)], big("c", 30_000), other),
    ("no low running, a 300K low request arrives", [R("n", 80_000, priority=0)], [], big("c", 300_000), "CONTINUE"),
    ("140K + 110K low running, a 90K normal request arrives", [big("a", 140_000), big("b", 110_000)], [], R("m", 90_000, priority=0), "CONTINUE"),
]
for label, running, admitted, req, want in tok_cases:
    calls.clear()
    got = wrapped(fake_adder(running, admitted), req)
    passed = (got == want) and ((req.rid in calls) == (want == "CONTINUE"))
    check(f"tokens: {label}", passed, f"{got}")
pl._lane["normal_at"] = float("-inf")
calls.clear()
got = wrapped(fake_adder([big("a", 140_000), big("b", 110_000)], []), big("c", 100_000))
check("tokens: cap off, 350K of low context admitted", got == "CONTINUE", str(got))
pl.note_normal([R("someone", 100, priority=0)])  # cap on again for section 4

shared = low(1)
check("seats: one request seen twice counts once",
      pl.low_seats([shared, low(2), shared]) == 2)
check("real PrefillAdder.add_one_req is the lane wrapper",
      patched.__qualname__.endswith("wrap_add_one_req.<locals>.add_one_req"), patched.__qualname__)

# --- 4. chunk reservation -------------------------------------------------------
pol = object.__new__(sp.SchedulePolicy)
pol.policy = sp.CacheAwarePolicy.SHORTEST_PREFILL_FIRST
chunked = R("C", 40000, priority=-10)
wq = [R("n", 1000, priority=0), R("l", 800, priority=-10)]
pol._lane_low_running = 0
free = pol.shortest_prefill_chunk_limit(chunked, wq, 4096, 64)
pol._lane_low_running = 2  # + the low chunked request = 3 = LOW_MAX
full = pol.shortest_prefill_chunk_limit(chunked, wq, 4096, 64)
check("chunk: low seats free -> reserves for both waiting", free == 4096 - 1024 - 832, str(free))
check("chunk: low seats full -> reserves for the normal one only", full == 4096 - 1024, str(full))
pol._lane_low_running, pol._lane_low_tokens = 1, 200_000
tok_full = pol.shortest_prefill_chunk_limit(R("C3", 70_000, priority=-10), wq, 4096, 64)
check("chunk: low tokens full (200K + 70K chunk) -> reserves for the normal one only",
      tok_full == 4096 - 1024, str(tok_full))
pol._lane_low_tokens = 0
pl._lane["normal_at"] = float("-inf")
pol._lane_low_running = 2
off = pol.shortest_prefill_chunk_limit(chunked, wq, 4096, 64)
check("chunk: cap off -> reserves for both even with 3 low running", off == free, str(off))
pl.note_normal([R("someone", 100, priority=0)])
pol._lane_low_running = 3
only_low = pol.shortest_prefill_chunk_limit(R("C2", 40000, priority=0), [R("l", 800, priority=-10)], 4096, 64)
check("chunk: low seats full, only low waiting -> no reservation", only_low is None, str(only_low))

# --- 5. patch 5 stamps the priority ----------------------------------------------
_features = SimpleNamespace(enable_encoder_swa_bounded_replay=False,
                            enable_custom_logit_processor=False,
                            return_hidden_states_mode=None)
tmm.get_exec = lambda: SimpleNamespace(features=_features)
if hasattr(tmm, "get_server_return_hidden_states_mode"):
    _req_mode = tmm.get_request_return_hidden_states_mode
    tmm.get_server_return_hidden_states_mode = lambda: _req_mode(False)
tm = object.__new__(tmm.TokenizerManager)
tm.context_len = 262144
tm.num_reserved_tokens = 0
tm.allow_auto_truncate = False
tm.validate_total_tokens = True
tm.is_generation = True
tm.model_config = SimpleNamespace(joint_head_config=None)


def stamped(consumer, sent=None):
    obj = GenerateReqInput(text="x", sampling_params={"max_new_tokens": 10},
                           custom_labels={"consumer": consumer} if consumer else None,
                           priority=sent)
    tm._validate_one_request(obj, list(range(100)))
    return obj.priority


time.sleep(1.1)
for consumer, sent, want in [("bulk", None, -10), ("bulk", 100, -10), ("vip", None, 5),
                             ("ctx", None, 0), ("nobody", 7, 0), (None, 3, None)]:
    got = stamped(consumer, sent)
    check(f"priority {consumer or '(no label)'} sent={sent}", got == want, str(got))

print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
