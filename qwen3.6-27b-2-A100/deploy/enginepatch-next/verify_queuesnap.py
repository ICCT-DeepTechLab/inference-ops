"""Offline check of patch 11 (queuesnap.py) in the pinned image, no GPU.

    IMG=$(docker inspect qwen36-27b-r1 --format '{{.Image}}')
    docker run --rm --cpuset-cpus 48-55 --network none -e HF_HUB_OFFLINE=1 \\
      -e PYTHONPATH=/opt/enginepatch -e PROMETHEUS_MULTIPROC_DIR=/tmp/prom \\
      -v $PWD/deploy/enginepatch-next:/opt/enginepatch:ro \\
      --entrypoint python3 $IMG /opt/enginepatch/verify_queuesnap.py

1. The hooks install on the real Scheduler and the real http_server app.
2. Snapshot: the real Scheduler.get_internal_state, patched, on real Reqs: the
   waiting queue in its order with ages, the chunked prefill and its progress,
   a prefill batch, the decode batch, no duplicates, health probes counted
   and not listed, a retracted request listed as waiting, KV and GDN use.
3. The reply survives the real IPC codec (io_struct.msgpack_encode/decode).
4. A failing snapshot leaves upstream's reply intact and reports the error.
5. Endpoint: keys named from rid_to_state, 503 on a timeout and on a
   scheduler without the patch, 500 on a snapshot error.
6. The real FanOutCommunicator after a timeout: the lock is released, and the
   late reply goes to the next caller (why every snapshot carries `at`).
7. Routing: /metrics/queue reaches the handler through the real app even
   after upstream's Prometheus mount is appended, and needs no API key;
   /metrics still serves the metrics page.
"""

import asyncio
import json
import os
import sys
import time
from array import array
from types import SimpleNamespace

os.makedirs(os.environ.setdefault("PROMETHEUS_MULTIPROC_DIR", "/tmp/prom"), exist_ok=True)

import sglang.srt.entrypoints.http_server as hs  # noqa: E402
import sglang.srt.managers.scheduler as sched  # noqa: E402
from sglang.srt.managers.communicator import FanOutCommunicator  # noqa: E402
from sglang.srt.managers.io_struct import (  # noqa: E402
    GetInternalStateReq, GetInternalStateReqOutput, msgpack_decode, msgpack_encode)
from sglang.srt.managers.schedule_batch import Req  # noqa: E402
from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin  # noqa: E402
from sglang.srt.model_executor.forward_batch_info import ForwardMode  # noqa: E402
from sglang.srt.sampling.sampling_params import SamplingParams  # noqa: E402
import queuesnap as qs  # noqa: E402

fails = 0


def check(label, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {label}{'  ' + detail if detail else ''}")


# --- 1. hooks -----------------------------------------------------------------
check("scheduler hook installed", getattr(sched.Scheduler, "_queue_snapshot", False))
check("http route installed", getattr(hs.app.state, "_queue_snapshot", False))
check("route is first", getattr(hs.app.router.routes[0], "path", None) == qs.ROUTE,
      str(getattr(hs.app.router.routes[0], "path", None)))


# --- 2. snapshot ----------------------------------------------------------------
NOW = time.perf_counter()


def req(rid, prompt, out=0, priority=None, entered=None, started=None, cached=0, committed=None):
    r = Req(rid, "", array("q", [1] * prompt), SamplingParams())
    r.output_ids = array("q", [2] * out)
    r.priority = priority
    r.cached_tokens = cached
    if entered is not None:
        r.time_stats.wait_queue_entry_time = NOW - entered
    if started is not None:
        r.time_stats.forward_entry_time = NOW - started
    if committed is not None:
        r.kv.kv_committed_len = committed
    return r


chunk = req("chunk", 92000, priority=0, entered=30, started=12, cached=40000, committed=61440)
fresh = req("fresh", 800, priority=0, entered=3, started=0.5)            # in the prefill batch
dec_a = req("dec-a", 70000, out=1200, priority=-10, entered=150, started=130)
dec_b = req("dec-b", 9000, out=40, priority=0, entered=6, started=5)
probe = req("HEALTH_CHECK_1", 1, entered=0.1)
w1 = req("w1", 8000, priority=0, entered=65)
w2 = req("w2", 110000, priority=-10, entered=160)
w3 = req("w3", 95000, priority=-10, entered=30)
retracted = req("retracted", 50000, out=300, priority=0, entered=200, started=180)
retracted.retraction_count = 1

scheduler = object.__new__(sched.Scheduler)
scheduler.__dict__.update(
    chunked_req=chunk,
    last_batch=SimpleNamespace(forward_mode=ForwardMode.EXTEND, reqs=[chunk, fresh]),
    running_batch=SimpleNamespace(reqs=[dec_a, dec_b, dec_a]),             # dec_a twice: deduplicated
    waiting_queue=[w1, w2, probe, w3, retracted],
    max_running_requests=4,
    max_total_num_tokens=381504,
    pool_stats_observer=SimpleNamespace(get_pool_stats=lambda: SimpleNamespace(
        get_kv_token_stats=lambda: (270000, 0.7077), mamba_num_used=90, mamba_usage=0.7031)),
    internal_state=SimpleNamespace(get_internal_state=lambda recv: GetInternalStateReqOutput(
        internal_state={"upstream": "kept"})),
)

out = sched.Scheduler.get_internal_state(scheduler, GetInternalStateReq())
snap = out.internal_state.get(qs.KEY)
check("upstream reply kept", out.internal_state.get("upstream") == "kept")
check("snapshot present", isinstance(snap, dict) and "error" not in snap, str(snap)[:200])

run = {d["rid"]: d for d in snap["running"]}
check("running = chunk, prefill batch, decode batch, no duplicates",
      sorted(run) == ["chunk", "dec-a", "dec-b", "fresh"], str(sorted(run)))
check("running sorted longest first", [d["rid"] for d in snap["running"]][0] == "dec-a")
check("chunked prefill: phase and progress",
      run["chunk"]["phase"] == "prefill" and run["chunk"]["prefilled"] == 61440
      and run["chunk"]["cached"] == 40000, json.dumps(run["chunk"]))
check("new prefill-batch request: phase prefill", run["fresh"]["phase"] == "prefill")
check("decode: out tokens, run time, wait before start",
      run["dec-a"]["phase"] == "decode" and run["dec-a"]["out"] == 1200
      and abs(run["dec-a"]["run_s"] - 130) < 1 and abs(run["dec-a"]["waited_s"] - 20) < 1
      and run["dec-a"]["priority"] == -10, json.dumps(run["dec-a"]))
check("waiting in queue order, probe left out",
      [d["rid"] for d in snap["waiting"]] == ["w1", "w2", "w3", "retracted"],
      str([d["rid"] for d in snap["waiting"]]))
check("positions 1..n", [d["position"] for d in snap["waiting"]] == [1, 2, 3, 4])
wait = {d["rid"]: d for d in snap["waiting"]}
check("waiting ages", abs(wait["w2"]["waited_s"] - 160) < 1 and abs(wait["w1"]["waited_s"] - 65) < 1,
      json.dumps(wait["w2"]))
check("retracted request listed as waiting, not running",
      "phase" not in wait["retracted"] and wait["retracted"]["retractions"] == 1)
check("probes counted", snap["probes"] == 1, str(snap["probes"]))
check("KV and GDN", snap["kv"] == {"used": 270000, "total": 381504, "usage": 0.7077}
      and snap["gdn"]["used"] == 90, json.dumps({"kv": snap["kv"], "gdn": snap.get("gdn")}))
check("seats", snap["max_running"] == 4)
check("built fast", snap["build_ms"] < 50, f"{snap['build_ms']} ms")

# A decode batch as the last batch: its requests are not prefill.
scheduler.last_batch = SimpleNamespace(forward_mode=ForwardMode.DECODE, reqs=[dec_a, dec_b])
scheduler.chunked_req = None
snap2 = sched.Scheduler.get_internal_state(scheduler, GetInternalStateReq()).internal_state[qs.KEY]
check("decode last batch: no prefill entries",
      all(d["phase"] == "decode" for d in snap2["running"]) and len(snap2["running"]) == 2)


# --- 3. IPC codec -------------------------------------------------------------
back = msgpack_decode(msgpack_encode(out))
check("reply survives msgpack IPC", isinstance(back, GetInternalStateReqOutput)
      and back.internal_state[qs.KEY]["waiting"][1]["rid"] == "w2")


# --- 4. failing snapshot ------------------------------------------------------
broken = object.__new__(sched.Scheduler)
broken.__dict__.update(scheduler.__dict__)
broken.pool_stats_observer = None
out_b = sched.Scheduler.get_internal_state(broken, GetInternalStateReq())
check("failing snapshot keeps upstream reply and reports the error",
      out_b.internal_state.get("upstream") == "kept" and "error" in out_b.internal_state[qs.KEY],
      str(out_b.internal_state[qs.KEY])[:120])


# --- 5. endpoint --------------------------------------------------------------
from fastapi.responses import JSONResponse  # noqa: E402

import keypolicy  # noqa: E402


def fake_tm(get_state):
    labels = {"chunk": {"consumer": "tenant-b"}, "dec-a": {"consumer": "tenant-a"},
              "w1": {"consumer": "owner"}, "w2": None}
    return SimpleNamespace(
        get_internal_state=get_state,
        rid_to_state={rid: SimpleNamespace(obj=SimpleNamespace(custom_labels=lab))
                      for rid, lab in labels.items()})


async def answer(states):
    return states


def body(resp):
    return json.loads(resp.body)


async def endpoint_checks():
    global tm
    view = qs.make_route(lambda: tm, keypolicy.consumer_of, JSONResponse)
    tm = fake_tm(lambda: answer([{"upstream": "kept", qs.KEY: json.loads(json.dumps(snap))}]))
    r = await view()
    b = body(r)
    keys = {d["rid"]: d["key"] for d in b["running"] + b["waiting"]}
    check("200 with keys", r.status_code == 200 and b["ok"], str(r.status_code))
    check("keys from rid_to_state", keys["chunk"] == "tenant-b" and keys["dec-a"] == "tenant-a"
          and keys["w1"] == "owner", str(keys))
    check("unlabelled and unknown rids have no key", keys["w2"] is None and keys["w3"] is None)
    check("age and answer time reported", "age_s" in b and "answer_ms" in b)

    async def hang():
        await asyncio.sleep(5)

    tm = fake_tm(hang)
    qs.TIMEOUT_S, saved = 0.2, qs.TIMEOUT_S
    t0 = time.monotonic()
    r = await view()
    qs.TIMEOUT_S = saved
    check("503 when the scheduler does not answer", r.status_code == 503
          and time.monotonic() - t0 < 1, body(r)["error"])

    tm = fake_tm(lambda: answer([{"upstream": "kept"}]))
    r = await view()
    check("503 when the scheduler has no patch", r.status_code == 503, body(r)["error"])

    tm = fake_tm(lambda: answer([{qs.KEY: {"v": 1, "at": time.time(), "error": "boom"}}]))
    r = await view()
    check("500 on a snapshot error", r.status_code == 500 and body(r)["error"] == "boom")


asyncio.run(endpoint_checks())


# --- 6. communicator after a timeout -------------------------------------------
async def communicator_checks():
    sent = []
    host = SimpleNamespace(auto_create_handle_loop=lambda: None)
    comm = FanOutCommunicator(sent.append, 1)
    host.get_internal_state_communicator = comm

    def reply(tag):
        return GetInternalStateReqOutput(internal_state={qs.KEY: {"tag": tag}})

    first = asyncio.ensure_future(TokenizerControlMixin.get_internal_state(host))
    try:
        await asyncio.wait_for(asyncio.shield(first), 0.1)
    except asyncio.TimeoutError:
        first.cancel()
    await asyncio.sleep(0)
    second = asyncio.ensure_future(TokenizerControlMixin.get_internal_state(host))
    await asyncio.sleep(0.05)
    check("lock released after a timeout: the next caller sent its request", len(sent) == 2,
          str(len(sent)))
    comm.handle_recv(reply("late, for the first caller"))
    got = await asyncio.wait_for(second, 1)
    check("the late reply goes to the next caller", got[0][qs.KEY]["tag"].startswith("late"))
    comm.handle_recv(reply("second's own"))  # no waiter left: dropped, not raised
    check("the extra reply is dropped quietly", comm._result_values is None)


asyncio.run(communicator_checks())


# --- 7. routing through the real app ------------------------------------------
from sglang.srt.utils.auth import AuthLevel, decide_request_auth  # noqa: E402
from sglang.srt.utils.common import add_prometheus_middleware  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

add_prometheus_middleware(hs.app)  # what lifespan does at server start: appended last
tm = fake_tm(lambda: answer([{qs.KEY: json.loads(json.dumps(snap))}]))
hs.set_global_state(SimpleNamespace(tokenizer_manager=tm))
client = TestClient(hs.app)
r = client.get(qs.ROUTE)
check("GET /metrics/queue reaches the handler after the Prometheus mount",
      r.status_code == 200 and r.headers["content-type"].startswith("application/json")
      and r.json().get("ok") is True, f"{r.status_code} {r.headers.get('content-type')}")
r = client.get("/metrics")
check("/metrics still serves the metrics page", r.status_code == 200
      and r.headers["content-type"].startswith("text/plain"), r.headers.get("content-type", ""))
d = decide_request_auth(method="GET", path=qs.ROUTE, authorization_header=None,
                        api_key="secret", admin_api_key=None, auth_level=AuthLevel.NORMAL)
check("no API key needed (the /metrics exemption)", d.allowed)

# --- patch 11b: the key from the scheduler side (several tokenizer workers) ---------
import keypolicy as kp  # noqa: E402

tagged = req("tagged", 5000, priority=-10, entered=5)
tagged.routing_key = "key:tenant-a"
foreign = req("foreign", 5000, priority=0, entered=5)
foreign.routing_key = "session-42"  # a client's own routing key
row = qs._req(tagged, time.perf_counter(), "waiting")
check("snapshot row carries the key from routing_key", row.get("key") == "tenant-a", str(row))
check("a client's own routing key is not read as a key",
      "key" not in qs._req(foreign, time.perf_counter(), "waiting"))
ob = SimpleNamespace(custom_labels={"consumer": "tenant-a"}, routing_key=None, priority=None)
kp.assign_priority(ob)
check("patch 5 tags routing_key with the key", ob.routing_key == "key:tenant-a", ob.routing_key)
ob2 = SimpleNamespace(custom_labels={"consumer": "tenant-a"}, routing_key="session-42", priority=None)
kp.assign_priority(ob2)
check("patch 5 keeps a client's routing key", ob2.routing_key == "session-42")
ob3 = SimpleNamespace(custom_labels=None, routing_key=None, priority=None)
kp.assign_priority(ob3)
check("no label: routing_key untouched", ob3.routing_key is None)
check("key_of_routing_key", kp.key_of_routing_key("key:x") == "x" and kp.key_of_routing_key("x") is None)

print(f"\n{'ALL PASS' if not fails else f'{fails} FAILED'}")
sys.exit(1 if fails else 0)
