"""Patch 16 check against ONE drained engine (P12_park.yml, enginepatch-next):

    python3 -I bv_trial.py http://qwen36-27b-r1:8002      (SGLANG_API_KEY in env)

DFLASH block verification off/on through the block_verification knob, rounds
alternated ABBA so drift cancels. Requests sample like the clients do (no
temperature: the model default T 1.0, top_k 20, top_p 0.95; server default
effort). Per round: accept length = generation tokens / verify calls from the
engine's own counters (the replica is drained, so the deltas are ours), decode
tok/s per request after its first token, errors. Workloads: short code
prompts at c=4 and c=1, and a ~20K-token code context at c=4 (cached after
the first round, so the rounds are decode). The knob goes back to 0 at the
end. Stdlib only.
"""
import json
import os
import random
import sys
import threading
import time
import urllib.request

URL = (sys.argv[1] if len(sys.argv) > 1 else "http://qwen36-27b-r1:8002").rstrip("/")
KEY = os.environ["SGLANG_API_KEY"].strip('"')
CONSUMER = "park-trial"
MAX_TOKENS = 1024
RUN = str(int(time.time()))

SHORT = [
    "Write a Python function that parses an ISO 8601 duration like P3DT4H12M into seconds, with tests.",
    "Implement an LRU cache class in TypeScript with get, put and a max size, and explain the complexity.",
    "Write a Go HTTP handler that streams a large CSV file as JSON lines, handling client disconnects.",
    "Refactor this into idiomatic Rust: a loop that reads lines from stdin, splits on commas, sums column 3.",
    "Write a SQL query for the top 5 customers by revenue per month in 2025, then explain each clause.",
    "Implement binary search over a sorted array of intervals to find the one containing x, in C++.",
    "Write a bash script that rotates log files older than 7 days into a gzip archive per month.",
    "Explain how a B-tree insert splits nodes, then write the insert function in Python.",
]


def code_context(seed, n_funcs):
    rng = random.Random(seed)
    names = ["load", "save", "parse", "render", "merge", "split", "check", "build", "fetch", "store"]
    things = ["user", "order", "invoice", "report", "session", "token", "item", "batch", "record", "event"]
    out = []
    for i in range(n_funcs):
        f = f"{rng.choice(names)}_{rng.choice(things)}_{i}"
        a, b = rng.choice(things), rng.choice(things)
        out.append(
            f"def {f}({a}, {b}, limit={rng.randint(1, 100)}):\n"
            f"    \"\"\"{f.replace('_', ' ').capitalize()} for the given {a} and {b}.\"\"\"\n"
            f"    result = []\n"
            f"    for idx, value in enumerate({a}):\n"
            f"        if idx >= limit:\n"
            f"            break\n"
            f"        if value in {b}:\n"
            f"            result.append((idx, value, {rng.randint(0, 9)}))\n"
            f"    return result\n")
    return "\n\n".join(out)


LONG_CTX = code_context(16, 260)
LONG = [LONG_CTX + "\n\nRewrite every function whose name starts with 'merge' to use a list comprehension; "
        f"keep docstrings. Variant {i}." for i in range(4)]


def post(path, body):
    h = {"Content-Type": "application/json", "Authorization": "Bearer " + KEY,
         "x-request-id-labels": json.dumps({"consumer": CONSUMER})}
    return urllib.request.urlopen(urllib.request.Request(URL + path, json.dumps(body).encode(), h), timeout=900)


def knob(v):
    with post("/set_internal_state", {"server_args": {"block_verification": v}}) as r:
        if json.load(r) != [True]:
            sys.exit(f"knob block_verification={v} refused")


def counters():
    with urllib.request.urlopen(URL + "/metrics", timeout=10) as r:
        text = r.read().decode()
    tot = {"gen": 0.0, "verify": 0.0}
    for line in text.splitlines():
        if line.startswith("sglang:generation_tokens_total"):
            tot["gen"] += float(line.rsplit(" ", 1)[1])
        elif line.startswith("sglang:spec_verify_calls_total"):
            tot["verify"] += float(line.rsplit(" ", 1)[1])
    return tot


def stream(text, salt):
    body = {"model": "qwen", "messages": [{"role": "user", "content": text}], "stream": True,
            "max_tokens": MAX_TOKENS, "cache_salt": salt, "stream_options": {"include_usage": True}}
    t0 = time.monotonic()
    out = {"first": None, "last": None, "tokens": 0, "error": None, "finish": None}
    try:
        with post("/v1/chat/completions", body) as r:
            for raw in r:
                line = raw.decode().strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                d = json.loads(line[5:])
                if d.get("usage"):
                    out["tokens"] = d["usage"].get("completion_tokens") or 0
                for c in d.get("choices") or []:
                    delta = c.get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content"):
                        now = time.monotonic()
                        out["first"] = out["first"] or now
                        out["last"] = now
                    if c.get("finish_reason"):
                        out["finish"] = c["finish_reason"]
    except Exception as e:
        out["error"] = repr(e)
    out["t0"] = t0
    return out


def round_(prompts, salt):
    boxes = [{} for _ in prompts]
    threads = [threading.Thread(target=lambda b=b, p=p: b.setdefault("r", stream(p, salt)), daemon=True)
               for b, p in zip(boxes, prompts)]
    c0 = counters()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    c1 = counters()
    rs = [b["r"] for b in boxes]
    rates = [(r["tokens"] - 1) / (r["last"] - r["first"]) for r in rs
             if r["first"] and r["last"] and r["last"] > r["first"] and r["tokens"] > 1]
    verify = c1["verify"] - c0["verify"]
    return {"accept": (c1["gen"] - c0["gen"]) / verify if verify else None,
            "tok_s": sum(rates) / len(rates) if rates else None,
            "tokens": sum(r["tokens"] for r in rs),
            "errors": [r["error"] for r in rs if r["error"]],
            "finish": sorted({r["finish"] for r in rs if r["finish"]})}


# Warm the long context into the cache once, outside the measured rounds.
stream(LONG[0], "bv-long-" + RUN)

plan = []
for wl in ("short c4", "long c4", "short c1"):
    for arm in (0, 1, 1, 0, 0, 1, 1, 0):
        plan.append((wl, arm))
res = {}
for i, (wl, arm) in enumerate(plan):
    knob(arm)
    if wl == "short c4":
        prompts = [SHORT[(i + k) % len(SHORT)] for k in range(4)]
        salt = f"bv-{i}-{RUN}"
    elif wl == "long c4":
        prompts, salt = LONG, "bv-long-" + RUN
    else:
        prompts, salt = [SHORT[i % len(SHORT)]], f"bv-{i}-{RUN}"
    r = round_(prompts, salt)
    res.setdefault(wl, {}).setdefault(arm, []).append(r)
    print(wl, "bv" if arm else "off", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()},
          flush=True)
knob(0)

print("\nsummary (mean of rounds; accept = tokens per verify step)")
for wl, arms in res.items():
    row = {}
    for arm, rounds in arms.items():
        acc = [r["accept"] for r in rounds if r["accept"]]
        tps = [r["tok_s"] for r in rounds if r["tok_s"]]
        row["bv" if arm else "off"] = (round(sum(acc) / len(acc), 3) if acc else None,
                                       round(sum(tps) / len(tps), 1) if tps else None,
                                       sum(len(r["errors"]) for r in rounds))
    off, on = row.get("off"), row.get("bv")
    gain = (f"accept {100 * (on[0] / off[0] - 1):+.1f}%, tok/s {100 * (on[1] / off[1] - 1):+.1f}%"
            if off and on and off[0] and on[0] and off[1] and on[1] else "")
    print(f"{wl:9s} off {off}  bv {on}  {gain}")
