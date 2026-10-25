"""Decode rounds against ONE drained engine, for comparing boot-time arms
(draft window, ReplaySSM):

    python3 -I arm_rounds.py http://qwen36-27b-r1:8002 <arm>   (SGLANG_API_KEY in env)

Per workload, ROUNDS rounds of concurrent sampled requests (no temperature:
the model default, like the clients; server default effort): accept length =
generation tokens / verify calls from the engine's counters (the replica is
drained, so the deltas are ours) and decode tok/s per request after the first
token. Workloads: short code prompts c=4, a 20K-token and a 60K-token code
context c=4 (each context prefilled once, outside the measured rounds), where
a draft window would lose the far context.

Then a greedy capture (temperature 0, thinking off, c=1, 6 prompts x 384
tokens): token ids hashed per prompt, to compare arms token for token.
Prints one JSON line per round and a final {"arm":..., "summary":...} line.
Stdlib only; the prompt builders are bv_trial's.
"""
import hashlib
import json
import os
import random
import sys
import threading
import time
import urllib.request

URL = sys.argv[1].rstrip("/")
ARM = sys.argv[2]
KEY = os.environ["SGLANG_API_KEY"].strip('"')
CONSUMER = "park-trial"
ROUNDS = int(os.environ.get("ROUNDS", "3"))
MAX_TOKENS = 1024
SHORT = [
    "Write a Python function that parses an ISO 8601 duration like P3DT4H12M into seconds, with tests.",
    "Implement an LRU cache class in TypeScript with get, put and a max size, and explain the complexity.",
    "Write a Go HTTP handler that streams a large CSV file as JSON lines, handling client disconnects.",
    "Refactor this into idiomatic Rust: a loop that reads lines from stdin, splits on commas, sums column 3.",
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


def long_prompts(ctx):
    # The question points at the START of the context: a draft window cannot see it.
    return [ctx + f"\n\nRewrite the first 12 functions above to use list comprehensions; keep docstrings. "
            f"Variant {i}." for i in range(4)]


ALL_WORKLOADS = {
    "short c4": lambda: (SHORT, None),
    "20K c4": lambda: (long_prompts(code_context(16, 260)), "arm-20k"),
    "60K c4": lambda: (long_prompts(code_context(61, 780)), "arm-60k"),
    # Production average is ~80K, the longest 262K; unknown keys get a 169K window.
    "100K c2": lambda: (long_prompts(code_context(101, 1300))[:2], "arm-100k"),
    "160K c1": lambda: (long_prompts(code_context(161, 1900))[:1], "arm-160k"),
}
WORKLOADS = [(name, *ALL_WORKLOADS[name]()) for name in
             os.environ.get("WORKLOADS", ",".join(ALL_WORKLOADS)).split(",")]
GREEDY = ["Write a Python function that merges overlapping intervals, with a docstring.",
          "Explain what a mutex is and give a short C example.",
          "List the steps of TCP's three-way handshake and why each exists.",
          "Write a SQL query: for each department, the employee with the highest salary.",
          "Translate to Russian: The cache keeps the most recent requests in GPU memory.",
          "Write a bash one-liner that counts unique IP addresses in an nginx access log."]


def post(path, body):
    h = {"Content-Type": "application/json", "Authorization": "Bearer " + KEY,
         "x-request-id-labels": json.dumps({"consumer": CONSUMER})}
    return urllib.request.urlopen(urllib.request.Request(URL + path, json.dumps(body).encode(), h), timeout=1800)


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


def stream(text, salt, max_tokens=MAX_TOKENS):
    body = {"model": "qwen", "messages": [{"role": "user", "content": text}], "stream": True,
            "max_tokens": max_tokens, "cache_salt": salt, "stream_options": {"include_usage": True}}
    out = {"first": None, "last": None, "tokens": 0, "error": None}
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
    except Exception as e:
        out["error"] = repr(e)
    return out


def round_(prompts, salts):
    boxes = [{} for _ in prompts]
    threads = [threading.Thread(target=lambda b=b, p=p, s=s: b.setdefault("r", stream(p, s)), daemon=True)
               for b, p, s in zip(boxes, prompts, salts)]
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
            "errors": [r["error"] for r in rs if r["error"]]}


summary = {}
for name, prompts, salt in WORKLOADS:
    salts = [f"{salt}-{ARM}"] * len(prompts) if salt else None
    if salt:  # prefill the shared context once; the rounds then decode on a cache hit
        t0 = time.monotonic()
        for p, s in zip(prompts, salts):
            stream(p, s, 1)
        print(json.dumps({"arm": ARM, "warm": name, "s": round(time.monotonic() - t0, 1)}), flush=True)
    acc, tps, errs = [], [], 0
    for i in range(ROUNDS):
        r = round_(prompts, salts or [f"arm-{ARM}-{name}-{i}-{k}-{time.time()}" for k in range(len(prompts))])
        print(json.dumps({"arm": ARM, "workload": name, "round": i,
                          **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}}), flush=True)
        acc += [r["accept"]] if r["accept"] else []
        tps += [r["tok_s"]] if r["tok_s"] else []
        errs += len(r["errors"])
    summary[name] = {"accept": round(sum(acc) / len(acc), 3) if acc else None,
                     "tok_s": round(sum(tps) / len(tps), 1) if tps else None, "errors": errs}

greedy = {}
for i, p in enumerate(GREEDY):
    body = {"model": "qwen", "messages": [{"role": "user", "content": p}], "temperature": 0,
            "max_tokens": 384, "cache_salt": f"arm-greedy-{ARM}-{time.time()}",
            "chat_template_kwargs": {"enable_thinking": False}, "return_output_token_ids": True}
    try:
        with post("/v1/chat/completions", body) as r:
            d = json.load(r)
        ch = d["choices"][0]
        ids = ch.get("output_token_ids") or ch.get("token_ids")
        basis = json.dumps(ids) if ids else ch["message"]["content"]
        greedy[i] = hashlib.sha256(basis.encode()).hexdigest()[:12] + ("" if ids else "~text")
    except Exception as e:
        greedy[i] = "error " + repr(e)[:80]
summary["greedy"] = greedy
print(json.dumps({"arm": ARM, "summary": summary}), flush=True)
