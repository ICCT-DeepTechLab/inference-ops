"""Patch 15 measurement against ONE drained engine (P12_park.yml), after a roll
with patches 12-15:

    python3 -I chunk_trial.py http://qwen36-27b-r1:8002      (SGLANG_API_KEY in env)

A. Prefill speed by chunk size, nothing else running: the same cold ~73K low
   prompt with low_chunk_force and low_chunk_tokens 4096 / 2048 / 1024 / 512.
B. A normal request streaming 1500 tokens while that prompt prefills, per
   setting: patch 13 alone (4096 chunks), fixed 2048 / 1024, and sized to
   0.4 s / 0.25 s. Measured while both run: the stream's longest pause, p95
   gap and tokens/s; and how long the low prefill took.
Knobs go back to their defaults at the end. Stdlib only.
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
LOW, NORMAL = "park-trial-low", "park-trial"
RUN = str(int(time.time()))
DEFAULTS = {"low_chunk_target_s": 0.4, "low_chunk_tokens": 0, "low_chunk_force": 0}


def prompt(seed, n_words):
    rng = random.Random(seed)
    syll = ["ka", "to", "re", "mi", "su", "no", "la", "vi", "po", "de", "ra", "ku", "ne", "zo", "fa", "li"]
    codes = [" ".join("".join(rng.choice(syll) for _ in range(rng.randint(2, 3))) for _ in range(12))
             for _ in range(n_words // 12)]
    return ("Below is a list of numbered lines of codes.\n" + "\n".join(f"{i}: {c}" for i, c in enumerate(codes))
            + "\n\nRepeat lines 0, 1 and 2 exactly, then say how many lines there are.")


def post(path, body, consumer=None):
    h = {"Content-Type": "application/json", "Authorization": "Bearer " + KEY}
    if consumer:
        h["x-request-id-labels"] = json.dumps({"consumer": consumer})
    return urllib.request.urlopen(urllib.request.Request(URL + path, json.dumps(body).encode(), h), timeout=900)


def knobs(**kw):
    with post("/set_internal_state", {"server_args": kw}) as r:
        ok = json.load(r)
    if ok != [True]:
        sys.exit(f"knobs {kw} refused: {ok}")


def stream(text, consumer, salt, max_tokens, ignore_eos=False):
    body = {"model": "qwen", "messages": [{"role": "user", "content": text}], "stream": True,
            "temperature": 0, "max_tokens": max_tokens, "cache_salt": salt, "ignore_eos": ignore_eos,
            "chat_template_kwargs": {"enable_thinking": False}, "stream_options": {"include_usage": True}}
    t0 = time.monotonic()
    out = {"t0": t0, "events": [], "ttft": None, "usage": None, "error": None}
    try:
        with post("/v1/chat/completions", body, consumer) as r:
            for raw in r:
                line = raw.decode().strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                d = json.loads(line[5:])
                if d.get("usage"):
                    out["usage"] = d["usage"]
                for c in d.get("choices") or []:
                    if (c.get("delta") or {}).get("content"):
                        now = time.monotonic()
                        out["events"].append(now)
                        if out["ttft"] is None:
                            out["ttft"] = now - t0
    except Exception as e:
        out["error"] = repr(e)
    out["end"] = time.monotonic()
    return out


def background(fn, *a):
    box = {}
    t = threading.Thread(target=lambda: box.setdefault("r", fn(*a)), daemon=True)
    t.start()
    return t, box


def queue():
    with urllib.request.urlopen(URL + "/metrics/queue", timeout=10) as r:
        return json.load(r)


LONG = prompt(12, 30000)
TALK = "Write a long, detailed essay about the history of rivers and cities. Keep writing."
report = {"A": {}, "B": {}}

# --- A ------------------------------------------------------------------------------
for n in (4096, 2048, 1024, 512):
    knobs(low_chunk_force=1, low_chunk_tokens=n)
    r = stream(LONG, LOW, f"p15-a{n}-{RUN}", 1)
    pt = (r["usage"] or {}).get("prompt_tokens") or 0
    report["A"][n] = {"prefill_s": round(r["ttft"] or -1, 2), "tok_s": round(pt / r["ttft"]) if r["ttft"] else None,
                      "error": r["error"]}
    print("A", n, report["A"][n], flush=True)
knobs(low_chunk_force=0, low_chunk_tokens=0)

# --- B ------------------------------------------------------------------------------
settings = [("patch13 4096", {"low_chunk_target_s": 0, "low_chunk_tokens": 0}),
            ("fixed 2048", {"low_chunk_target_s": 0.4, "low_chunk_tokens": 2048}),
            ("fixed 1024", {"low_chunk_target_s": 0.4, "low_chunk_tokens": 1024}),
            ("auto 0.4s", {"low_chunk_target_s": 0.4, "low_chunk_tokens": 0}),
            ("auto 0.25s", {"low_chunk_target_s": 0.25, "low_chunk_tokens": 0})]
for name, kw in settings:
    knobs(**kw)
    th_long, long_box = background(stream, LONG, LOW, f"p15-b-{name}-{RUN}", 1)
    th_talk = talk_box = None
    while th_long.is_alive():
        if th_talk is None:
            for d in queue().get("running", []):
                if d.get("key") == LOW and d.get("phase") == "prefill" and (d.get("prefilled") or 0) >= 8192:
                    th_talk, talk_box = background(stream, TALK, NORMAL, f"p15-t-{name}-{RUN}", 1500, True)
        time.sleep(0.25)
    th_long.join()
    if th_talk:
        th_talk.join()
    lg, tk = long_box["r"], (talk_box or {}).get("r")
    long_end = lg["t0"] + (lg["ttft"] or 0)
    row = {"low_prefill_s": round(lg["ttft"] or -1, 2), "error": lg["error"]}
    if tk and tk["events"]:
        during = [t for t in tk["events"] if t <= long_end]
        gaps = sorted(b - a for a, b in zip(during, during[1:]))
        toks = (tk["usage"] or {}).get("completion_tokens") or 0
        row.update({
            "talk_ttft_s": round(tk["ttft"], 2),
            "during_s": round(during[-1] - during[0], 1) if len(during) > 1 else 0,
            "max_pause_s": round(gaps[-1], 2) if gaps else None,
            "p95_gap_s": round(gaps[int(0.95 * (len(gaps) - 1))], 2) if gaps else None,
            "events_per_s_during": round(len(during) / (during[-1] - during[0]), 1) if len(during) > 1 else None,
            "talk_tok_s_overall": round(toks / (tk["end"] - tk["t0"] - tk["ttft"]), 1) if toks else None,
            "talk_error": tk["error"]})
    report["B"][name] = row
    print("B", name, row, flush=True)

knobs(**DEFAULTS)
print(json.dumps(report, indent=1))
