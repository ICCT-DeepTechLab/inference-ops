"""Patch 12 trial against ONE drained engine (tuning/trial/P12_park.yml).

    python3 -I park_trial.py http://qwen36-27b-r1:8002      (SGLANG_API_KEY in env)

1. Reference: a ~60K-token prompt from the low test key, alone, cold (its own
   cache_salt), greedy.
2. Parked run: the same prompt cold again (a new salt). Once it has prefilled
   two chunks, a short prompt from a normal key arrives. Patch 12 should park
   the long one at the next chunk boundary, run the short one, and resume the
   long one from its published prefix.
3. The short prompt alone, for its unloaded first-token time.

Pass: the engine was idle before; a park was seen in /metrics/queue; the short
request's first token came well before the long prefill would have ended; both
long runs finished with no error. Reported, not gated: whether the parked
output equals the reference token for token (greedy, but batch composition
can move near-ties) and what the parked run cost the long request.
Stdlib only.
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


def prompt(seed, n_words):
    rng = random.Random(seed)
    syll = ["ka", "to", "re", "mi", "su", "no", "la", "vi", "po", "de", "ra", "ku", "ne", "zo", "fa", "li"]
    codes = [" ".join("".join(rng.choice(syll) for _ in range(rng.randint(2, 3)))
                      for _ in range(12)) for _ in range(n_words // 12)]
    return ("Below is a list of numbered lines of codes.\n"
            + "\n".join(f"{i}: {c}" for i, c in enumerate(codes))
            + "\n\nRepeat lines 0, 1 and 2 exactly, then say how many lines there are.")


def chat(text, key, salt, max_tokens):
    body = {"model": "qwen", "messages": [{"role": "user", "content": text}], "stream": True,
            "temperature": 0, "top_p": 1, "max_tokens": max_tokens, "cache_salt": salt,
            "chat_template_kwargs": {"enable_thinking": False},
            "stream_options": {"include_usage": True}}
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {
        "Content-Type": "application/json", "Authorization": "Bearer " + KEY,
        "x-request-id-labels": json.dumps({"consumer": key})})
    t0 = time.monotonic()
    out = {"text": "", "ttft": None, "usage": None, "error": None}
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            for raw in r:
                line = raw.decode().strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                d = json.loads(line[5:])
                if d.get("usage"):
                    out["usage"] = d["usage"]
                for c in d.get("choices") or []:
                    piece = (c.get("delta") or {}).get("content") or ""
                    if piece and out["ttft"] is None:
                        out["ttft"] = time.monotonic() - t0
                    out["text"] += piece
    except Exception as e:  # reported, and the run fails
        out["error"] = repr(e)
    out["total"] = time.monotonic() - t0
    return out


def queue():
    with urllib.request.urlopen(URL + "/metrics/queue", timeout=10) as r:
        return json.load(r)


def background(fn, *a):
    box = {}
    t = threading.Thread(target=lambda: box.setdefault("r", fn(*a)), daemon=True)
    t.start()
    return t, box


report, fails = {}, []
q = queue()
if not q.get("ok") or q["running"] or q["waiting"]:
    sys.exit(f"engine not idle or no patch 11: running={len(q.get('running') or [])} waiting={len(q.get('waiting') or [])}")

LONG = prompt(12, 30000)
SHORT = prompt(34, 1200)

# 1. reference
ref = chat(LONG, LOW, f"p12-ref-{RUN}", 64)
report["ref"] = {k: ref[k] for k in ("ttft", "total", "error")} | {"prompt_tokens": (ref["usage"] or {}).get("prompt_tokens")}
if ref["error"]:
    fails.append("reference failed")

# 2. parked run
t_start = time.monotonic()
th_long, long_box = background(chat, LONG, LOW, f"p12-park-{RUN}", 64)
seen = {"parks": 0, "parked_flag": False, "prefilled_at_send": None}
sent_at = None
th_short = short_box = None
while th_long.is_alive():
    snap = queue()
    for d in snap.get("running", []) + snap.get("waiting", []):
        if d.get("key") == LOW:
            seen["parks"] = max(seen["parks"], d.get("parks", 0))
            seen["parked_flag"] |= bool(d.get("parked"))
            if (sent_at is None and d.get("phase") == "prefill"
                    and (d.get("prefilled") or 0) >= 8192 and d["prompt"] - d["prefilled"] >= 16384):
                seen["prefilled_at_send"] = d["prefilled"]
                sent_at = time.monotonic() - t_start
                th_short, short_box = background(chat, SHORT, NORMAL, f"p12-short-{RUN}", 16)
    time.sleep(0.25)
th_long.join()
if th_short:
    th_short.join()
park = long_box["r"]
short = short_box["r"] if short_box else None
report["parked_run"] = {"ttft": park["ttft"], "total": park["total"], "error": park["error"],
                        "usage": park["usage"], "short_sent_at_s": sent_at} | seen
report["short_during"] = {k: short[k] for k in ("ttft", "total", "error")} if short else None

# 3. short alone
alone = chat(SHORT, NORMAL, f"p12-alone-{RUN}", 16)
report["short_alone"] = {k: alone[k] for k in ("ttft", "total", "error")}

# verdict
same = park["text"] == ref["text"]
common = next((i for i, (a, b) in enumerate(zip(park["text"], ref["text"])) if a != b),
              min(len(park["text"]), len(ref["text"])))
report["output_identical"] = same
report["output_common_prefix_chars"] = common
report["outputs"] = {"ref": ref["text"][:200], "parked": park["text"][:200]}
if short is None:
    fails.append("the long prefill never reached two chunks with 16K to go: no short request sent")
else:
    # Without parking the short request would start when the long prefill ends.
    report["short_wait_without_park_est_s"] = round((ref["ttft"] or 0) - sent_at, 2)
    if short["error"]:
        fails.append("short request failed")
    elif short["ttft"] is None or short["ttft"] > 0.6 * report["short_wait_without_park_est_s"]:
        fails.append("the short request did not start well before the long prefill would have ended")
if park["error"]:
    fails.append("parked long request failed")
if seen["parks"] < 1 and not seen["parked_flag"]:
    fails.append("no park seen in /metrics/queue")
report["pass"] = not fails
report["fails"] = fails
print(json.dumps(report, indent=1))
sys.exit(0 if not fails else 1)
