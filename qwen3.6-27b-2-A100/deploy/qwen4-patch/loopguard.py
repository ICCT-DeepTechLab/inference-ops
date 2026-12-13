"""Patch 12: sampling defaults that follow the thinking mode, and a repetition stop.

Why: --sampling-defaults model applies generation_config (temperature 1.0,
top_p 0.95, top_k 20: Qwen's thinking preset) to every chat request and sets no
presence_penalty. Requests that turn thinking off got that preset too, and a
request that fell into a loop decoded to its max_tokens (32000 from OpenCode):
four such requests between 2026-12-10 and 12-13, each ~2.5 min of GPU1 and 32k
tokens. The model card's non-thinking preset is temperature 0.7,
top_p 0.8, presence_penalty 1.5, "to reduce endless repetition".

1. DEFAULTS (HTTP process). ChatCompletionRequest.to_sampling_params is
   wrapped: when the request turned thinking off (chat_template_kwargs
   enable_thinking/thinking false, which reasoning_effort "none" also sets) and
   did not send a field itself, the field takes the card's non-thinking value.
   Values the client sent always win. Thinking requests keep generation_config.

2. LOOP STOP (scheduler). Req.update_finish_state is wrapped: once a request
   has generated MIN_TOKENS, every CHECK_EVERY tokens the last WINDOW output
   tokens are checked. If fewer than MAX_DISTINCT of their 8-grams are
   distinct, the output is repeating itself, and two checks in a row like that
   finish the request as a length finish at the current length. Normal text
   keeps most 8-grams distinct; a loop of period p has about p, plus the
   ones sampling noise breaks. The check
   is a vectorized hash over WINDOW tokens, well under a millisecond, and only
   long outputs pay it. Each stop is logged with the rid (request-metrics logs
   map it to the consumer) and counted in sglang:loopguard_stops_total.

SGLANG_PATCH_NOTHINK_DEFAULTS=0 and SGLANG_PATCH_LOOPGUARD=0 turn each off.
"""

import os
import sys
import time

DEFAULTS_ENABLED = os.environ.get("SGLANG_PATCH_NOTHINK_DEFAULTS", "1") != "0"
GUARD_ENABLED = os.environ.get("SGLANG_PATCH_LOOPGUARD", "1") != "0"

# Qwen4 model card, non-thinking mode.
NOTHINK_DEFAULTS = {"temperature": 0.7, "top_p": 0.8, "presence_penalty": 1.5}

MIN_TOKENS = int(os.environ.get("SGLANG_PATCH_LOOPGUARD_MIN_TOKENS", "4096"))
WINDOW = int(os.environ.get("SGLANG_PATCH_LOOPGUARD_WINDOW", "4096"))
CHECK_EVERY = 256
NGRAM = int(os.environ.get("SGLANG_PATCH_LOOPGUARD_NGRAM", "8"))
# Measured 2026-12-13 on 8k-token qwen4 outputs at temperature 1.0: thinking,
# code, prose and a 600-row table kept >= 0.79 of 8-grams distinct; synthetic
# loops (periods 7-400, 3% of tokens resampled) stopped within ~3.5k tokens.
MAX_DISTINCT = float(os.environ.get("SGLANG_PATCH_LOOPGUARD_MAX_DISTINCT", "0.4"))
HITS_TO_STOP = 2

_ATTR = "_loopguard_state"  # (next check length, consecutive hits) on the Req


def thinking_off(chat_template_kwargs):
    if not isinstance(chat_template_kwargs, dict):
        return False
    return chat_template_kwargs.get("enable_thinking") is False or chat_template_kwargs.get("thinking") is False


def wrap_to_sampling_params(orig):
    def to_sampling_params(self, *args, **kwargs):
        params = orig(self, *args, **kwargs)
        if thinking_off(self.chat_template_kwargs):
            sent = self.model_fields_set
            for name, value in NOTHINK_DEFAULTS.items():
                if name not in sent:
                    params[name] = value
        return params

    to_sampling_params.__wrapped__ = orig
    return to_sampling_params


def distinct_share(output_ids, window=WINDOW, ngram=NGRAM):
    """Share of distinct ngram-grams among the last `window` tokens."""
    import numpy as np

    # Slice first: a numpy view on the live array('q') would block its resize.
    tail = np.frombuffer(output_ids[-window:], dtype=np.int64).astype(np.uint64)
    count = len(tail) - ngram + 1
    if count <= 0:
        return 1.0
    h = np.zeros(count, dtype=np.uint64)
    mult = np.uint64(0x100000001B3)
    with np.errstate(over="ignore"):
        for j in range(ngram):
            h = h * mult + tail[j : j + count] + np.uint64(1)
    return len(np.unique(h)) / count


class _Stops:
    counter = None


def _make_counter():
    if not os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
        return None
    try:
        from prometheus_client import Counter

        return Counter("sglang:loopguard_stops", "Requests finished early by the repetition stop (patch 12).")
    except Exception as exc:
        print(f"[loopguard] counter unavailable: {exc!r}", file=sys.stderr, flush=True)
        return None


def wrap_update_finish_state(orig, finish_length_cls):
    def update_finish_state(self, new_accepted_len=1):
        orig(self, new_accepted_len)
        if self.finished_reason is not None:
            return
        n = len(self.output_ids)
        if n < MIN_TOKENS:
            return
        next_at, hits = self.__dict__.get(_ATTR, (MIN_TOKENS, 0))
        if n < next_at:
            return
        t0 = time.perf_counter()
        share = distinct_share(self.output_ids)
        hits = hits + 1 if share < MAX_DISTINCT else 0
        self.__dict__[_ATTR] = (n + CHECK_EVERY, hits)
        if hits < HITS_TO_STOP:
            return
        self.finished_reason = finish_length_cls(length=n)
        self.finished_len = n
        if _Stops.counter is not None:
            _Stops.counter.inc()
        print(f"[loopguard] stopped rid={self.rid} at {n} output tokens: distinct {NGRAM}-grams "
              f"{share:.3f} of the last {WINDOW} (check {1e3 * (time.perf_counter() - t0):.2f} ms)",
              file=sys.stderr, flush=True)

    update_finish_state.__wrapped__ = orig
    return update_finish_state


def patch_protocol(module):
    cls = getattr(module, "ChatCompletionRequest", None)
    if cls is None or not hasattr(cls, "to_sampling_params"):
        return False
    if getattr(cls, "_nothink_defaults", False):
        return True
    cls._nothink_defaults = True
    if DEFAULTS_ENABLED:
        cls.to_sampling_params = wrap_to_sampling_params(cls.to_sampling_params)
        print(f"[sitecustomize] no-thinking chat defaults: {NOTHINK_DEFAULTS} unless the request sets them",
              file=sys.stderr, flush=True)
    return True


def patch_schedule_batch(module):
    cls = getattr(module, "Req", None)
    finish_length = getattr(module, "FINISH_LENGTH", None)
    if cls is None or finish_length is None or not hasattr(cls, "update_finish_state"):
        return False
    if getattr(cls, "_loopguard", False):
        return True
    cls._loopguard = True
    if GUARD_ENABLED:
        cls.update_finish_state = wrap_update_finish_state(cls.update_finish_state, finish_length)
        _Stops.counter = _make_counter()
        print(f"[sitecustomize] loop stop: after {MIN_TOKENS} tokens, distinct {NGRAM}-grams < {MAX_DISTINCT} "
              f"of the last {WINDOW}, {HITS_TO_STOP} checks {CHECK_EVERY} tokens apart", file=sys.stderr, flush=True)
    return True
