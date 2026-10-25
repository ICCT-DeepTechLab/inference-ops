"""Patch 15: size a low-priority prefill's chunks to the time a decoding normal
request can wait.

Patch 13 gives decoding normal requests SHARE x each low chunk's time, but in
bursts: a 4096-token chunk of a long prompt runs 1.2-1.8 s, so the answer
streams ~1.5 s, pauses ~1.5 s, streams again. Same share with smaller chunks
means shorter pauses. Smaller chunks cost prefill throughput (every step reads
all the weights once), so they are used only while it buys something:

  - the next prefill is low priority and a labelled priority >= 0 request is
    decoding (decodeshare.prefill_is_low / normal_decoding), and
  - the size is the one that takes about TARGET_S, from the low chunks' own
    measured rate (tokens / chunk time, from patch 13's step clock; it falls
    as the prefix grows), in multiples of 256 (the GDN state is tracked every
    64 tokens), between MIN_TOKENS and --chunked-prefill-size.
Otherwise the step runs at --chunked-prefill-size, as before. Never above it:
the activation memory for a bigger chunk is reserved at startup.

How: get_new_batch_prefill is wrapped and sets self.chunked_prefill_size for
that one call, which the step reads for both a continuing chunk and a new
request's first one (upstream's dynamic_chunk_sizer hook covers only
continuing chunks, and only with pipeline parallelism).

Knobs (/set_internal_state, patch 13's list): low_chunk_target_s (0 = off),
low_chunk_tokens (0 = from the target, else this size), low_chunk_min,
low_chunk_force (1 = also with nobody decoding: for measurements only).

SGLANG_PATCH_LOW_CHUNK_TARGET_S (0.4), SGLANG_PATCH_LOW_CHUNK_MIN (512).
"""

import os

import decodeshare as ds

TARGET_S = float(os.environ.get("SGLANG_PATCH_LOW_CHUNK_TARGET_S", "0.4"))
FIXED = 0
MIN_TOKENS = int(os.environ.get("SGLANG_PATCH_LOW_CHUNK_MIN", "512"))
FORCE = False
START_TOKENS = 1024  # before the first measured low chunk
ALIGN = 256


def choose(sched):
    """The chunk size for this prefill step, or None for the configured one."""
    full = getattr(sched, "chunked_prefill_size", None)
    if not full or full <= 0 or (TARGET_S <= 0 and not FIXED):
        return None
    if not ds.prefill_is_low(sched):
        return None
    if not (FORCE or ds.normal_decoding(sched)):
        return None
    if FIXED:
        n = FIXED
    else:
        rate = getattr(sched, "_lc_rate", None)
        n = TARGET_S * rate if rate else START_TOKENS
    n = max(MIN_TOKENS, min(full, int(n) // ALIGN * ALIGN))
    return n if n < full else None


def wrap_prefill(original):
    def get_new_batch_prefill(self, running_batch):
        try:
            size = choose(self)
        except Exception:  # a bad decision must not stop the scheduler
            size = None
        if size is None:
            return original(self, running_batch)
        saved = self.chunked_prefill_size
        self.chunked_prefill_size = size
        self._lc_last = size
        try:
            return original(self, running_batch)
        finally:
            self.chunked_prefill_size = saved

    return get_new_batch_prefill


def _set(name, cast):
    def apply(sched, v):
        globals()[name] = cast(v)
    return apply


ds.KNOBS.update({
    "low_chunk_target_s": (ds._num(0, 5), _set("TARGET_S", float), lambda s: TARGET_S),
    "low_chunk_tokens": (ds._int(0, 65536), _set("FIXED", int), lambda s: FIXED),
    "low_chunk_min": (ds._int(256, 8192), _set("MIN_TOKENS", int), lambda s: MIN_TOKENS),
    "low_chunk_force": (ds._int(0, 1), _set("FORCE", bool), lambda s: int(FORCE)),
})
