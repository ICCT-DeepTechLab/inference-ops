"""Patch 18: the DFLASH draft window at runtime.

With --speculative-draft-window-size set at boot, the DFLASH worker keeps a
compact draft req->token table and, on every step, clamps each request's
draft-visible length to its draft_window_size (_compute_compact_draft_seq_lens,
in Python, before the draft forward; the draft CUDA graphs take the lengths as
inputs, and the compact table is allocated at full context width). So the size
can move at runtime, up or down, without a restart. Without the boot flag the
compact path is off and this knob does nothing (it reports None).

Measured reason (2026-10-26): the draft KV is fp8, and FlashInfer's fp8
attention on SM80 is conversion-bound; without a window the draft runs it over
the whole context (100-260K tokens here) every step. The window bounds that.

Knob (/set_internal_state, patch 13's list): draft_window (512..262144).
A restart goes back to the compose flag.
"""

import decodeshare as ds


def _worker(sched):
    """The DFLASH worker with a compact draft cache: the draft worker or one level in."""
    w = getattr(sched, "draft_worker", None)
    if w is None:
        return None
    for cand in [w, *vars(w).values()]:
        if getattr(cand, "use_compact_draft_cache", False) and hasattr(cand, "draft_window_size"):
            return cand
    return None


def get(sched):
    w = _worker(sched)
    return None if w is None else int(w.draft_window_size)


def apply(sched, v):
    w = _worker(sched)
    if w is None:  # never raise inside the scheduler; the log line shows None
        return
    w.draft_window_size = int(v)


ds.KNOBS["draft_window"] = (ds._int(512, 262144), apply, get)
