"""Patch 16: DFLASH block verification as a runtime knob.

Upstream's --speculative-use-block-verification (lossless: the output
distribution is unchanged, a sampled draft block is accepted as a whole more
often than token by token) is read once at startup into the DFLASH worker's
_block_verification, and that attribute is passed to accept_sampling on every
verify step, outside the CUDA graphs. So setting it at runtime takes effect on
the next step: an A/B on one boot of a drained replica, and on or off live
without a restart. A restart goes back to the compose flag.

Knob (/set_internal_state, patch 13's list): block_verification (0/1).
Only sampled drafts are affected (DFlash2's selector; all our traffic samples:
clients send no temperature, the model default is T 1.0).
"""

import decodeshare as ds


def _worker(sched):
    """The object holding _block_verification: the draft worker or one level in."""
    w = getattr(sched, "draft_worker", None)
    if w is None:
        return None
    if hasattr(w, "_block_verification"):
        return w
    for v in vars(w).values():
        if hasattr(v, "_block_verification"):
            return v
    return None


def get(sched):
    w = _worker(sched)
    return None if w is None else int(bool(w._block_verification))


def apply(sched, v):
    w = _worker(sched)
    if w is None:  # never raise inside the scheduler; the log line shows None
        return
    w._block_verification = bool(v)


ds.KNOBS["block_verification"] = (ds._int(0, 1), apply, get)
