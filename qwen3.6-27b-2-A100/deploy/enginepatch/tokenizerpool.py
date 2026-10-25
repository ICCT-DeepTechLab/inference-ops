"""Patch 19: the tokenizer's thread pool back on, so long prompts encode in parallel.

SGLang ships parallel_prompt_encode (SGLANG_PARALLEL_PROMPT_ENCODE, on): a long
rendered prompt is split at safe points and encoded with the Rust tokenizer's
encode_batch, on its Rayon pool. But for a multimodal model (Qwen3.8 is one)
TokenizerManager.__init__ sets TOKENIZERS_PARALLELISM=false after loading the
processor, so the pool never runs: the boot log says "encode_batch runs
serially in this process ... using the original encode", and every prompt
is encoded on one core. Forked children (the image preprocessing workers) are
protected by the tokenizers library itself, which turns the pool off in a
child forked after it was used.

Measured 2026-10-26 with the real tokenizer (SGLang's own function, ids
identical to a plain encode): 98K tokens 165 -> 25 ms, 285K tokens 547 -> 89 ms
(cpuset 28-47, 20 cores). It runs in the request's executor thread, so this
is time to first token, not event-loop time.

SGLANG_PATCH_TOKENIZER_PARALLEL=0 keeps upstream's setting.
"""

import os

ENABLED = os.environ.get("SGLANG_PATCH_TOKENIZER_PARALLEL", "1") != "0"


def wrap_init(original):
    def __init__(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if ENABLED:
            os.environ["TOKENIZERS_PARALLELISM"] = "true"

    return __init__
