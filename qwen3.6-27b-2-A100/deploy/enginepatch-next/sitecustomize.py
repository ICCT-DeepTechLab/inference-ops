"""Engine-side fixes: two for the image-token poisoning incident, one for the
chunked-prefill overcommit crash.

See qwen3.6-27b-2-A100/docs/INCIDENT-2026-09-20-IMAGE-TOKEN-CASCADE.md, sec 3a,
for 1 and 2; patch 3 is documented on _patch_budget below.

1. Force skip_special_tokens=True on every chat completion.

   The engine renders a special token the model emitted back into the reply TEXT
   when the request says skip_special_tokens: false. Clients store that text in
   the conversation history and resend it, where the tokenizer turns it back into
   the real token -- for a vision placeholder that means the prompt claims an
   image nobody attached, and every turn 500s from then on, forever.

   Safe because HF strips only tokens flagged `special: true` in
   added_tokens_decoder. For these weights that is the <|...|> control tokens plus
   the vision and audio ids; <tool_call>, <tool_response> and <think> are
   `special: false` and survive, so --tool-call-parser qwen3_coder and
   --reasoning-parser qwen3 are unaffected.

2. Make a placeholder/payload mismatch a 400 instead of a 500.

3. Never hand a continuing prefill chunk more KV than physically exists.

4. Run big prefill chunks of FP8-Marlin layers on cuBLAS bf16 (fp8_prefill_dequant.py).

5. Per-key context window and reasoning effort, and the client's effort
   actually reaching the template (keypolicy.py).

6. Cache diagnostics: export where the KV match ended, where the GDN hit
   ended, and which message diverged (cache_diag.py). Observes only.

R. Key rotation, temporary: SGLANG_API_KEY_ALT is accepted alongside
   --api-key, so the engines and the gateways can switch keys in any order
   without a 401 window.

9. dvina's resume contract on streaming Chat Completions: `dvina_resume`
   continues a cut turn token-exactly, and `return_token_ids` on a stream puts
   each chunk's token ids on it (resume.py).

10. A low-priority lane inside shortest-prefill-first: per-key priority from
   patch 5's policy file, sorted first, low-priority requests capped at
   LOW_MAX running seats (prioritylane.py).

11. The queue on demand: GET /metrics/queue returns the waiting queue in run
   order and the running batch, with each request's key, wait and progress.
   Computed only when asked, in the scheduler's reply to GetInternalStateReq
   (queuesnap.py). Observes only.

12. Prefill parking: a low-priority prompt mid-prefill is released at a chunk
   boundary (upstream's retract path) when a normal-priority request waits, held
   one step while its last chunk drains, and resumes from the prefix cache
   (prefillpark.py).

13. Decode share: while a normal-priority request decodes, a low-priority
   prefill waits SHARE x its chunk time after each chunk (upstream's
   prefill-decode deferral, lengthened), and the scheduling knobs (interval,
   share, park) are settable at runtime through /set_internal_state
   (decodeshare.py).


15. Low chunks sized to the wait: while a normal-priority request decodes, a
   low-priority prefill runs in chunks of about TARGET_S (0.4 s) instead of
   --chunked-prefill-size, so the answer streams with short pauses; and patch
   13's share shrinks when the oldest low request has waited 30-90 s
   (lowchunk.py, decodeshare.py).

16. DFLASH block verification switchable at runtime: knob block_verification
   (0/1) sets the worker's flag that upstream reads on every verify step
   (blockverify.py).

17. System messages after the first one no longer fail the template (400):
   they join the user message before them in <system-reminder> tags, or
   become a user message in place (midsystem.py). Claude Code sends one on
   every turn.

18. The DFLASH draft window (--speculative-draft-window-size) at runtime:
   knob draft_window sets the size the worker clamps to on every step
   (draftwindow.py).

19. The tokenizer's thread pool back on after TokenizerManager starts (upstream
   switches it off for multimodal models), so SGLang's parallel prompt encode
   runs: 98K tokens 165 -> 25 ms (tokenizerpool.py).

20. The engine key checked by a middleware in every HTTP worker, from
   SGLANG_ENGINE_API_KEY, with SGLang's own rules (and patch R's rotation):
   --api-key is refused with --tokenizer-worker-num > 1 (enginekey.py).

Why here (1 and 2) and not at the gateway: a Higress wasm body rewrite dies at the 32 KB
connection buffer limit and the poisoned bodies are 400-545 KB. The engine holds
the whole request, so this is the first layer that can actually do it.

Loaded via PYTHONPATH -- `site` imports sitecustomize at interpreter startup. The
patches are applied through a wrapper around __import__ rather than by importing
the targets here, so nothing heavy (torch) is pulled in early. The wrapper
removes itself once every patch is in.
"""

import os
import sys
import time

# Patch 5's module is stdlib-only, so it is imported here, before the import
# hook exists: importing it from inside the hook re-enters the hook, which then
# applies the patch again on top of itself.
try:
    import keypolicy
except Exception as _exc:  # patch 5 is skipped, the others still apply
    keypolicy = None
    print(f"[sitecustomize] keypolicy import failed: {_exc!r}", file=sys.stderr, flush=True)

# Patch 6's module is stdlib-only at import too (numpy is imported on first use).
try:
    import cache_diag
except Exception as _exc:  # patch 6 is skipped, the others still apply
    cache_diag = None
    print(f"[sitecustomize] cache_diag import failed: {_exc!r}", file=sys.stderr, flush=True)

# Patch 9's module is stdlib-only at import too.
try:
    import resume
except Exception as _exc:  # patch 9 is skipped, the others still apply
    resume = None
    print(f"[sitecustomize] resume import failed: {_exc!r}", file=sys.stderr, flush=True)

# Patch 10's module is stdlib-only too.
try:
    import prioritylane
except Exception as _exc:  # patch 10 is skipped, the others still apply
    prioritylane = None
    print(f"[sitecustomize] prioritylane import failed: {_exc!r}", file=sys.stderr, flush=True)

# Patch 11's module is stdlib-only at import too (asyncio on first use).
try:
    import queuesnap
except Exception as _exc:  # patch 11 is skipped, the others still apply
    queuesnap = None
    print(f"[sitecustomize] queuesnap import failed: {_exc!r}", file=sys.stderr, flush=True)

# Patch 12's module is stdlib-only too.
try:
    import prefillpark
except Exception as _exc:  # patch 12 is skipped, the others still apply
    prefillpark = None
    print(f"[sitecustomize] prefillpark import failed: {_exc!r}", file=sys.stderr, flush=True)

# Patch 13's module is stdlib-only too (it imports prefillpark).
try:
    import decodeshare
except Exception as _exc:  # patch 13 is skipped, the others still apply
    decodeshare = None
    print(f"[sitecustomize] decodeshare import failed: {_exc!r}", file=sys.stderr, flush=True)

# Patch 15's module is stdlib-only too (it imports decodeshare and adds its knobs).
try:
    import lowchunk
except Exception as _exc:  # patch 15 is skipped, the others still apply
    lowchunk = None
    print(f"[sitecustomize] lowchunk import failed: {_exc!r}", file=sys.stderr, flush=True)

# Patch 16's module is stdlib-only too (it adds a knob to decodeshare's list).
try:
    import blockverify
except Exception as _exc:  # patch 16 is skipped, the others still apply
    blockverify = None
    print(f"[sitecustomize] blockverify import failed: {_exc!r}", file=sys.stderr, flush=True)

# Patch 18's module is stdlib-only too (it adds a knob to decodeshare's list).
try:
    import draftwindow
except Exception as _exc:  # patch 18 is skipped, the others still apply
    draftwindow = None
    print(f"[sitecustomize] draftwindow import failed: {_exc!r}", file=sys.stderr, flush=True)

# Patch 20's module is stdlib-only at import (FastAPI is imported when installed).
try:
    import enginekey
except Exception as _exc:  # patch 20 is skipped, the others still apply
    enginekey = None
    print(f"[sitecustomize] enginekey import failed: {_exc!r}", file=sys.stderr, flush=True)

# Patch 19's module is stdlib-only too.
try:
    import tokenizerpool
except Exception as _exc:  # patch 19 is skipped, the others still apply
    tokenizerpool = None
    print(f"[sitecustomize] tokenizerpool import failed: {_exc!r}", file=sys.stderr, flush=True)

# Patch 17's module is stdlib-only too.
try:
    import midsystem
except Exception as _exc:  # patch 17 is skipped, the others still apply
    midsystem = None
    print(f"[sitecustomize] midsystem import failed: {_exc!r}", file=sys.stderr, flush=True)

TARGET_PROTO = "sglang.srt.entrypoints.openai.protocol"
TARGET_MM = "sglang.srt.multimodal.processors.base_processor"
TARGET_BUDGET = "sglang.srt.mem_cache.prefill_budget"
TARGET_FP8 = "sglang.srt.layers.quantization.fp8"
TARGET_CHAT = "sglang.srt.entrypoints.openai.serving_chat"
TARGET_TM = "sglang.srt.managers.tokenizer_manager"
TARGET_URC = "sglang.srt.mem_cache.unified_radix_cache"
TARGET_OUT = "sglang.srt.managers.scheduler_components.output_streamer"
TARGET_AUTH = "sglang.srt.utils.auth"
TARGET_SCHED = "sglang.srt.managers.scheduler"
TARGET_POLICY = "sglang.srt.managers.schedule_policy"
TARGET_HTTP = "sglang.srt.entrypoints.http_server"
TARGET_STATE = "sglang.srt.managers.scheduler_components.internal_state"
TARGET_SERVING = "sglang.srt.entrypoints.openai.serving_base"
TARGET_RESPONSES = "sglang.srt.entrypoints.openai.serving_responses"

_done = set()
_importing = set()

# What the client is told when its history claims an image it never attached.
#
# Upstream's string is useless here: base_processor formats it as
# f"...: {e}" where e is a bare StopIteration carrying no args, so the body
# reads "An exception occurred while loading multimodal data:" and stops. Every
# log line from the 2026-09-22 burst ends in that dangling colon. The user sees
# a blank error and does the one thing that cannot work -- retries.
#
# This string is returned to the client, which stores it in the conversation
# history. So it MUST NOT contain special-token markup in any form: writing the
# literal placeholder here would poison the very session it is telling the user
# to abandon. Plain words only -- see docs/INCIDENT-2026-09-20-IMAGE-TOKEN-CASCADE.md.
_MISMATCH_MESSAGE = (
    "This conversation contains an image placeholder with no image attached, "
    "so it cannot be processed. The usual cause is image-placeholder markup "
    "that entered the conversation as ordinary text, most often in an earlier "
    "model reply, and it is resent with the history on every turn. Retrying "
    "cannot help: it fails identically every time, on every replica. Start a "
    "new conversation -- this history cannot be repaired by resending it."
)


def _patch_proto(module):
    """Force skip_special_tokens=True. Returns True once actually applied."""
    cls = getattr(module, "ChatCompletionRequest", None)
    if cls is None or not hasattr(cls, "to_sampling_params"):
        return False  # module still initialising; try again on the next import
    if getattr(cls, "_sst_forced", False):
        return True
    original = cls.to_sampling_params

    def to_sampling_params(self, *args, **kwargs):
        params = original(self, *args, **kwargs)
        # a dict today; stay defensive so a refactor degrades to a no-op
        if isinstance(params, dict):
            params["skip_special_tokens"] = True
        return params

    cls.to_sampling_params = to_sampling_params
    cls._sst_forced = True
    print("[sitecustomize] forced skip_special_tokens=True on ChatCompletionRequest",
          file=sys.stderr, flush=True)
    return True


def _patch_mm(module):
    """Placeholder/payload mismatch is a CLIENT error: 400, not 500.

    serving_base.handle_request maps ValueError -> 400 and RuntimeError -> 500.
    A 500 is in the router's retryable set (408/429/500/502/503/504), so one
    malformed prompt burns a retry and a breaker credit on every replica in turn;
    on 2026-09-21 that cost 11 failed turns and a replica out of rotation for
    3 h 10 min. A 400 is never retried and never reaches a breaker.

    Narrow ON PURPOSE: only when the RuntimeError was raised while handling a
    StopIteration -- the payload iterator running dry, i.e. more placeholders than
    images. Every other RuntimeError from this function (a GPU OOM in image
    preprocessing, for one) stays a 500 so it keeps alerting.

    The upstream text is replaced rather than wrapped, because it is empty for
    this branch; see _MISMATCH_MESSAGE. The original stays reachable as
    __cause__ for the server-side traceback.
    """
    cls = getattr(module, "BaseMultimodalProcessor", None)
    if cls is None or not hasattr(cls, "legacy_load_mm_data"):
        return False
    if getattr(cls, "_mm_400_forced", False):
        return True
    original = cls.legacy_load_mm_data

    async def legacy_load_mm_data(self, *args, **kwargs):
        try:
            return await original(self, *args, **kwargs)
        except RuntimeError as exc:
            if isinstance(exc.__context__, StopIteration):
                raise ValueError(_MISMATCH_MESSAGE) from exc
            raise

    cls.legacy_load_mm_data = legacy_load_mm_data
    cls._mm_400_forced = True
    print("[sitecustomize] placeholder/payload mismatch now raises ValueError (400)",
          file=sys.stderr, flush=True)
    return True


def _patch_budget(module):
    """Clamp a continuing chunk to the KV that physically fits; park it if none.

    Upstream (v0.5.21 mem_cache/prefill_budget.py:125):

        available = min(chunk_limit, int(self.remaining_total))
        return available if available > 0 else chunk_limit

    remaining_total is free + evictable KV minus the decode headroom reserved
    for running requests. Once a continuation chunk has been clamped to use the
    last of that budget, the next round sees it at <= 0 and falls back to a FULL
    chunk_limit, whatever is actually free. On 2026-10-09 16:50 UTC r0 asked for
    4096 tokens with 960 free and nothing evictable; the allocator raised
    "Prefill out of memory", which kills the scheduler (prefill has no retract
    path). The intent of the fallback, that a half-prefilled request must make
    progress to ever release its KV, is kept: when the budget is exhausted the
    chunk now gets what PHYSICALLY fits (free + evictable, less the one page per
    request alloc_paged_token_slots_extend adds), floored to whole pages. If
    not even one page fits, it returns None, which add_chunked_req already
    treats as "park this round" (the hybrid-SWA budgets use the same return);
    decode keeps running, retracts if it must, and frees KV for the next round.

    Only the base PrefillBudget is touched: the SWA subclasses define their own
    available_chunk_tokens and never reach this one. The positive-budget path
    is upstream's, unchanged. Upstream PR #30743 proposed the pure park; it was
    closed unmerged.
    """
    cls = getattr(module, "PrefillBudget", None)
    if cls is None or not hasattr(cls, "available_chunk_tokens") \
            or not hasattr(cls, "_available_and_evictable"):
        return False
    if getattr(cls, "_overcommit_fixed", False):
        return True
    original = cls.available_chunk_tokens
    stats = {"clamped": 0, "parked": 0, "logged_at": 0.0}

    def available_chunk_tokens(self, chunk_limit):
        if int(self.remaining_total) > 0:
            return original(self, chunk_limit)
        page = self.page_size
        fits = (int(self._available_and_evictable()) - page) // page * page
        if fits >= page:
            result = min(chunk_limit, fits)
            stats["clamped"] += 1
        else:
            result = None
            stats["parked"] += 1
        now = time.monotonic()
        if now - stats["logged_at"] >= 60.0:  # one line a minute at most
            stats["logged_at"] = now
            print(f"[sitecustomize] KV budget exhausted on a continuing chunk: "
                  f"gave {result} of {chunk_limit} (fits={fits}); "
                  f"totals clamped={stats['clamped']} parked={stats['parked']}",
                  file=sys.stderr, flush=True)
        return result

    cls.available_chunk_tokens = available_chunk_tokens
    cls._overcommit_fixed = True
    print("[sitecustomize] continuing prefill chunks clamped to physical KV",
          file=sys.stderr, flush=True)
    return True


def _patch_fp8(module):
    """Bypass Marlin for prefill chunks >= MIN_M; see fp8_prefill_dequant.py.

    Wraps Fp8LinearMethod.apply, the method every FP8 linear of the Qwen FP8
    checkpoint goes through. Anything the dequant path cannot prove it handles
    (layout, dtype, graph capture, compile, small M) falls through to the
    original, so the worst case is upstream behaviour.
    """
    cls = getattr(module, "Fp8LinearMethod", None)
    if cls is None or not hasattr(cls, "apply"):
        return False
    if getattr(cls, "_fp8_dequant", False):
        return True
    # Importing the module imports torch/triton, which re-enters the import
    # hook while fp8_prefill_dequant is half-built; the nested call must
    # neither fail (a failure marks the patch done for good) nor apply.
    if "fp8" in _importing:
        return False
    _importing.add("fp8")
    try:
        import fp8_prefill_dequant as dq
    finally:
        _importing.discard("fp8")
    if not dq.ENABLED:
        print("[sitecustomize] fp8 prefill dequant disabled (SGLANG_PATCH_FP8_DEQUANT=0)",
              file=sys.stderr, flush=True)
        cls._fp8_dequant = True
        return True
    original = cls.apply

    def apply(self, layer, x, bias=None):
        if dq.wants(self, layer, x):
            dq.note_first_use(x)
            return dq.linear(layer, x, bias)
        return original(self, layer, x, bias)

    cls.apply = apply
    cls._fp8_dequant = True
    print(f"[sitecustomize] fp8 Marlin layers use dequant+cuBLAS for M >= {dq.MIN_M}",
          file=sys.stderr, flush=True)
    return True


def _patch_chat(module):
    """Effort: see keypolicy.py, 2. Wraps the two OpenAIServingChat methods
    between which the consumer is known and the effort is merged."""
    cls = getattr(module, "OpenAIServingChat", None)
    if cls is None or not hasattr(cls, "_process_messages") \
            or not hasattr(cls, "_convert_to_internal_request"):
        return False
    if getattr(cls, "_keypolicy_effort", False) or keypolicy is None:
        return True
    kp = keypolicy
    convert = cls._convert_to_internal_request
    process = cls._process_messages

    def _convert_to_internal_request(self, request, raw_request=None, *args, **kwargs):
        try:
            consumer = kp.consumer_of(self.extract_custom_labels(raw_request))
        except Exception:
            consumer = None
        token = kp._consumer.set(consumer)
        try:
            return convert(self, request, raw_request, *args, **kwargs)
        finally:
            kp._consumer.reset(token)

    def _process_messages(self, request, *args, **kwargs):
        try:
            kp.resolve_effort(request, kp._consumer.get())
        except Exception as exc:  # never fail a request over its effort
            print(f"[sitecustomize] effort resolution skipped: {exc!r}",
                  file=sys.stderr, flush=True)
        return process(self, request, *args, **kwargs)

    cls._convert_to_internal_request = _convert_to_internal_request
    cls._process_messages = _process_messages
    cls._keypolicy_effort = True
    print("[sitecustomize] reasoning effort: request, then key default, then server default",
          file=sys.stderr, flush=True)
    return True


def _patch_tm(module):
    """Context: see keypolicy.py, 1. Runs after upstream's own validation, so
    the engine-wide checks against --context-length are unchanged."""
    cls = getattr(module, "TokenizerManager", None)
    if cls is None or not hasattr(cls, "_validate_one_request"):
        return False
    if getattr(cls, "_keypolicy_context", False) or keypolicy is None:
        return True
    kp = keypolicy
    original = cls._validate_one_request

    def _validate_one_request(self, obj, input_ids):
        original(self, obj, input_ids)
        if getattr(self, "is_generation", True):
            kp.enforce_context(self, obj, input_ids)
            try:
                kp.assign_priority(obj)
            except Exception as exc:  # never fail a request over its priority
                print(f"[sitecustomize] priority skipped: {exc!r}",
                      file=sys.stderr, flush=True)

    cls._validate_one_request = _validate_one_request
    cls._keypolicy_context = True
    print(f"[sitecustomize] per-key context from {kp.PATH}, default {kp.DEFAULT_CONTEXT}",
          file=sys.stderr, flush=True)
    print("[sitecustomize] per-key priority from the same file, default 0",
          file=sys.stderr, flush=True)
    return True


def _patch_urc(module):
    """Cache diag, 1: stash each match's F, hit and branch on the request."""
    cls = getattr(module, "UnifiedRadixCache", None)
    if cls is None or not hasattr(cls, "match_prefix"):
        return False
    if getattr(cls, "_cache_diag", False) or cache_diag is None:
        return True
    if not cache_diag.ENABLED:
        print("[sitecustomize] cache diag disabled (SGLANG_PATCH_CACHE_DIAG=0)",
              file=sys.stderr, flush=True)
        cls._cache_diag = True
        return True
    cd = cache_diag
    original = cls.match_prefix

    def match_prefix(self, params):
        result = original(self, params)
        cd.note_match(params, result)
        return result

    cls.match_prefix = match_prefix
    cls._cache_diag = True
    print("[sitecustomize] cache diag: prefix matches recorded on the request",
          file=sys.stderr, flush=True)
    return True


def _patch_out(module):
    """Cache diag, 2: add the "diag" object to a finished request's details."""
    cls = getattr(module, "SchedulerOutputStreamer", None)
    if cls is None or not hasattr(cls, "get_cached_tokens_details"):
        return False
    if getattr(cls, "_cache_diag", False) or cache_diag is None \
            or not cache_diag.ENABLED:
        return True
    cd = cache_diag
    original = cls.get_cached_tokens_details
    stats = {"logged_at": 0.0}

    def get_cached_tokens_details(self, req):
        details = original(self, req)
        if not req.finished():
            return details
        try:
            diag = cd.describe(req)
        except Exception as exc:  # never fail an output over a diagnostic
            now = time.monotonic()
            if now - stats["logged_at"] >= 60.0:
                stats["logged_at"] = now
                print(f"[sitecustomize] cache diag skipped: {exc!r}",
                      file=sys.stderr, flush=True)
            return details
        if diag is None:
            return details
        details = dict(details) if details else {"device": 0, "host": 0}
        details["diag"] = diag
        return details

    cls.get_cached_tokens_details = get_cached_tokens_details
    cls._cache_diag = True
    print(f"[sitecustomize] cache diag: exported in cached_tokens_details "
          f"(im_start={cd.IM_START})", file=sys.stderr, flush=True)
    return True


def _patch_auth(module):
    """Key rotation: accept a second engine key alongside --api-key.

    SGLang takes one --api-key, and Caddy and Higress inject it on the way in,
    so a plain rotation leaves seconds where gateways and a replica disagree.
    With SGLANG_API_KEY_ALT set, a request the --api-key rejects is decided
    again with the alternate key in its place: same rules, same
    endpoint levels (admin endpoints never take it when an admin key is set).
    The middleware looks decide_request_auth up by name on every request, so
    replacing the module attribute is enough. Unset or empty: no-op.
    Runbook: README.md, "Key rotation".
    """
    original = getattr(module, "decide_request_auth", None)
    if original is None:
        return False
    if getattr(module, "_key_rotation", False):
        return True
    module._key_rotation = True
    alternate = os.environ.get("SGLANG_API_KEY_ALT", "")
    if not alternate:
        return True

    def decide_request_auth(*, api_key=None, **kwargs):
        decision = original(api_key=api_key, **kwargs)
        if decision.allowed or not api_key:
            return decision
        return original(api_key=alternate, **kwargs)

    decide_request_auth.__wrapped__ = original
    module.decide_request_auth = decide_request_auth
    print("[sitecustomize] key rotation: a second engine key is also accepted",
          file=sys.stderr, flush=True)
    return True


def _patch_resume_proto(module):
    """Resume, 1: the dvina_resume field on ChatCompletionRequest (pydantic
    ignores unknown fields, so without it the resume would silently become a
    fresh request)."""
    cls = getattr(module, "ChatCompletionRequest", None)
    if cls is None or not hasattr(cls, "model_fields"):
        return False
    if getattr(cls, "_dvina_resume", False) or resume is None:
        return True
    from typing import List, Optional

    from pydantic import BaseModel, ConfigDict
    from pydantic.fields import FieldInfo

    class DvinaResume(BaseModel):
        model_config = ConfigDict(extra="forbid")
        output_ids: List[int]
        prompt_tokens: int

    cls.model_fields[resume.FIELD] = FieldInfo(annotation=Optional[DvinaResume], default=None)
    cls.model_rebuild(force=True)
    cls._dvina_resume = True
    print("[sitecustomize] resume: dvina_resume accepted on ChatCompletionRequest",
          file=sys.stderr, flush=True)
    return True


def _patch_resume_chat(module):
    """Resume, 2: OpenAIServingChat refuses what cannot resume, carries the
    resume to the scheduler, replays the seen text through the parsers, and
    puts token ids on stream chunks. See resume.py."""
    cls = getattr(module, "OpenAIServingChat", None)
    if cls is None or not hasattr(cls, "_convert_to_internal_request") \
            or not hasattr(cls, "_generate_stream_content") \
            or not hasattr(cls, "_generate_chat_stream"):
        return False
    if getattr(cls, "_dvina_resume", False) or resume is None:
        return True
    import inspect

    from fastapi import HTTPException

    rs = resume
    streams = {}  # id(request) -> resume.Stream, for the life of its stream
    convert = cls._convert_to_internal_request
    content_gen = cls._generate_stream_content
    content_sig = inspect.signature(content_gen)
    chat_gen = cls._generate_chat_stream

    def incremental():
        # Looked up on the module at call time, as serving_chat itself does.
        return bool(module.get_serving().incremental_streaming_output)

    def _convert_to_internal_request(self, request, raw_request=None, *args, **kwargs):
        resumed = rs.validate(request)  # Refused is a ValueError: 400
        ids_out = bool(request.stream and request.return_token_ids)
        if ids_out:
            request.return_token_ids = False  # v0.5.21 refuses it on streams
        try:
            adapted, processed = convert(self, request, raw_request, *args, **kwargs)
        finally:
            if ids_out:
                request.return_token_ids = True
        tokenizer = self.tokenizer_manager.tokenizer
        sp = adapted.sampling_params
        seen = rs.prepare(tokenizer, request, sp)  # Refused: 400
        if ids_out or resumed is not None:
            streams[id(processed)] = rs.Stream(
                ids_out, resumed, seen or "", tokenizer,
                sp.get("skip_special_tokens", True), sp.get("spaces_between_special_tokens", True))
        return adapted, processed

    async def replay(self, text, a):
        request, index, content = a["request"], a["index"], a["content"]
        delta = text
        if self.reasoning_parser and request.separate_reasoning:
            _, delta = self._process_reasoning_stream(
                index, delta, a["reasoning_parser_dict"], content, request, None)
        if self._tool_call_parsing_active(request):
            async for _ in self._process_tool_call_stream(
                    index, delta or "", a["parser_dict"], content, request,
                    a["has_tool_calls"], False, flush=False):
                pass

    async def _generate_stream_content(self, *args, **kwargs):
        bound = content_sig.bind(self, *args, **kwargs)
        a = bound.arguments
        stream = streams.get(id(a["request"]))
        if stream is None:
            async for chunk in content_gen(self, *args, **kwargs):
                yield chunk
            return
        index, content = a["index"], a["content"]
        if stream.resumed and index not in stream.primed:
            stream.primed.add(index)
            if stream.seen_text:
                await replay(self, stream.seen_text, a)
        if not stream.ids_out:
            async for chunk in content_gen(self, *args, **kwargs):
                yield chunk
            return
        ids = stream.align(index, content, incremental())
        # One step's chunks form a group; its last chunk carries the step's ids,
        # so a reader that forwards whole groups never shows output whose ids
        # it has not journaled. The parsers produce a group in one pass.
        group = [chunk async for chunk in content_gen(self, *args, **kwargs)]
        if ids:
            tagged = rs.with_ids(group[-1], ids) if group else None
            if tagged is not None:
                group[-1] = tagged
            else:
                import time as _time
                group.append(rs.ids_chunk(content["meta_info"]["id"], int(_time.time()),
                                          a["request"].model, index, ids))
        for chunk in group:
            yield chunk

    async def _generate_chat_stream(self, adapted_request, request, raw_request, *args, **kwargs):
        stream = streams.get(id(request))
        try:
            first = True
            async for chunk in chat_gen(self, adapted_request, request, raw_request, *args, **kwargs):
                if stream is not None and stream.resumed:
                    if first:
                        first = False
                        error = rs.error_of(chunk)
                        if error is not None and error[0] == 409:
                            # Before the first byte: _handle_streaming_request
                            # lets it through, handle_request answers 409.
                            raise HTTPException(status_code=409, detail=error[1])
                        if rs.is_role_chunk(chunk):
                            continue  # the client has the role from the first leg
                    chunk = rs.cap_cached(chunk)
                first = False
                yield chunk
        finally:
            streams.pop(id(request), None)

    cls._convert_to_internal_request = _convert_to_internal_request
    cls._generate_stream_content = _generate_stream_content
    cls._generate_chat_stream = _generate_chat_stream
    cls._dvina_resume = True
    print(f"[sitecustomize] resume: chat streams resume and carry token ids"
          f"{'' if rs.ENABLED else ' (resume disabled, SGLANG_PATCH_RESUME=0)'}",
          file=sys.stderr, flush=True)
    return True


def _patch_resume_sched(module):
    """Resume, 3: the scheduler checks the prompt length and fills the new Req
    as if it had been retracted after producing output_ids. Hooked on
    init_req_max_new_tokens, which handle_generate_request calls for every new
    request after multimodal expansion and before validation, the L3 prefetch
    and queueing."""
    cls = getattr(module, "Scheduler", None)
    if cls is None or not hasattr(cls, "init_req_max_new_tokens"):
        return False
    if getattr(cls, "_dvina_resume", False) or resume is None:
        return True
    from http import HTTPStatus

    rs = resume
    original = cls.init_req_max_new_tokens

    def init_req_max_new_tokens(self, req):
        result = original(self, req)
        taken = rs.take(req)
        if taken is None or req.to_finish is not None or req.finished():
            return result
        ids, surr, prompt_tokens = taken
        if prompt_tokens is not None and len(req.origin_input_ids) != prompt_tokens:
            req.set_finish_with_abort(
                f"prompt_mismatch: the prompt renders to {len(req.origin_input_ids)} tokens; "
                f"dvina_resume says {prompt_tokens}",
                status_code=HTTPStatus.CONFLICT, err_type="prompt_mismatch")
            return result
        processor = getattr(self, "batch_result_processor", None)
        rs.apply(req, ids, surr, getattr(processor, "_maybe_update_reasoning_tokens", None))
        return result

    cls.init_req_max_new_tokens = init_req_max_new_tokens
    cls._dvina_resume = True
    print("[sitecustomize] resume: scheduler starts resumed requests after their output_ids",
          file=sys.stderr, flush=True)
    return True


def _patch_lane(module):
    """Priority lane: see prioritylane.py. Hooks the SPF sort, the chunk
    reservation and admission; upstream priority scheduling stays off."""
    pol = getattr(module, "SchedulePolicy", None)
    adder = getattr(module, "PrefillAdder", None)
    res = getattr(module, "AddReqResult", None)
    if pol is None or adder is None or res is None \
            or not hasattr(pol, "_sort_by_shortest_prefill") \
            or not hasattr(pol, "_shortest_prefill_work") \
            or not hasattr(pol, "shortest_prefill_chunk_limit") \
            or not hasattr(pol, "calc_priority") or not hasattr(adder, "add_one_req"):
        return False
    if getattr(pol, "_priority_lane", False) or prioritylane is None:
        return True
    pl = prioritylane
    if not pl.ENABLED:
        pol._priority_lane = True
        print("[sitecustomize] priority lane disabled (SGLANG_PATCH_LANE=0)",
              file=sys.stderr, flush=True)
        return True
    pol._sort_by_shortest_prefill = staticmethod(
        pl.sort_shortest_prefill(pol._shortest_prefill_work))
    pol.calc_priority = pl.wrap_calc_priority(pol.calc_priority)
    pol.shortest_prefill_chunk_limit = pl.wrap_chunk_limit(pol.shortest_prefill_chunk_limit)
    adder.add_one_req = pl.wrap_add_one_req(adder.add_one_req, res.OTHER)
    pol._priority_lane = True
    print(f"[sitecustomize] priority lane: SPF sorts by priority first; "
          f"priority < 0 holds at most {pl.LOW_MAX} running seats "
          f"and {pl.LOW_TOKENS} tokens while another key was active in the last {pl.ACTIVE_S:.0f} s",
          file=sys.stderr, flush=True)
    return True


def _patch_queue_sched(module):
    """Queue snapshot, 1: the scheduler's GetInternalStateReq reply carries the
    queue. The dispatcher binds self.get_internal_state when the Scheduler is
    built, after this patch has replaced the class attribute."""
    cls = getattr(module, "Scheduler", None)
    if cls is None or not hasattr(cls, "get_internal_state"):
        return False
    if getattr(cls, "_queue_snapshot", False) or queuesnap is None:
        return True
    cls._queue_snapshot = True
    if not queuesnap.ENABLED:
        print("[sitecustomize] queue snapshot disabled (SGLANG_PATCH_QUEUE=0)",
              file=sys.stderr, flush=True)
        return True
    cls.get_internal_state = queuesnap.wrap_get_internal_state(cls.get_internal_state)
    print("[sitecustomize] queue snapshot: scheduler answers GetInternalStateReq with the queue",
          file=sys.stderr, flush=True)
    return True


def _patch_queue_http(module):
    """Queue snapshot, 2: GET /metrics/queue, in front of every other route so
    the Prometheus mount (^/metrics.*, appended at server start) cannot take
    it. Registered even when disabled: unregistered, that mount would answer
    the path with the metrics page."""
    app = getattr(module, "app", None)
    get_state = getattr(module, "get_global_state", None)
    if app is None or get_state is None:
        return False
    if getattr(app.state, "_queue_snapshot", False) or queuesnap is None:
        return True
    from fastapi.responses import JSONResponse

    consumer_of = keypolicy.consumer_of if keypolicy is not None else (lambda labels: None)
    handler = queuesnap.make_route(lambda: get_state().tokenizer_manager, consumer_of, JSONResponse)
    app.add_api_route(queuesnap.ROUTE, handler, methods=["GET"], include_in_schema=False)
    routes = app.router.routes
    routes.insert(0, routes.pop())
    app.state._queue_snapshot = True
    print(f"[sitecustomize] queue snapshot: GET {queuesnap.ROUTE}"
          f"{'' if queuesnap.ENABLED else ' (disabled, answers 404)'}",
          file=sys.stderr, flush=True)
    return True


def _patch_park(module):
    """Prefill parking: see prefillpark.py. Wraps the chunk-boundary stash
    (park), the step entry (release held requests, back-off, resume log) and
    abort_request (a held request can still be aborted). Class attributes, so
    the per-instance bindings made in Scheduler.__init__ pick them up."""
    cls = getattr(module, "Scheduler", None)
    if cls is None or not all(hasattr(cls, n) for n in
                              ("stash_chunked_request", "get_next_batch_to_run", "abort_request")):
        return False
    if getattr(cls, "_prefill_park", False) or prefillpark is None:
        return True
    cls._prefill_park = True
    pp = prefillpark
    if not pp.ENABLED:  # hooks still installed: /set_internal_state can turn it on
        print("[sitecustomize] prefill parking off (SGLANG_PATCH_PARK=0)",
              file=sys.stderr, flush=True)
    from sglang.srt.managers.schedule_batch import release_req

    cls.stash_chunked_request = pp.wrap_stash(cls.stash_chunked_request, release_req)
    cls.get_next_batch_to_run = pp.wrap_next_batch(cls.get_next_batch_to_run)
    cls.abort_request = pp.wrap_abort(cls.abort_request)
    print(f"[sitecustomize] prefill parking: a priority < 0 prefill with >= {pp.MIN_LEFT} tokens left "
          f"yields at a chunk boundary to a waiting priority >= 0 request "
          f"(every {pp.MIN_CHUNKS} chunks at most, {pp.BACKOFF_S:.0f} s back-off)",
          file=sys.stderr, flush=True)
    return True


def _patch_share(module):
    """Decode share: see decodeshare.py. Wraps the step entry (step clock,
    arm after a low prefill) and upstream's _should_defer_prefill."""
    cls = getattr(module, "Scheduler", None)
    if cls is None or not all(hasattr(cls, n) for n in ("get_next_batch_to_run", "_should_defer_prefill")):
        return False
    if getattr(cls, "_decode_share", False) or decodeshare is None or prefillpark is None:
        return True
    cls._decode_share = True
    ds = decodeshare
    cls.get_next_batch_to_run = ds.wrap_next_batch(cls.get_next_batch_to_run)
    cls._should_defer_prefill = ds.wrap_defer(cls._should_defer_prefill)
    print(f"[sitecustomize] decode share: a low-priority prefill waits {ds.SHARE:g} x its chunk time "
          f"(at most {ds.MAX_S:g} s) while a priority >= 0 request decodes",
          file=sys.stderr, flush=True)
    return True


def _patch_lowchunk(module):
    """Low chunks sized to the wait: see lowchunk.py. Wraps the prefill batch
    builder, which reads self.chunked_prefill_size for this step."""
    cls = getattr(module, "Scheduler", None)
    if cls is None or not hasattr(cls, "get_new_batch_prefill"):
        return False
    if getattr(cls, "_low_chunk", False) or lowchunk is None or decodeshare is None:
        return True
    cls._low_chunk = True
    cls.get_new_batch_prefill = lowchunk.wrap_prefill(cls.get_new_batch_prefill)
    print(f"[sitecustomize] low chunks: ~{lowchunk.TARGET_S:g} s each (>= {lowchunk.MIN_TOKENS} tokens) "
          f"while a priority >= 0 request decodes; decode share x{decodeshare.PRESSURE_MIN:g} "
          f"once the oldest low request waits {decodeshare.PRESSURE_HI_S:g} s",
          file=sys.stderr, flush=True)
    return True


def _patch_knobs(module):
    """Runtime knobs: decodeshare.KNOBS join upstream's /set_internal_state."""
    cls = getattr(module, "SchedulerInternalStateController", None)
    rejected = getattr(module, "UpdateRejected", None)
    handler = getattr(module, "_UpdateHandler", None)
    if cls is None or rejected is None or handler is None or not hasattr(cls, "_update_handlers"):
        return False
    if getattr(cls, "_patch_knobs", False) or decodeshare is None:
        return True
    cls._patch_knobs = True
    original = cls._update_handlers

    def _update_handlers(self):
        out = original(self)
        out.update(decodeshare.handlers(self, rejected, handler))
        return out

    cls._update_handlers = _update_handlers
    print(f"[sitecustomize] /set_internal_state also takes {', '.join(decodeshare.KNOBS)}",
          file=sys.stderr, flush=True)
    return True





def _patch_claude_thinking(module):
    """Patch 5, Anthropic side: the claude_thinking field on ChatCompletionRequest,
    so keypolicy.resolve_effort can read thinking.type "disabled" (pydantic
    drops unknown fields)."""
    cls = getattr(module, "ChatCompletionRequest", None)
    if cls is None or not hasattr(cls, "model_fields"):
        return False
    if getattr(cls, "_claude_thinking", False) or keypolicy is None:
        return True
    from typing import Any, Dict, Optional

    from pydantic.fields import FieldInfo

    cls.model_fields[keypolicy.CLAUDE_THINKING_FIELD] = FieldInfo(
        annotation=Optional[Dict[str, Any]], default=None)
    cls.model_rebuild(force=True)
    cls._claude_thinking = True
    print("[sitecustomize] reasoning effort: Anthropic thinking disabled turns thinking off",
          file=sys.stderr, flush=True)
    return True


def _patch_engine_key(module):
    """Engine key: see enginekey.py. Adds the middleware to the module's app at
    import, which every HTTP worker process does."""
    app = getattr(module, "app", None)
    if app is None or not hasattr(app, "add_middleware"):
        return False
    if getattr(app, "_engine_key", False) or enginekey is None:
        return True
    import sglang.srt.utils.auth as auth

    app.add_middleware(enginekey.middleware(auth), fastapi_app=app)
    app._engine_key = True
    state = "set" if enginekey.KEY else "MISSING: closed to all but health, metrics and loopback"
    print(f"[sitecustomize] engine key middleware in process {os.getpid()}: key {state}",
          file=sys.stderr, flush=True)
    return True


def _patch_tokenizer_pool(module):
    """Tokenizer pool: see tokenizerpool.py. Wraps TokenizerManager.__init__,
    which turns TOKENIZERS_PARALLELISM off for multimodal models."""
    cls = getattr(module, "TokenizerManager", None)
    if cls is None:
        return False
    if getattr(cls, "_tokenizer_pool", False) or tokenizerpool is None:
        return True
    cls._tokenizer_pool = True
    cls.__init__ = tokenizerpool.wrap_init(cls.__init__)
    state = "on" if tokenizerpool.ENABLED else "OFF (SGLANG_PATCH_TOKENIZER_PARALLEL=0)"
    print(f"[sitecustomize] tokenizer thread pool after TokenizerManager init: {state}",
          file=sys.stderr, flush=True)
    return True


def _patch_midsystem(module):
    """System messages after the first: see midsystem.py. Wraps the render
    that every Jinja-template chat request goes through."""
    cls = getattr(module, "OpenAIServingChat", None)
    if cls is None or not hasattr(cls, "_render_and_encode_chat_template"):
        return False
    if getattr(cls, "_mid_system", False) or midsystem is None:
        return True
    cls._mid_system = True
    cls._render_and_encode_chat_template = midsystem.wrap_render(cls._render_and_encode_chat_template)
    state = "on" if midsystem.ENABLED else "OFF (SGLANG_PATCH_MID_SYSTEM=0)"
    print(f"[sitecustomize] mid-conversation system messages fold into user text: {state}",
          file=sys.stderr, flush=True)
    return True


_PATCHES = (
    ("proto", TARGET_PROTO, _patch_proto),
    ("mm", TARGET_MM, _patch_mm),
    ("budget", TARGET_BUDGET, _patch_budget),
    ("fp8", TARGET_FP8, _patch_fp8),
    ("chat", TARGET_CHAT, _patch_chat),
    ("tm", TARGET_TM, _patch_tm),
    ("urc", TARGET_URC, _patch_urc),
    ("out", TARGET_OUT, _patch_out),
    ("auth", TARGET_AUTH, _patch_auth),
    ("resume-proto", TARGET_PROTO, _patch_resume_proto),
    ("resume-chat", TARGET_CHAT, _patch_resume_chat),
    ("resume-sched", TARGET_SCHED, _patch_resume_sched),
    ("lane", TARGET_POLICY, _patch_lane),
    ("queue-sched", TARGET_SCHED, _patch_queue_sched),
    ("queue-http", TARGET_HTTP, _patch_queue_http),
    ("park", TARGET_SCHED, _patch_park),
    ("share", TARGET_SCHED, _patch_share),
    ("lowchunk", TARGET_SCHED, _patch_lowchunk),
    ("knobs", TARGET_STATE, _patch_knobs),
    ("midsystem", TARGET_CHAT, _patch_midsystem),
    ("claude-thinking", TARGET_PROTO, _patch_claude_thinking),
    ("tokenizer-pool", TARGET_TM, _patch_tokenizer_pool),
    ("engine-key", TARGET_HTTP, _patch_engine_key),
)


def _install():
    try:
        import builtins

        real_import = builtins.__import__

        busy = []

        def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
            module = real_import(name, globals, locals, fromlist, level)
            # An import made by a patch (pydantic, fastapi) re-enters this hook;
            # the patches run again on the next outer import instead.
            if busy:
                return module
            busy.append(True)
            try:
                _apply_patches()
            finally:
                busy.clear()
            if len(_done) == len(_PATCHES):
                builtins.__import__ = real_import
            return module

        def _apply_patches():
            # Done is per patch, not per module: several patches share a module.
            for label, target, fn in _PATCHES:
                if label in _done:
                    continue
                mod = sys.modules.get(target)
                if mod is None:
                    continue
                try:
                    if fn(mod):
                        _done.add(label)
                except Exception as exc:
                    _done.add(label)  # never retry a broken patch on every import
                    print(f"[sitecustomize] {label} patch failed: {exc!r}",
                          file=sys.stderr, flush=True)

        builtins.__import__ = guarded_import
    except Exception as exc:
        print(f"[sitecustomize] install failed: {exc!r}", file=sys.stderr, flush=True)


_install()
