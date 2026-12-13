# Engine patches: what each one changes

One page per patch, each as before/after flow through the engine. `README.md`
has the install, verify and roll procedure; this file is the picture. Upstream
paths are relative to `/sgl-workspace/sglang/python/sglang/srt/` in the pinned
image (SGLang v0.5.22 since 2026-10-19; v0.5.21 before).

```
 client ─► Caddy ─► Higress ─► smg router ─► ENGINE (r0 / r1)
                                              │
  entrypoints/openai/serving_chat.py ─────────┤ [5] effort: request → key default → server
  entrypoints/openai/protocol.py ─────────────┤ [1] skip_special_tokens forced True
  multimodal/processors/base_processor.py ────┤ [2] placeholder/payload mismatch → 400
  managers/tokenizer_manager.py ──────────────┤ [5] per-key context window
                                              ▼
  mem_cache/unified_radix_cache.py ───────────┤ [6a] prefix match recorded on the request
  mem_cache/prefill_budget.py ────────────────┤ [3] chunk clamped to physical KV
                                              ▼
  layers/quantization/fp8.py ─────────────────┤ [4] prefill GEMM M≥2049 → dequant + cuBLAS
                                              ▼
  managers/scheduler_components/output_streamer.py ─ [6b] "diag" added to cache details

 [9] dvina resume, across three layers:
  entrypoints/openai/protocol.py ─────────────┤ [9a] dvina_resume field
  entrypoints/openai/serving_chat.py ─────────┤ [9b] refusals, parser replay, ids on chunks
  managers/scheduler.py ──────────────────────┤ [9c] Req starts after its output_ids

 [10] priority lane:
  managers/tokenizer_manager.py ──────────────┤ [10a] key's priority stamped (patch 5 hook)
  managers/schedule_policy.py ────────────────┤ [10b] SPF sorts by priority first; low ≤ 3 seats
```

| # | What | Kind | Live since | Hook in `sitecustomize.py` |
|---|---|---|---|---|
| 1 | force `skip_special_tokens` | bug fix | 2026-09-22 | `_patch_proto` |
| 2 | mismatch → 400 + actionable text | bug fix | 2026-09-22 | `_patch_mm` |
| 3 | clamp continuing chunk to physical KV | crash fix | 2026-10-11 | `_patch_budget` |
| 4 | FP8 prefill on dequant + cuBLAS | speed | 2026-10-12 | `_patch_fp8` |
| 5 | per-key context window + effort | policy | 2026-10-14 | `_patch_chat`, `_patch_tm` |
| 6 | cache diagnostics | observe only | 2026-10-19 | `_patch_urc`, `_patch_out` |
| R | key rotation: accept `SGLANG_API_KEY_ALT` too | temporary | 2026-10-19 (ALT empty: no-op) | `_patch_auth` |
| 9 | dvina resume contract, token ids on stream chunks | feature | not yet | `_patch_resume_proto`, `_patch_resume_chat`, `_patch_resume_sched` |
| 10 | priority lane inside SPF: per-key priority, low lane capped at 3 seats / 260K tokens while other keys are active | policy | 2026-10-22 | `_patch_tm` (priority), `_patch_lane` |

---

## 1. Force `skip_special_tokens`

Wraps `ChatCompletionRequest.to_sampling_params` (`entrypoints/openai/protocol.py`).

**Before**
```
 client request  skip_special_tokens: false   (sent with every reasoning request)
      │
      ▼
 model emits a vision control token
      │
      ▼
 detokenizer renders it as literal markup in the reply TEXT
      │
      ▼
 client stores the reply in history ─► next turn resends it
      │
      ▼
 tokenizer turns the markup back into a real IMAGE token, no image attached
      │
      ▼
 500 on every turn, on every replica, forever (the session is poisoned)
```

**After**
```
 client request  skip_special_tokens: false
      │
      ▼
 to_sampling_params ─► [1] forced True
      │
      ▼
 detokenizer drops special-flagged tokens (control, vision, audio)
      │   tool_call, tool_response, think are not special-flagged: they survive,
      │   so the tool-call and reasoning parsers are unaffected
      ▼
 nothing poisonous reaches the history
```

Measured: gateway 500s per week 11, 44, then 0 every week since.

---

## 2. Placeholder/payload mismatch is a 400

Wraps `BaseMultimodalProcessor.legacy_load_mm_data`
(`multimodal/processors/base_processor.py`). Catches the history 1 can no
longer prevent: one poisoned before the patch.

**Before**
```
 prompt has more IMAGE placeholders than images
      │
      ▼
 StopIteration ─► RuntimeError ─► HTTP 500, body ends in a dangling colon
      │
      ▼
 router: 500 is retryable ─► retry ─► each failure is a breaker credit
      │
      ▼
 10 failures ─► circuit breaker opens ─► replica out of rotation (up to 3 h 10 min)
```

**After**
```
 prompt has more IMAGE placeholders than images
      │
      ▼
 RuntimeError whose __context__ is StopIteration ─► [2] ValueError ─► HTTP 400
      │   "...Start a new conversation" (plain words, no markup)
      ▼
 router: 400 is not retryable ─► no retry, no breaker credit, one failed turn

 any other RuntimeError (GPU OOM in preprocessing) ─► still 500, still alerts
```

---

## 3. Clamp continuing prefill chunks to physical KV

Wraps `PrefillBudget.available_chunk_tokens` (`mem_cache/prefill_budget.py`).

**Before**
```
 long prompt, chunked 4096 at a time
      │
      ▼
 chunk N clamped to the budget left (say 1632) ─► budget now ≤ 0
      │
      ▼
 chunk N+1: available_chunk_tokens
      │   budget > 0 ? budget : chunk_limit      ◄ falls back to a FULL 4096
      ▼
 allocator: 4096 asked, 960 free, 0 evictable
      │
      ▼
 "Prefill out of memory" ─► scheduler dies ─► replica restarts (r0, 2026-10-09)
```

**After**
```
 chunk N+1: available_chunk_tokens
      │
      ├── budget > 0 ─► upstream, unchanged
      │
      └── budget ≤ 0 ─► [3] fits = free + evictable − 1 page, whole pages
               │
               ├── fits ≥ 1 page ─► chunk = min(4096, fits)        (clamped)
               └── fits < 1 page ─► None: park this round           (parked)
                        │
                        ▼
                  decode runs, frees or retracts KV ─► chunk resumes next round
```

Measured: a drift-injector drill crashed stock code at the 2026-10-09 state;
patched code parked, resumed, completed and leaked nothing. Live: 0 crashes.

---

## 4. FP8 prefill on dequant + cuBLAS

Wraps `Fp8LinearMethod.apply` (`layers/quantization/fp8.py`); kernel in
`fp8_prefill_dequant.py`. A100 has no FP8 tensor cores, so the FP8 checkpoint
runs weight-only on Marlin.

**Before**
```
 every FP8 linear, any M ─► Marlin (dequant inside the GEMM tile)
      │
      ├── decode / verify, small M: bandwidth-bound ─► Marlin is right
      └── prefill chunk, M = 4096: compute-bound   ─► Marlin is slow
                                                     (cold 8K prefill +38% vs bf16)
```

**After**
```
 FP8 linear
      │
      ├── M ≤ 2048, graph capture, compile ─► Marlin (unchanged)
      │
      └── M ≥ 2049 ─► [4] Triton kernel reads Marlin's tiled FP8 layout
                         ─► bf16 weight in a scratch slab (≤ 128 MB)
                         ─► cuBLAS bf16 GEMM
                     (the weight is bit-identical to what Marlin multiplies)
```

Measured: drained A/B cold prefill −20% (8K) to −14% (128K), NLL unchanged.
Live, median cold-prefill tok/s:

| prompt | bf16 weights | FP8, no patch 4 | FP8 + patch 4 |
|---|---|---|---|
| 8–16K | 3420 | 2802 | 3160 |
| 16–48K | 3204 | 2445 | 3072 |
| 48K+ | 2494 | 2153 | 2425 |

---

## 5. Per-key context window and reasoning effort

Wraps `OpenAIServingChat._convert_to_internal_request` and `_process_messages`
(`entrypoints/openai/serving_chat.py`), and `TokenizerManager._validate_one_request`
(`managers/tokenizer_manager.py`). Policy from `keypolicy.py`, file written by
the key-management side (not in this repo).

**Before**
```
 request: reasoning_effort "low"
      │
      ▼
 _process_messages merges --default-chat-template-kwargs
      │   server default xhigh OVERWRITES the client's effort (only "none" got through)
      ▼
 template renders xhigh for everyone

 context: one --context-length for every key
```

**After**
```
 request (consumer label set by the gateway)
      │
      ▼
 _convert_to_internal_request ─► [5] consumer remembered for this request
      │
      ▼
 _process_messages ─► [5] effort = request ▸ key's effort ▸ default (medium)
      │                  capped at max(key's effort, medium) (2026-10-25)
      │                  pinned into chat_template_kwargs before the merge
      │                  high/max → xhigh, minimal → low (template knows 3)
      ▼
 _validate_one_request ─► upstream checks vs 262,144 (unchanged)
      │
      └─► [5] key window from /opt/keypolicy/policy.json (default 169,000)
               no max_tokens ─► window − prompt − 1
```

Measured: prompt "hi" renders 53 tokens at xhigh, 41 at low, 11 at medium;
before the patch every request rendered 53.

2026-10-25 (the operator: "default medium, high only for personal keys"): the
default is medium (`KEYPOLICY_DEFAULT_EFFORT`, or the file's `default.effort`)
and it is also the ceiling: a request gets at most max(its key's effort,
medium), so only a key whose policy effort is `xhigh` (owner) runs high; any
other key asking for high or xhigh gets medium, and low or thinking off as
asked. `--default-chat-template-kwargs` says medium too, for the case where
this patch fails to load.

---

## 6. Cache diagnostics (observe only)

Wraps `UnifiedRadixCache.match_prefix` (`mem_cache/unified_radix_cache.py`) and
`SchedulerOutputStreamer.get_cached_tokens_details`
(`managers/scheduler_components/output_streamer.py`); logic in `cache_diag.py`.

A hit on this hybrid model needs KV **and** a GDN state at its end:

```
 tokens  0 ─────────────── B ───────── bnd ──── F ──────────────── prompt end
         │ reused (hit)     │◄ recompute         │◄ client changed: unavoidable ►│
                            │ (engine loss F−B)  │
                            │◄ checkpoint at ►│  │
                            │  message start   │  │
                            │  saves bnd − B   │  │
```

### 6a. At admission

**Before**
```
 scheduler: init_next_round_input(tree_cache)   (scheduler.py, before add_one_req)
      │
      ▼
 UnifiedRadixCache.match_prefix
      │  radix walk ─► F = full_kv_hit_length
      │  mamba finalizer ─► B = deepest GDN state ≤ F, branch point
      ▼
 MatchResult ─► req: prefix (B), host hit, branch
      │             F ✗ discarded
      ▼
 prefill from B
```

**After**
```
 UnifiedRadixCache.match_prefix
      │  upstream match, unchanged
      ├──► [6a] req._cache_diag = (F, device hit, host hit, branch)
      ▼          last write wins = the match that admitted the request
 MatchResult ─► req (unchanged) ─► prefill from B (unchanged)
```

### 6b. At finish

**Before**
```
 get_cached_tokens_details(req)
      │  hit  ─► {"device", "host", "storage", "storage_backend"}
      │  cold ─► None
      ▼
 meta_info ─► request-metrics/*.jsonl ─► Vector ─► engine.requests cached_*
```

**After**
```
 get_cached_tokens_details(req)
      │  upstream dict, unchanged
      ├── not finished ─► returned untouched
      └── finished ─► [6b] describe(req): one vectorised scan for im_start (248045)
                           ─► "diag": {kv, hit, branch, msgs, bnd, after}
                           cold ─► {"device": 0, "host": 0, "diag": ...}
      ▼
 meta_info ─► same file ─► Vector (+ diag_* mapping) ─► engine.requests diag_*
```

Cost: one tuple per match, ~0.25 ms per finished request at 262K tokens.
Unchanged: scheduling, cache contents, eviction, outputs, Prometheus counters.

**Roll status:**

1. ClickHouse `diag_*` columns: applied 2026-10-17.
2. Vector mapping: applied 2026-10-17.
3. Engine roll: r1 2026-10-19 11:23Z, r0 12:28Z, with the v0.5.22 upgrade.
   v0.5.22 reports the device prefix as `MatchResult.device_prefix_len`
   (`device_indices` is gone); `cache_diag.py` reads either.

## 9. dvina resume

Wraps `ChatCompletionRequest` (a field), `OpenAIServingChat._convert_to_internal_request`,
`_generate_stream_content` and `_generate_chat_stream` (`entrypoints/openai/serving_chat.py`),
and `Scheduler.init_req_max_new_tokens` (`managers/scheduler.py`); logic in `resume.py`. The
contract is dvina's (`docs/PROTOCOL.md` §1–2 in the dvina repository): a cut turn continues on
any engine from the token ids already streamed.

A resumed request is a request that arrives already retracted: v0.5.21 re-admits a retracted
request with its `output_ids` kept, prefilling prompt + output, and everything that reads
`output_ids` (max_tokens, stop strings and tokens, usage) counts them.

**Before**
```
 POST /v1/chat/completions {"stream": true, "return_token_ids": true}
      │  _convert_to_internal_request ─► 400 "return_token_ids is not supported with streaming"
 POST ... {"dvina_resume": {...}}
      │  pydantic ignores the unknown field ─► a fresh request: the turn starts over
```

**After**
```
 POST ... {"stream": true, "return_token_ids": true, "dvina_resume": {output_ids, prompt_tokens}}
      │
      ▼ [9a] the field parses (unknown keys inside it: 422)
 _convert_to_internal_request
      │  [9b] refuse (400): not a stream, n > 1, logprobs, guided decoding, tool_choice
      │       required or named, output_ids empty, reaching max_tokens, or ending inside a character
      │  render as usual
      │  [9b] custom_params += ids, a character-boundary offset, prompt_tokens
      ▼            (the channel v0.5.21 uses for reasoning terminators; flat keys survive msgpack)
 scheduler.handle_generate_request ─► init_req_max_new_tokens
      │  [9c] len(origin_input_ids) ≠ prompt_tokens ─► abort 409 "prompt_mismatch"
      │  [9c] req.output_ids = ids; send offsets past them; reasoning tokens counted over them;
      │       incremental detokenization starts after them, its context on a character boundary
      ▼
 L3 prefetch and prefix match over prompt + output_ids ─► prefill the tail ─► decode on
      │
      ▼
 _generate_chat_stream
      │  [9b] the 409 abort becomes HTTP 409 before the first byte
      │  [9b] role chunk dropped (the client has it from the first leg)
      │  [9b] first content: the text of output_ids fed through the reasoning and tool-call
      │       parsers, output discarded, so they continue in the state the client saw
      │  [9b] per step: ids whose text is complete, and exactly that text, on the step's
      │       last chunk (an empty-delta chunk if the parsers emitted nothing)
      │  [9b] usage: cached_tokens capped at prompt_tokens (the match covers the output too)
      ▼
 client (dvina): new tokens only; usage cumulative over the turn
```

Token ids on a stream (with or without `dvina_resume`): each step's chunks form a group; the
group's last chunk carries `choices[i].token_ids`. A reader that forwards whole groups never
shows output whose ids it has not stored, so a cut always falls on a group boundary. A chunk
carries only ids whose text is complete and only that text; ids of an unfinished character
wait for the token that completes it (two tokens at most in `verify_resume.py`). A journal of
the chunks therefore ends on a character boundary, which a resume requires.

Unchanged for every request without `return_token_ids` or `dvina_resume`: nothing is
buffered, aligned or rewritten. `SGLANG_PATCH_RESUME=0` refuses resumes (400) and keeps the
ids on chunks.

Not checked on CPU: speculative decoding (DFLASH) and the GDN state on a request that starts
with output already present; the cache hit of a resume (S0 of dvina measures both on drained r1).


v0.5.22 (2026-10-19): the hook points are unchanged and the patch ports as is.
`verify_resume.py` passes in the v0.5.22 image (44 cuts, 3 inside a character), and so do
`verify.py`, `verify_cache_diag.py`, `verify_keypolicy.py` and `verify_keyrotation.py`
with patch 9 installed. Through smg the patch cannot act: the router forwards neither
`return_token_ids` nor `dvina_resume` (dvina OPEN-QUESTIONS 28), so only requests sent to an
engine directly (dvina's legs) reach it.

## 11. Queue on demand (observe only)

Wraps `Scheduler.get_internal_state` (`managers/scheduler.py`) and adds `GET /metrics/queue`
to the app in `entrypoints/http_server.py`; logic in `queuesnap.py`. Feeds a live queue
view (`tuning/docs/QUEUE_MONITORING_PLAN_2026-10-25.md`).

**Before:** per-replica totals only (`sglang:num_queue_reqs`, `/v1/loads`). A request's queue
wait is recorded when it starts, so who is waiting now, for how long and in which order is
invisible.

**After**
```
 GET /metrics/queue (HTTP process; /metrics prefix: no --api-key, like /metrics)
      │  tm.get_internal_state(): upstream GetInternalStateReq over the existing IPC, 3 s timeout
      ▼                                                   └─► 503 "scheduler did not answer"
 scheduler, between two forward steps
      │  upstream reply (server args, memory) + [11] internal_state["queue_snapshot"]:
      │    waiting_queue in its current order (SPF + patch 10), position and wait so far;
      │    chunked prefill with progress, the last prefill batch, the decode batch;
      │    KV used/total, GDN slots; health probes counted, not listed
      ▼
 HTTP process: each rid's key from rid_to_state → obj.custom_labels (patch 5's labels)
      ▼
 JSON: at, age_s, max_running, kv, gdn, running[], waiting[], probes
```

Nothing runs unless the endpoint is called: no work in the scheduler loop, nothing written.
Upstream's only other caller of the request is `/server_info` (no calls in the 24 h before
2026-10-25). A snapshot failure is returned as `{"error": ...}` (HTTP 500) and never breaks
upstream's reply. The communicator serializes callers; after a timeout the late reply goes to
the next caller, so each snapshot carries the scheduler's wall time `at`.

`SGLANG_PATCH_QUEUE=0` turns it off (the route answers 404; left unregistered, upstream's
`^/metrics.*` mount would answer it with the metrics page). `SGLANG_PATCH_QUEUE_TIMEOUT_S`
sets the timeout. Verifier: `verify_queuesnap.py`, 35/35 in the v0.5.22 image (2026-10-25).

## 12. Prefill parking

Wraps `Scheduler.stash_chunked_request`, `Scheduler.get_next_batch_to_run` and
`Scheduler.abort_request` (`managers/scheduler.py`); logic in `prefillpark.py`.

**Before:** one request per replica can be mid-prefill (`chunked_req`). A low-priority prompt
that has started keeps every prefill step until its last chunk; patch 10's priority sort only
orders requests that have not started. 183 normal-key waits overlapped a tenant-a prefill
between 2026-10-22 12:11 and 10-25 09:00 UTC (906 s; owner's 4K prompts waited a median 4.6 s).

**After**
```
 get_next_batch_to_run (step k)
      │  upstream stash: checkpoint_kv_cache → KV + GDN state of the boundary into the tree
      │  [12] chunked prompt priority < 0, ≥ 8192 to go, ≥ 2 chunks since its last park,
      │       no images, no back-off, a labelled priority ≥ 0 request waiting?
      │       → release_req (upstream retract), chunked_req = None, batch_is_full = False,
      │         hold the request (its chunk k-1 is still in flight)
      ▼  prefill batch built from the waiting queue: the normal request goes first
 step k+1: [12] held request appended back to waiting_queue (its in-flight result was
      │       processed and skipped: is_retracted); admitted later as a prefix-cache hit
      ▼  [12] resume log: matched prefix vs the boundary it was parked at
```
A park that admits no normal request starts a 10 s back-off. A client abort during the hold is
handed back to the waiting queue first, so it is honoured. Parked requests count one retraction
(`num_retractions`) and show as parked in `/metrics/queue` (patch 11). Re-queued directly, not
through `_add_request_to_queue`: `--max-queued-requests 32` there can abort a request.

`SGLANG_PATCH_PARK=0` turns it off; `_MIN_LEFT` (8192), `_MIN_CHUNKS` (2), `_BACKOFF_S` (10).
Verifier: `verify_park.py`, 33/33 in the v0.5.22 image (2026-10-25). Not checked on CPU: the
GPU side of releasing a request whose last chunk is in flight (upstream's abort path does the
same) and the resume hit rate; trial on drained r1: `tuning/trial/P12_park.yml`.

Trial 2026-10-25 on drained r1 (`park_trial.py`), a cold 73K-token low prompt: parked at
12288/73227, the resume took all 12288 from cache (`prefill_cache` +12288, 0 recomputed). A
normal 2.8K prompt sent 2.6 s in got its first token at 2.5 s, instead of an estimated 27 s
behind the prefill (0.9 s alone). The long request lost nothing measurable (30.4 s vs 30.6 s
alone), and its greedy output was identical. The short request's decode still alternates with the
long prefill's chunks (16 tokens took 10.4 s); patch 12 only moves the first token. Park and
resume lines always print (one per event).

---

## 13. Decode share, and the scheduling knobs at runtime

`Scheduler.get_next_batch_to_run` and `Scheduler._should_defer_prefill`
(`managers/scheduler.py`), `SchedulerInternalStateController._update_handlers`
(`managers/scheduler_components/internal_state.py`); logic in `decodeshare.py`.

**Before.** `--prefill-decode-interval 1`: one prefill chunk, one decode round,
the next chunk. While tenant-a prefills, a normal key that is answering gets
one ~60 ms decode round (~2.5 tokens with DFLASH) per ~1.7 s chunk: in the
patch 12 trial its first token came at 2.5 s but its 16 tokens took 10.4 s
(alone: 0.25 s). `--enable-mixed-chunk` is no fix: v0.5.22 degrades the
running requests of a mixed step to a plain 1-token decode and the step still
takes the chunk's time. Upstream has no runtime knob for the interval:
`/set_internal_state` accepts only the keys its scheduler lists.

**After**
```
 step entry ─► [13] step clock; a batch that prefills a priority < 0 request arms
      │             a deferral; the longer of the next two step gaps = that chunk's time
      ▼
 _should_defer_prefill ─► [13] patch 12's park retried (a normal request that came
      │                        during the decode rounds is let in now, not a chunk later)
      │                  upstream's interval countdown (always asked)
      │                  [13] defer again while a labelled priority >= 0 request is
      │                       decoding AND only low requests (and probes) would prefill,
      │                       until SHARE x chunk time (max MAX_S) after the chunk
      ▼
 decode rounds; then the next low chunk (re-arms)
```
SHARE 1 (default): decoding normal requests get half the time while a low
prompt prefills (~28 rounds after a 1.7 s chunk instead of 1); the low prompt
takes up to 2x as long, only while a normal request is answering. A waiting
normal or unlabelled request is never deferred. The chunked request just waits
(upstream's own deferral path; its boundary was stashed once).

Runtime knobs, `POST /set_internal_state` with the engine's `--api-key`,
`{"server_args": {...}}`, answered `[true]` / `[false]` (whole update refused
if one value is out of range): `prefill_decode_interval` 0..64, `decode_share`
0..8 (0 off), `decode_share_max_s` 0.1..30, `park` 0/1, `park_min_left`,
`park_min_chunks`, `park_backoff_s`. A change lasts until the process restarts.
The values in force: `GET /metrics/queue` → `tunables`.

`SGLANG_PATCH_DECODE_SHARE` (1), `SGLANG_PATCH_DECODE_SHARE_MAX_S` (4).
Verifier: `verify_share.py` (2026-10-25), timeline with and without the overlap
scheduler's one-step lag. GPU checks: `tuning/trial/p13_checks.py`.

---


## 15. Low chunks sized to the wait, and pressure on the decode share

`Scheduler.get_new_batch_prefill` (`managers/scheduler.py`); logic in
`lowchunk.py`, pressure in `decodeshare.py`.

**Before.** With patch 13 a normal request streaming during a low prefill gets
half the time, but in bursts: each 4096-token low chunk is a 1.2-1.8 s pause.
Upstream's per-step chunk sizing (`dynamic_chunk_sizer`) exists only for
pipeline parallelism and covers continuing chunks only.

**After**
```
 get_new_batch_prefill ─► [15] next prefill low AND a priority >= 0 request decoding?
      │                        size = TARGET_S x the low chunks' measured rate
      │                        (patch 13's step clock; falls as the prefix grows),
      │                        256-aligned, MIN_TOKENS..--chunked-prefill-size
      │                        → self.chunked_prefill_size for this call only
      ▼
 _should_defer_prefill ─► [13] SHARE x pressure x chunk time
                               pressure: 1 while the oldest low request waited < 30 s,
                               linear to 0.25 at 90 s (tenant-a's client hangs up at 120 s)
```
Never above `--chunked-prefill-size`: a bigger chunk's activation memory is
reserved at startup.

Measured 2026-10-25 on drained r1 (`tuning/trial/chunk_trial.py`), a cold 73K
low prompt:

| prefill alone, chunk | 4096 | 2048 | 1024 | 512 |
|---|---|---|---|---|
| tokens/s | 2,477 | 2,108 (−15%) | 2,045 (−17%) | 1,917 (−23%) |

The cliff at 2048 is patch 4: chunks up to 2048 run in the captured prefill
CUDA graphs (`--cuda-graph-max-bs-prefill 2048`) on Marlin, 2049+ on
dequant+cuBLAS (`MIN_M` 2049), 22% less linear-layer time per token.

| normal request streaming 1500 tokens meanwhile | low prefill | longest pause | p95 gap | stream tok/s |
|---|---|---|---|---|
| patch 13 alone (4096) | 45.0 s | 1.75 s | 0.03 s | 45.5 |
| fixed 2048 | 48.1 s | 1.04 s | 0.05 s | 47.3 |
| fixed 1024 | 48.5 s | 0.52 s | 0.42 s | 48.8 |
| **0.4 s (default)** | 48.7 s | **0.45 s** | 0.35 s | 49.9 |
| 0.25 s | 49.1 s | 0.27 s | 0.25 s | 49.9 |

The +8% on the low prompt is paid only while a normal request streams during
its prefill (37% of normal-key decode time overlapped a tenant-a prefill in
the 3 days before patch 13; much less since, as those answers now finish
faster): under 1% of tenant-a's prefill time overall.

Knobs (`/set_internal_state`): `low_chunk_target_s` (0.4; 0 = off),
`low_chunk_tokens` (0 = from the target), `low_chunk_min` (512),
`low_chunk_force` (trials only), `pressure_lo_s` (30), `pressure_hi_s` (90),
`pressure_min` (0.25). Verifier: `verify_share.py`, section 6. Pressure is
CPU-verified only (the trial had no backed-up low queue).


## 16. DFLASH block verification at runtime

`DFlashWorkerV2._block_verification` (`speculative/dflash_worker_v2.py`);
logic in `blockverify.py`, knob through patch 13's list.

**Before.** `--speculative-use-block-verification` is read once at startup;
trying it means a boot per arm, and turning it off means a roll.

**After.** Knob `block_verification` (0/1) on `/set_internal_state` sets the
worker's attribute, which upstream passes to `accept_sampling` on every verify
step, outside the CUDA graphs: the next step uses it. A restart goes back to
the compose flag. Block verification is lossless (the output distribution is
unchanged) and affects sampled drafts only (DFlash2's selector; our clients
send no temperature, so the model default T 1.0 applies).

Measured 2026-10-25 on drained r1 (`tuning/trial/bv_trial.py`, ABBA, 4 rounds
per arm, 1024 tokens per request, default sampling and effort):

| workload | accept off → on | tok/s per request off → on |
|---|---|---|
| short code prompts, c=4 | 4.43 → 4.66 (+5.1%) | 126.6 → 133.2 (+5.2%) |
| 20K-token code context, c=4 | 5.89 → 6.14 (+4.2%) | 155.8 → 162.0 (+4.0%) |
| short, c=1 | 4.55 → 4.57 | 151.0 → 151.4 (prompts differ per arm: inconclusive) |

No errors in 24 rounds. Live: `--speculative-use-block-verification` on r1
from 2026-10-25 18:45 UTC; live A/B against r0 in 30-min blocks.
Verifier: `verify_share.py`, section 7.

## 17. System messages after the first one

`OpenAIServingChat._render_and_encode_chat_template`
(`entrypoints/openai/serving_chat.py`); logic in `midsystem.py`.

**Before.** The Qwen3.8 chat template raises `System message must be at the
beginning.` for a system message anywhere but first: 400. Claude Code (through
the gateway's Anthropic → chat completions conversion) puts one in the middle
of `messages` on every turn (environment, hook context), so its first request
already failed (reported 2026-10-26 by a tester; reproduced through the gateway).

**After.** Right before the template renders:
- leading system messages are joined into the first;
- a later one is appended to the message before it when that is a user
  message, wrapped in `<system-reminder>` … `</system-reminder>`, and becomes
  a user message in place otherwise (after an assistant turn or a tool result).

A system message is never moved into a later message, so every message's
rendering depends only on what precedes it: earlier turns render the same as
the conversation grows, and the prefix cache keeps matching. Requests without
such messages render byte for byte as before. `SGLANG_PATCH_MID_SYSTEM=0`
turns it off. Verifier: `verify_midsystem.py` (real template).

## 18. DFLASH draft window at runtime

`DFlashWorkerV2.draft_window_size` (`speculative/dflash_worker_v2.py`); logic
in `draftwindow.py`, knob through patch 13's list.

With `--speculative-draft-window-size` set at boot the worker keeps a compact
draft req->token table and clamps each request's draft-visible length to the
window on every step, in Python, before the draft forward
(`_compute_compact_draft_seq_lens`; the host-side bounds are recomputed from
the same value each step, the draft attention buffers are full width, the
CUDA graphs take the lengths as inputs). So knob `draft_window` (512..262144)
moves it without a restart. Without the boot flag the compact path is off and
the knob reports None.

Why a window at all (2026-10-26): the draft KV is fp8 and FlashInfer's fp8
attention on SM80 is conversion-bound; without a window the draft runs it over
the whole context (100-260K tokens here) every step. The window frees NO VRAM:
the compact table indexes the same global KV space, so the draft pool keeps
the target's token count. Verifier: `verify_share.py`, section 8.

## 19. The tokenizer's thread pool

`TokenizerManager.__init__` (`managers/tokenizer_manager.py`); `tokenizerpool.py`.

**Before.** For a multimodal model (Qwen3.8 is one) `TokenizerManager.__init__`
sets `TOKENIZERS_PARALLELISM=false`, so SGLang's own `parallel_prompt_encode`
falls back to a one-core encode (boot log: "encode_batch runs serially in this
process").

**After.** The variable is set back to true right after `__init__`. Forked
children (image preprocessing workers) are protected by the tokenizers library,
which turns its pool off in a child forked after use. Measured with the real
tokenizer, ids identical to a plain encode: 98K tokens 165 -> 25 ms, 285K
547 -> 89 ms. The encode runs in the request's executor thread
(`handle_request` uses `run_in_executor`), so this is time to first token.
`SGLANG_PATCH_TOKENIZER_PARALLEL=0` keeps upstream's setting. Check on a live
replica: the boot log has no "runs serially" line.

## 20. The engine key in every HTTP worker

The FastAPI app in `entrypoints/http_server.py`; `enginekey.py`.

**Before.** `--api-key` is SGLang's only engine auth, and SGLang refuses it
with `--tokenizer-worker-num > 1` (each worker asserts `api_key is None`; the
multi-worker path never installs the key middleware).

**After.** The key comes from `SGLANG_ENGINE_API_KEY` (compose sets it to the
same value), and an ASGI middleware added to the module's app at import, which
every worker process does, decides each request with SGLang's own
`utils.auth.decide_request_auth` (looked up by name per request, so patch R's
rotation key still works), the same endpoint levels, the same open
`/health*` and `/metrics*`, the same 401/403 bodies. Loopback callers pass
(SGLang's warmup and the Docker health check call over 127.0.0.1 and send a
key only with `--api-key`). Fails closed: without the variable, everything
but health, metrics and loopback is 401.


Verifier: `verify_enginekey.py`.
