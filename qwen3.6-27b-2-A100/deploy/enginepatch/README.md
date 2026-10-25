# Engine patch: `sitecustomize.py`

> **This is `enginepatch-next/`, the development copy.** It is NOT mounted by any
> replica. Patches 1-5 are identical to the live `../enginepatch/` (patch 5 live
> 2026-10-14). Patches 6 (cache diagnostics), R (key rotation) and 9 (dvina
> resume) exist only here, not live yet; so does the installer change that
> lets several patches share a module. Apply = copy into `../enginepatch/`
> right before a roll.

`PATCHES.md` draws each patch as a before/after flow.

Seven patches (1-6 and 9) applied to the running engine without rebuilding the image or
forking SGLang. 1 and 2 are for the image-token poisoning incident (read
`../../docs/INCIDENT-2026-09-20-IMAGE-TOKEN-CASCADE.md` §3a first); 3 is for the
2026-10-09 r0 crash (`../../tuning/docs/TRIAL_2026-10-09_PATCH3_KVRANGE.md`).

1. **Forces `skip_special_tokens: true`** on every chat completion. Clients send
   `false` whenever they ask for reasoning (862/862 requests measured), which
   makes the engine render a vision control token the model emitted back into the
   reply *text*. The client stores that text in its history and resends it; the
   tokenizer turns it back into the real token; the prompt then claims an image
   nobody attached and **every turn 500s forever**.
2. **Turns a placeholder/payload mismatch into a 400** instead of a 500, so the
   router never retries it and no circuit breaker ever counts it.
3. **Never hands a continuing prefill chunk more KV than physically exists.**
   Upstream `PrefillBudget.available_chunk_tokens` falls back to a full chunk
   once the budget is used up; with too little free KV the allocator raises
   "Prefill out of memory" and the scheduler dies. The patch clamps the chunk to
   free + evictable KV, or parks it for the round when not one page fits.
4. **Runs big prefill chunks of FP8 layers on cuBLAS bf16** instead of Marlin
   (`fp8_prefill_dequant.py`). On A100 the FP8 checkpoint is weight-only
   Marlin: right for decode (bandwidth-bound), +38% slower for an 8K cold
   prefill (compute-bound). For a chunk of at least 2049 tokens, a Triton kernel
   dequantizes the layer from Marlin's tiled layout into a bf16 scratch slab
   (128 MB cap) and cuBLAS does the GEMM. Decode, verify and every
   graph-captured prefill size (<= 2048) stay on Marlin. The weight is
   bit-identical to what Marlin multiplies. `SGLANG_PATCH_FP8_DEQUANT=0`
   turns it off; `_MIN_M` and `_SCRATCH` tune it.
5. **Per-key context window and reasoning effort** (`keypolicy.py`, 2026-10-14).
   The engines serve the model's full 262,144 window; each request is held to
   its key's window from `/opt/keypolicy/policy.json`, which keymgr writes
   (`/policy` → context, effort), with the same two checks and error texts as
   upstream. Everyone without an entry, every unlabelled request and every
   request while the file is missing gets `KEYPOLICY_DEFAULT_CONTEXT` (169000).
   A request without `max_tokens` gets `window - prompt - 1`, as the scheduler
   would at that `--context-length`. The same patch fixes effort: in v0.5.21
   `--default-chat-template-kwargs`' `xhigh` overwrote every client
   `reasoning_effort` (only `none` got through, measured on r1); the request's
   effort, else the key's default, is now pinned into `chat_template_kwargs`
   before the merge. `high`/`max` map to `xhigh` and `minimal` to `low`, because
   the Qwen3.8 template accepts only `xhigh`, `medium` and `low`.

6. **Cache diagnostics** (`cache_diag.py`, observes only). On this hybrid
   model a hit has to end where the KV matches *and* a GDN state exists; the
   match computes both and keeps only the second. Per request it now exports
   `kv` (F, KV match end), `hit` (B, the GDN-backed hit), `branch` (where
   upstream records a branch state for the next request), and from the token
   stream `msgs`, `bnd` (last `im_start` at or before F) and `after`
   (message starts after F). F - B is the engine's loss, prompt - F the
   client's. Two hooks: `UnifiedRadixCache.match_prefix` stashes four ints on
   the request (the last match is the one that admitted it), and
   `SchedulerOutputStreamer.get_cached_tokens_details` adds a `diag` object to
   a finished request's details, which the request export already carries.
   `SGLANG_PATCH_CACHE_DIAG=0` turns it off.

9. **dvina resume** (`resume.py`, not live). dvina's contract
   (`docs/PROTOCOL.md` §1–2 in the dvina repository): `return_token_ids` on a
   stream puts each step's token ids on its last chunk, and
   `dvina_resume: {output_ids, prompt_tokens}` continues a cut turn after those
   ids, as a request that arrives already retracted: prefill prompt + output,
   decode on, usage cumulative, parsers replayed silently, HTTP 409 when the
   prompt renders to a different length. `SGLANG_PATCH_RESUME=0` refuses
   resumes. `PATCHES.md` §9 has the flow.

10. **Priority lane** (`prioritylane.py`, live on r0 + r1 2026-10-22). Upstream priority
   scheduling asserts unless `--schedule-policy` is fcfs or lof, and SPF ignores
   `priority`; SPF stays, so the lane lives inside it. Patch 5 stamps every
   request with its key's `priority` from the policy file (`low` -10, `normal` 0
   default, `high` 10; the client's own value is overwritten). The SPF sort puts
   priority first. While another key is active on the replica (a priority
   >= 0 request seen in the last `SGLANG_PATCH_LANE_ACTIVE_S`, 600 s; health
   probes do not count), a request with priority < 0 is admitted only while
   fewer than `SGLANG_PATCH_LANE_LOW_MAX` (3) running requests are low, and
   while that lane is full its requests are left out of SPF's chunk
   reservation; a low request must also fit `SGLANG_PATCH_LANE_LOW_TOKENS`
   (260,000) of low-lane context unless no other low request runs. Off-peak the low lane gets every seat (a fixed cap made
   tenant-a wait for an empty seat on r1, 2026-10-22).
   Nothing running is evicted; `--enable-priority-scheduling` stays off. With
   every priority 0 the order is upstream's. `SGLANG_PATCH_LANE=0` turns it
   off. `verify_lane.py` (38 checks, CPU); the live signs are
   `[prioritylane] cap on` / `cap off` and `low-priority lane full` (at most once a minute).

R. **Key rotation, temporary** (`_patch_auth`). SGLang takes one `--api-key`,
   and Caddy and Higress inject it on the way in, so a plain rotation leaves a
   401 window. With `SGLANG_API_KEY_ALT` set, a request `--api-key` rejects is
   decided again with that key: same rules and endpoint levels (admin
   endpoints never take it when an admin key is set). Empty = no-op.
   `verify_keyrotation.py` (13 checks, CPU). Runbook below, "Key rotation".

## Why a `sitecustomize.py` and not a plugin or a patched image

SGLang discovers plugins through setuptools `entry_points`, so a `HookRegistry`
plugin has to be a pip-installed wheel inside the image. `sitecustomize` needs
neither: `site` imports it at interpreter startup for anything on `PYTHONPATH`,
so a read-only bind mount plus one environment variable is the whole install.
Nothing in the image changes, and reverting is removing the two lines.

The patches are applied from a wrapper around `__import__` rather than by
importing the targets here, so no heavy import (torch) is pulled in early. The
wrapper removes itself once every patch is in.

## Why not at the gateway

That was tried first and **does not work**: a Higress wasm plugin must buffer the
whole request body to rewrite it, the listener runs Istio's default
`per_connection_buffer_limit_bytes: 32768`, and every poisoned body is
404,877–545,051 B. Over the limit the body is forwarded unmodified with no error
and no log line. The engine is the first layer that holds the whole request.

## Install

Both are already wired into `../../docker-compose.yml` (`x-replica-common`):

```yaml
environment:
  - PYTHONPATH=/opt/enginepatch
volumes:
  - ./deploy/enginepatch:/opt/enginepatch:ro
```

It takes effect only on container recreation, so it needs a replica roll —
**one replica at a time**, `../roll-replica.sh`, never a stack-wide `up -d`.
Model load is `start_period` 2400 s, so budget ~40 min per replica with the
other one serving throughout.

Confirm it loaded, per replica:

```bash
docker logs qwen36-27b-r0 2>&1 | grep sitecustomize
#   [sitecustomize] forced skip_special_tokens=True on ChatCompletionRequest
#   [sitecustomize] placeholder/payload mismatch now raises ValueError (400)
#   [sitecustomize] continuing prefill chunks clamped to physical KV
#   [sitecustomize] fp8 Marlin layers use dequant+cuBLAS for M >= 2049
#   [sitecustomize] reasoning effort: request, then key default, then server default
#   [sitecustomize] per-key context from /opt/keypolicy/policy.json, default 169000
#   [keypolicy] loaded: default context 169000, N consumer entries
#   [sitecustomize] queue snapshot: scheduler answers GetInternalStateReq with the queue
#   [sitecustomize] queue snapshot: GET /metrics/queue
#   [sitecustomize] prefill parking: a priority < 0 prefill with >= 8192 tokens left yields ...
# on the first big prefill chunk:
#   [sitecustomize] fp8 prefill dequant path active (first M=4096, ...)
# when patch 3 acts, at most once a minute:
#   [sitecustomize] KV budget exhausted on a continuing chunk: gave N of 4096 ...
```

Then confirm it is actually taking effect on real traffic — the gateway attempt
looked correct and was not:

```bash
docker logs qwen36-27b-r0 --since <local-time> 2>&1 | grep "Receive: obj=" \
  | grep -o "'skip_special_tokens': [A-Za-z]*" | sort | uniq -c
# every consumer request must now read True
```

## Test

`verify.py` runs against the pinned image with no GPU and asserts all of it:
the field is forced, a placeholder mismatch maps to `ValueError`/400, a GPU
OOM still maps to `RuntimeError`/500 so it keeps alerting, and the 2026-10-09
budget state yields a clamped chunk (or a park) instead of 4096.

```bash
IMG=$(docker inspect qwen36-27b-r1 --format '{{.Image}}')
docker run --rm --entrypoint python3 -e PYTHONPATH=/opt/enginepatch \
  -v "$PWD/deploy/enginepatch:/opt/enginepatch:ro" "$IMG" /opt/enginepatch/verify.py
```

Patch 5: `verify_keypolicy.py` (CPU, no GPU; its docstring has the command)
runs the real `TokenizerManager._validate_one_request` with the patch on top,
and renders the real chat template to show which effort the model sees
(prompt of "hi": xhigh 53 tokens, low 41, medium 11, thinking off 13). On a
live replica the same token counts are the check: a `max_tokens: 1` request
with `reasoning_effort: low` must report `prompt_tokens` 41, not 53.

### Patch 6

CPU, no GPU (`verify_cache_diag.py`, command in its docstring): hooks on the
real classes, the `MatchResult` fields still there, `im_start` id against
the tokenizer, the real patched `get_cached_tokens_details` on finished,
unfinished, cold, aborted and never-matched requests, pickling, and the scan
cost (0.25 ms at 262K tokens).

**Roll order** (the Vector sink runs `skip_unknown_fields: false`):

1. `cache_diag.sql` on ClickHouse (nullable columns, nothing else changes).
2. Vector: in the `engine_rows` transform, after `storage` is set, add

   ```
   dg = object(det.diag) ?? {}
   diag_kv = null; diag_hit = null; diag_branch = null
   diag_msgs = null; diag_bnd = null; diag_after = null
   if dg.kv != null { diag_kv = to_int(dg.kv) ?? null }
   if dg.hit != null { diag_hit = to_int(dg.hit) ?? null }
   if dg.branch != null { diag_branch = to_int(dg.branch) ?? null }
   if dg.msgs != null { diag_msgs = to_int(dg.msgs) ?? null }
   if dg.bnd != null { diag_bnd = to_int(dg.bnd) ?? null }
   if dg.after != null { diag_after = to_int(dg.after) ?? null }
   ```

   and the six `"diag_*": diag_*` fields to the output object (explicit null
   tests: VRL's `to_int(null)` is 0). Restart Vector; rows stay NULL until a
   replica runs the patch.
3. Copy this directory into `../enginepatch/`, roll **r1 drained first**, check
   `docker logs qwen36-27b-r1 2>&1 | grep "cache diag"` (two lines) and a
   non-NULL `diag_kv` on r1 rows, then r0.

Reading it:

```sql
SELECT consumer, count() n,
       sum(diag_kv - diag_hit)                     AS engine_loss,   -- F - B
       sum(prompt_tokens - diag_kv)                AS client_loss,   -- prompt - F
       sumIf(diag_bnd - diag_hit, diag_bnd > diag_hit) AS boundary_ckpt_saves, -- option (a)
       countIf(diag_bnd = diag_kv)                 AS diverged_at_message_start
FROM engine.requests FINAL
WHERE diag_kv IS NOT NULL AND prompt_tokens > 20000
GROUP BY consumer ORDER BY engine_loss DESC
```

### Patch 9

CPU, no GPU (`verify_resume.py`, command in its docstring): the hooks on the
real classes; refusals; the real `Scheduler.init_req_max_new_tokens` on a
real `Req` (output_ids, offsets, reasoning tokens, 409, max_tokens and a stop
string across the cut); the real detokenizer and the alignment across every
cut of an output with reasoning, Russian, Chinese, multi-token emoji and a
qwen3_coder tool call, in both streaming modes; and the real
`OpenAIServingChat.handle_request` with the real template and parsers: cut
after every chunk group and resumed, the client sees exactly the uncut stream
(51 of 51), with cumulative usage and no second role chunk.

Live check on a drained replica, before any traffic: dvina's S0 harness
(`spikes/s0-resume/` in the dvina repository) cuts and resumes real
generations and compares them with uncut ones.

### Patch 20

CPU, no GPU (`verify_enginekey.py`, env SGLANG_ENGINE_API_KEY and
SGLANG_API_KEY_ALT set): the middleware on the real `http_server.app`; with
SGLang's real auth module on a small app: key 200, no key / wrong key 401,
patch R's alternate key 200, /health and /metrics open, loopback open,
admin-optional needs the key, admin-force 403 without an admin key, and fail
closed without a key. Live: a request without the key from the engine network
gets 401.

### Patch 19

Live only: after a start the boot log must not say `parallel_prompt_encode:
tokenizers encode_batch runs serially`. Offline speed and id identity:
`parallel_prompt_encode` against `tokenizer.encode` on 98K and 285K-token
prompts with the real tokenizer (2026-10-26 numbers in PATCHES.md).

### Patch 18

CPU, no GPU (`verify_share.py`, section 8): the knob on the real
`SchedulerInternalStateController`; set, out of range refused, reported in the
tunables, no compact cache accepted without raising.

### Patch 17

CPU, no GPU (`verify_midsystem.py`, needs the HF cache mount): the hook on the
real `OpenAIServingChat`; every placement rule, inputs untouched, list
content; with the real Qwen3.8 template: the unpatched request still raises,
the patched one renders, requests without mid-conversation system messages
render byte for byte the same, turn 1 renders the same inside turn 2, and a
system message after a tool result renders.

### Patch 16

CPU, no GPU (`verify_share.py`, section 7): the knob on the real
`SchedulerInternalStateController`; on, off, out of range refused, the worker
found one level in, no draft worker accepted without raising. GPU:
`tuning/trial/bv_trial.py` on drained r1 (ABBA rounds through the knob).

### Patch 15

CPU, no GPU (`verify_share.py`, section 6): the hook on the real `Scheduler`;
the size chosen from the measured rate, its bounds, alignment and every
condition; the configured size restored after the step; the rate measured from
patch 13's step clock; pressure by the oldest low wait; the knobs. GPU:
`tuning/trial/chunk_trial.py` on drained r1.


### Patch 13

CPU, no GPU (`verify_share.py`): the hooks on the real `Scheduler` and
`SchedulerInternalStateController`; when a deferral applies; how long, on a
simulated step timeline with and without the overlap lag, share 0 / 0.5 / 1
and the MAX_S cap; patch 12's park retried at the prefill decision; every
knob through upstream's `set_internal_state` (range checks, unknown keys) and
in the queue snapshot. GPU: `tuning/trial/p13_checks.py` and `park_trial.py`.

### Patch 12

CPU, no GPU (`verify_park.py`, command in its docstring): the hooks on the
real `Scheduler`; the park decision on real `Req`s; a park through upstream's
`checkpoint_kv_cache` and the real `Req.reset_for_retract`; the one-step hold,
the resume (0 recomputed, or counted), the back-off, two chunks between parks,
an abort during the hold, the snapshot's parked entry, and a normal chunked
prompt left alone. GPU: `tuning/trial/P12_park.yml` on drained r1.

### Patch 11

CPU, no GPU (`verify_queuesnap.py`, command in its docstring): the real
`Scheduler.get_internal_state` patched, on real `Req`s (queue order and ages,
chunked prefill progress, prefill and decode batches, a retracted request,
probes, KV and GDN); the reply through the real msgpack IPC codec; a failing
snapshot; the endpoint's keys, 503 and 500 answers; the real
`FanOutCommunicator` after a timeout; and `/metrics/queue` through the real
app after upstream's Prometheus mount, with no API key.

Live check after a roll: `curl -s http://qwen36-27b-r1:8002/metrics/queue`
from a container on `qwen36-27b-backend` returns `"ok": true` and the
running requests the router shows.

## Key rotation

Engines first, senders second, old key retired last; every step keeps a key
that every sender uses accepted by every replica.

1. Generate the new key; in `.env` add `SGLANG_API_KEY_ALT=<new>` and keep
   `SGLANG_API_KEY=<old>`. `secrets/seal.sh` (the private repository).
2. Roll r1, then r0, the usual way (drain, finish in-flight, recreate). Each
   logs `key rotation: a second engine key is also accepted`; a request with
   the new key straight to the rolled replica answers 200.
3. Switch the senders: `.env` `SGLANG_API_KEY=<new>`, `SGLANG_API_KEY_ALT=<old>`,
   seal. Higress: `gateway/apply.sh` (hot, no restart). Caddy reads
   the key from its environment, so it needs `docker compose up -d --no-deps`
   on its service, which cuts edge streams: do it while the engines are idle.
   Benchmarks read `.env` at run time.
4. Once Caddy and Higress send the new key: remove `SGLANG_API_KEY_ALT`, seal;
   each replica stops accepting the old key at its next roll.

The old key stays in the engines' startup logs and `logs-archive/` (the
server_args line prints it); it is worthless after step 4.

### Patch 4

CPU, no GPU (Triton interpreter; uses upstream's own `prepare_fp8_layer_for_marlin`
with the CUDA repack replaced by a transcription of `gptq_marlin_repack.cuh`):

```bash
docker run --rm --network none --entrypoint python3 -e TRITON_INTERPRET=1 \
  -e PYTHONPATH=/opt/enginepatch -v "$PWD/deploy/enginepatch-next:/opt/enginepatch:ro" \
  "$IMG" /opt/enginepatch/verify_fp8_dequant.py
```

GPU, **drained replica only** (checks the layout against the real repack and
Marlin GEMM, then times Marlin vs dequant+cuBLAS for every Qwen3.8-27B linear):

```bash
docker run --rm --gpus '"device=1"' --entrypoint python3 -e PYTHONPATH=/opt/enginepatch \
  -v "$PWD/deploy/enginepatch-next:/opt/enginepatch:ro" "$IMG" /opt/enginepatch/bench_fp8_dequant.py
```

Gates before it goes live: the bench's per-forward total must show a saving;
mem_stress at 128K must pass with the 128 MB scratch; cold prefill 8K/32K/64K/128K
must improve; spec_eval and the kvq suite must not move (the weight is
identical, only accumulation order differs).

Two traps found while building it, both handled in the code:
- Triton's CPU interpreter truncates fp32 -> bf16 even with
  `fp_downcast_rounding="rtne"`, so the kernel rounds to nearest-even by hand.
- Importing the patch module from inside the import hook re-enters the hook;
  a nested failure would mark the patch done for good. `_importing` guards it.

## Remove it when upstream lands

Patches 1-3 are upstream bugs, not local policy; patch 4 is a performance
policy for SM80 and goes when the node moves to a GPU with FP8 tensor cores. Drop this directory and the
two compose lines once the pinned image returns 400 for a malformed multimodal
prompt, clients stop sending `skip_special_tokens: false`, and upstream fixes the
full-chunk fallback in `available_chunk_tokens` (PR #30743 was closed unmerged).
`verify.py` failing after an upgrade is the signal that a patch point moved — the
wrapper degrades to a no-op rather than crashing, so check it deliberately on
every version bump.
