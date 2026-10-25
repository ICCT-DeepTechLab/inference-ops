"""Patch 5: per-key context window and reasoning effort.

The gateway authenticates a key and stamps its name on the request as
x-request-id-labels {"consumer": ...} (deploy/higress-consumer-label.sh,
OVERWRITE_IF_EXISTS_OR_ADD), and SGLang keeps it as obj.custom_labels. The
gateway itself cannot vary a limit per key: a WasmPlugin matchRule never
selects by consumer, and it cannot count prompt tokens. The engine can do both,
so per-key limits that depend on tokens live here.

POLICY FILE

keymgr is its only writer (EnginePolicy in keymgr/bot.cs). It is
re-read when its mtime or size changes, checked at most once a second:

    {"version": 1,
     "default":   {"context": 169000},
     "consumers": {"alice": {"context": 262144, "effort": "low"},
                   "bulk":  {"priority": "low"}}}

A consumer without an entry, a request without a consumer label (the direct
hostname, internal tools), and every request while the file is missing or
unreadable get the default context. That default is the window everyone had
before the engine was raised to the model's full 262,144, so a broken policy
file degrades to the old behaviour, never to the full window. A file that
fails to parse keeps the last good copy.

1. CONTEXT. After upstream's own checks against --context-length, a request is
   held to its key's window with the same two checks and the same error text
   (a 400), so clients that recognise the overflow message (OpenCode compacts
   on it) behave exactly as before. A request that names no max_tokens gets
   max_new_tokens = window - prompt - 1, which is what the scheduler does with
   --context-length; without it a 169K key could prompt 160K and then decode
   past its own window up to the engine's 262K.

2. REASONING EFFORT. In v0.5.21 the client's reasoning_effort never reaches the
   chat template. serving_chat._process_messages merges
   --default-chat-template-kwargs into chat_template_kwargs with setdefault,
   and _apply_jinja_template then builds the template kwargs as
   {"reasoning_effort": request.reasoning_effort} updated WITH
   chat_template_kwargs, so the server's "xhigh" overwrites whatever the client
   asked for. A reasoning_effort sent inside chat_template_kwargs is popped
   into request.reasoning_effort first and loses the same way. Measured on r1
   2026-10-14: low, medium, high and chat_template_kwargs low all rendered the
   53-token xhigh prompt; only "none" (thinking off) got through.

   The fix writes the effort into chat_template_kwargs before the merge, so
   setdefault keeps it. The effort is the request's own if it named one,
   else the key's effort from the policy, else the default effort (the
   file's default.effort, else KEYPOLICY_DEFAULT_EFFORT, medium). Qwen3.8's
   template accepts only xhigh, medium and low and raises on anything else,
   so OpenAI-style names are mapped: minimal -> low, high and max -> xhigh.
   none / no_think pass through untouched: upstream already turns them into
   thinking off. An unknown value gets the default.

   CEILING (2026-10-25, the operator: "default medium, high only for personal
   keys"). A request gets at most the higher of its key's effort and the
   default: with the default at medium, only a key whose policy says xhigh
   (owner) can run high; every other key asking for high or xhigh gets
   medium. Lower efforts and thinking off are always allowed.

3. PRIORITY (patch 10, prioritylane.py). Every request gets its key's
   priority, "low" -10, "normal" 0 (the default), "high" 10, or an int; the
   client's own `priority` field is overwritten, so a key cannot pick its
   lane. An unlabelled request gets None (sorts as 0, never turns the cap on). The scheduler hooks of patch 10 act on it; without them it changes
   nothing, upstream priority scheduling being off.
"""

import contextvars
import json
import os
import sys
import threading
import time

PATH = os.environ.get("KEYPOLICY_PATH", "/opt/keypolicy/policy.json")
DEFAULT_CONTEXT = int(os.environ.get("KEYPOLICY_DEFAULT_CONTEXT", "169000"))
CHECK_INTERVAL = 1.0

_EFFORT_MAP = {
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "xhigh",
    "xhigh": "xhigh",
    "max": "xhigh",
}
_THINKING_OFF = ("none", "no_think")
_EFFORT_RANK = {"low": 1, "medium": 2, "xhigh": 3}
DEFAULT_EFFORT = _EFFORT_MAP.get(os.environ.get("KEYPOLICY_DEFAULT_EFFORT", "medium").strip().lower(), "medium")

# Patch 10's lanes. Higher runs first; < 0 is the capped low lane
# (prioritylane.py). An int in the file is taken as is.
_PRIORITY_NAMES = {"low": -10, "normal": 0, "high": 10}

# The consumer of the request being converted, set around
# _convert_to_internal_request (synchronous, so the value cannot leak into
# another request) and read by _process_messages inside it.
_consumer = contextvars.ContextVar("keypolicy_consumer", default=None)


class _Policy:
    def __init__(self):
        self._lock = threading.Lock()
        self._checked = 0.0
        self._stamp = None
        self._default = DEFAULT_CONTEXT
        self._default_effort = DEFAULT_EFFORT
        self._consumers = {}
        self._warned = None

    def _warn(self, msg):
        if msg != self._warned:  # one line per distinct problem, not per request
            self._warned = msg
            print(f"[keypolicy] {msg}", file=sys.stderr, flush=True)

    def _refresh(self):
        now = time.monotonic()
        if now - self._checked < CHECK_INTERVAL:
            return
        with self._lock:
            if now - self._checked < CHECK_INTERVAL:
                return
            self._checked = now
            try:
                st = os.stat(PATH)
            except OSError:
                if self._stamp is not None or self._warned is None:
                    self._stamp = None
                    self._default = DEFAULT_CONTEXT
                    self._consumers = {}
                    self._warn(f"{PATH} missing: every key gets the default {DEFAULT_CONTEXT}")
                return
            stamp = (st.st_mtime_ns, st.st_size)
            if stamp == self._stamp:
                return
            try:
                with open(PATH, "rb") as f:
                    doc = json.load(f)
                default = int(doc.get("default", {}).get("context") or DEFAULT_CONTEXT)
                default_effort = _EFFORT_MAP.get(
                    str(doc.get("default", {}).get("effort") or "").strip().lower(), DEFAULT_EFFORT)
                consumers = {}
                for name, entry in (doc.get("consumers") or {}).items():
                    if not isinstance(entry, dict):
                        continue
                    ctx = entry.get("context")
                    eff = entry.get("effort")
                    pri = entry.get("priority")
                    if isinstance(pri, str):
                        pri = _PRIORITY_NAMES.get(pri.strip().lower())
                    consumers[str(name)] = (
                        int(ctx) if isinstance(ctx, int) and ctx > 0 else None,
                        eff if isinstance(eff, str) and eff else None,
                        pri if isinstance(pri, int) and not isinstance(pri, bool) else 0,
                    )
            except Exception as exc:  # keep the last good copy
                self._warn(f"{PATH} unreadable, keeping the previous policy: {exc!r}")
                return
            self._stamp = stamp
            self._default = default
            self._default_effort = default_effort
            self._consumers = consumers
            self._warned = None
            print(f"[keypolicy] loaded: default context {default}, default effort {default_effort}, "
                  f"{len(consumers)} consumer entries", file=sys.stderr, flush=True)

    def context(self, consumer):
        self._refresh()
        entry = self._consumers.get(consumer) if consumer else None
        return entry[0] if entry and entry[0] else self._default

    def effort(self, consumer):
        self._refresh()
        entry = self._consumers.get(consumer) if consumer else None
        return entry[1] if entry else None

    def default_effort(self):
        self._refresh()
        return self._default_effort

    def priority(self, consumer):
        self._refresh()
        entry = self._consumers.get(consumer) if consumer else None
        return entry[2] if entry else 0


POLICY = _Policy()


def consumer_of(labels):
    if isinstance(labels, dict):
        c = labels.get("consumer")
        if isinstance(c, str) and c:
            return c
    return None


CLAUDE_THINKING_FIELD = "claude_thinking"


def claude_thinking_disabled(request):
    """Anthropic `thinking: {"type": "disabled"}`. The gateway's Anthropic ->
    chat completions conversion (Higress ai-proxy) maps "enabled" to
    reasoning_effort by budget (< 4096 low, < 16384 medium, else high) but sets
    nothing for "disabled"; it does forward the object as `claude_thinking`."""
    ct = getattr(request, CLAUDE_THINKING_FIELD, None)
    return isinstance(ct, dict) and str(ct.get("type", "")).lower() == "disabled"


def resolve_effort(request, consumer):
    """Pin the effort into chat_template_kwargs so the server default cannot
    overwrite it. Called before upstream's _process_messages."""
    ctk = dict(request.chat_template_kwargs or {})
    default = POLICY.default_effort()
    own = POLICY.effort(consumer)
    asked = request.reasoning_effort
    if asked is None:
        asked = ctk.get("reasoning_effort")
    if asked is None and claude_thinking_disabled(request):
        asked = "none"
    if asked is None:
        asked = own if own is not None else default
    key = asked.strip().lower() if isinstance(asked, str) else ""
    if key in _THINKING_OFF:
        request.reasoning_effort = key
        return
    mapped = _EFFORT_MAP.get(key, default)
    ceiling = _EFFORT_MAP.get(str(own or "").strip().lower(), default)
    if _EFFORT_RANK[ceiling] < _EFFORT_RANK[default]:
        ceiling = default
    if _EFFORT_RANK[mapped] > _EFFORT_RANK[ceiling]:
        mapped = ceiling
    ctk["reasoning_effort"] = mapped
    request.chat_template_kwargs = ctk
    request.reasoning_effort = mapped


def enforce_context(tm, obj, input_ids):
    """Hold a request to its key's window. Called after upstream's checks."""
    sp = getattr(obj, "sampling_params", None)
    if not isinstance(sp, dict):
        return
    limit = POLICY.context(consumer_of(getattr(obj, "custom_labels", None)))
    if limit >= tm.context_len:
        return
    n_input = len(input_ids) if input_ids is not None else 0
    counted = n_input + tm.num_reserved_tokens
    if counted >= limit:
        raise ValueError(
            f"The input ({counted} tokens) is longer than the "
            f"model's context length ({limit} tokens). "
            f"This API key's context window is {limit} tokens."
        )
    max_new = sp.get("max_new_tokens")
    if max_new is None:
        sp["max_new_tokens"] = max(1, limit - n_input - 1)
    elif max_new + counted > limit:
        raise ValueError(
            f"Requested token count exceeds the model's maximum context length "
            f"of {limit} tokens. You requested a total of {max_new + counted} "
            f"tokens: {counted} tokens from the input messages and "
            f"{max_new} tokens for the completion. Please reduce the number "
            f"of tokens in the input messages or the completion to fit within the limit."
        )


def assign_priority(obj):
    """Patch 10: the key's priority, default 0. Overwrites what the client
    sent, so a client cannot choose its own lane. A request without a
    consumer label (the engine's own warm-up, health probes, tools on the
    backend network) gets None: it sorts as 0 but never turns the lane's cap
    on. Called after upstream's checks, before the tokenized request is
    built from obj."""
    consumer = consumer_of(getattr(obj, "custom_labels", None))
    obj.priority = POLICY.priority(consumer) if consumer else None
    tag_key(obj, consumer)


ROUTING_KEY_PREFIX = "key:"


def tag_key(obj, consumer):
    """Patch 11b: the key's name, carried to the scheduler in routing_key.

    The scheduler never sees the labels (the tokenized request has no field
    for them), so patch 11's queue snapshot used to look the key up in the
    HTTP process's own request table; with several tokenizer workers each
    knows only its own requests. routing_key does reach the scheduler, and
    only drives scheduling under --schedule-policy routing-key (not used
    here); otherwise it feeds the per-key running-request metrics. A client's
    own routing key (x-smg-routing-key) is kept."""
    if consumer and getattr(obj, "routing_key", None) is None and hasattr(obj, "routing_key"):
        obj.routing_key = ROUTING_KEY_PREFIX + consumer


def key_of_routing_key(routing_key):
    """The key name tag_key put in routing_key, or None."""
    if isinstance(routing_key, str) and routing_key.startswith(ROUTING_KEY_PREFIX):
        return routing_key[len(ROUTING_KEY_PREFIX):] or None
    return None
