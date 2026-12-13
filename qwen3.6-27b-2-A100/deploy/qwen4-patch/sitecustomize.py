"""Qwen4-35B (local/sglang:qwen4-sm80): engine patch 11, the queue on demand
(GET /metrics/queue) for a live queue view, and patch 12 (loopguard.py),
sampling defaults for thinking-off requests plus a stop for repetition loops.
queuesnap.py is a copy of ../enginepatch-next/queuesnap.py; keep them in step.

The Qwen3.8 patch set (../enginepatch-next/sitecustomize.py) targets v0.5.22
and is not loaded here: this image is a different sglang tree. Only the hooks
these patches need are applied, the same way: an import hook that patches
the scheduler and HTTP modules as they load, then removes itself.

The key comes from the request's custom labels (consumer, header
x-request-id-labels), read in the HTTP process; patch 5's routing_key is not
on this engine. SGLANG_PATCH_QUEUE=0 turns it off.
"""

import sys

try:
    import queuesnap
except Exception as _exc:
    queuesnap = None
    print(f"[sitecustomize] queuesnap import failed: {_exc!r}", file=sys.stderr, flush=True)

try:
    import loopguard
except Exception as _exc:
    loopguard = None
    print(f"[sitecustomize] loopguard import failed: {_exc!r}", file=sys.stderr, flush=True)

TARGET_SCHED = "sglang.srt.managers.scheduler"
TARGET_HTTP = "sglang.srt.entrypoints.http_server"
TARGET_PROTOCOL = "sglang.srt.entrypoints.openai.protocol"


def _req_module():
    # sglang main after 2026-12 defines Req in managers/req.py; older trees in schedule_batch.
    import importlib.util
    import os

    spec = importlib.util.find_spec("sglang")
    roots = spec.submodule_search_locations if spec is not None else None
    if roots and os.path.exists(os.path.join(roots[0], "srt", "managers", "req.py")):
        return "sglang.srt.managers.req"
    return "sglang.srt.managers.schedule_batch"


TARGET_BATCH = _req_module()


def _consumer_of(labels):
    c = labels.get("consumer") if isinstance(labels, dict) else None
    return c if isinstance(c, str) and c else None


def _patch_sched(module):
    cls = getattr(module, "Scheduler", None)
    if cls is None or not hasattr(cls, "get_internal_state"):
        return False
    if getattr(cls, "_queue_snapshot", False):
        return True
    cls._queue_snapshot = True
    if queuesnap.ENABLED:
        cls.get_internal_state = queuesnap.wrap_get_internal_state(cls.get_internal_state)
        print("[sitecustomize] queue snapshot: scheduler answers GetInternalStateReq with the queue",
              file=sys.stderr, flush=True)
    return True


def _patch_http(module):
    app = getattr(module, "app", None)
    get_state = getattr(module, "get_global_state", None)
    if app is None or get_state is None:
        return False
    if getattr(app.state, "_queue_snapshot", False):
        return True
    from fastapi.responses import JSONResponse

    handler = queuesnap.make_route(lambda: get_state().tokenizer_manager, _consumer_of, JSONResponse)
    app.add_api_route(queuesnap.ROUTE, handler, methods=["GET"], include_in_schema=False)
    routes = app.router.routes
    routes.insert(0, routes.pop())  # ahead of the ^/metrics.* mount added at start
    app.state._queue_snapshot = True
    print(f"[sitecustomize] queue snapshot: GET {queuesnap.ROUTE}"
          f"{'' if queuesnap.ENABLED else ' (disabled, answers 404)'}", file=sys.stderr, flush=True)
    return True


_PATCHES = ()
if queuesnap is not None:
    _PATCHES += (("queue-sched", TARGET_SCHED, _patch_sched), ("queue-http", TARGET_HTTP, _patch_http))
if loopguard is not None:
    _PATCHES += (("nothink-defaults", TARGET_PROTOCOL, loopguard.patch_protocol),
                 ("loopguard", TARGET_BATCH, loopguard.patch_schedule_batch))
_done = set()


def _install():
    import builtins

    real_import = builtins.__import__
    busy = []

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        module = real_import(name, globals, locals, fromlist, level)
        if busy:
            return module
        busy.append(True)
        try:
            for label, target, fn in _PATCHES:
                if label in _done or target not in sys.modules:
                    continue
                try:
                    if fn(sys.modules[target]):
                        _done.add(label)
                except Exception as exc:
                    _done.add(label)
                    print(f"[sitecustomize] {label} patch failed: {exc!r}", file=sys.stderr, flush=True)
        finally:
            busy.clear()
        if len(_done) == len(_PATCHES):
            builtins.__import__ = real_import
        return module

    builtins.__import__ = guarded_import


if _PATCHES:
    try:
        _install()
    except Exception as _exc:
        print(f"[sitecustomize] install failed: {_exc!r}", file=sys.stderr, flush=True)
