"""Patch 20: the engine key, checked in every HTTP worker.

SGLang refuses --api-key together with --tokenizer-worker-num > 1 (each worker
asserts api_key is None, and the multi-worker path never installs the key
middleware). So the key moves here instead: the key comes from SGLANG_ENGINE_API_KEY and an ASGI
middleware on the module's FastAPI app, installed at import in every worker
process, decides each request with SGLang's own rules:

  - utils.auth.decide_request_auth, looked up by name on every request, so
    patch R's key rotation (SGLANG_API_KEY_ALT) still applies;
  - the same endpoint levels (normal / admin optional / admin force) and the
    same always-open /health* and /metrics* paths;
  - the same 401/403 bodies.

Two differences, both inside the container only: a loopback caller
(127.0.0.1, ::1) is let through, because SGLang's warmup request and the
Docker health check call the engine over loopback and send a key only when
--api-key is set. And it fails closed: without SGLANG_ENGINE_API_KEY every
request that is neither loopback, health nor metrics gets 401.
"""

import os

KEY = os.environ.get("SGLANG_ENGINE_API_KEY", "").strip().strip('"')
LOOPBACK = ("127.0.0.1", "::1")


def is_loopback(scope):
    client = scope.get("client")
    return bool(client) and client[0] in LOOPBACK


def middleware(auth):
    """An ASGI middleware class bound to SGLang's auth module."""
    from fastapi.responses import ORJSONResponse
    from starlette.requests import Request

    class EngineKeyMiddleware:
        def __init__(self, app, *, fastapi_app):
            self.app = app
            self.fastapi_app = fastapi_app

        async def __call__(self, scope, receive, send):
            if scope["type"] != "http" or is_loopback(scope):
                await self.app(scope, receive, send)
                return
            request = Request(scope, receive=receive)
            path = request.url.path
            if KEY:
                decision = auth.decide_request_auth(
                    method=request.method,
                    path=path,
                    authorization_header=request.headers.get("Authorization"),
                    api_key=KEY,
                    admin_api_key=None,
                    auth_level=auth._get_auth_level_from_app_and_scope(self.fastapi_app, scope),
                )
                allowed, status = decision.allowed, decision.error_status_code
            else:  # fail closed
                allowed = path.startswith("/health") or path.startswith("/metrics")
                status = 401
            if not allowed:
                response = ORJSONResponse(
                    content={"error": "Unauthorized" if status == 401 else "Forbidden"},
                    status_code=status,
                )
                await response(scope, receive, send)
                return
            await self.app(scope, receive, send)

    return EngineKeyMiddleware
