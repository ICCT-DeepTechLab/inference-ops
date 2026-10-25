"""Offline check of patch 20 (enginekey.py) in the pinned image, no GPU.

    docker run --rm --cpuset-cpus 48-55 --network none \
      -e PYTHONPATH=/opt/enginepatch -e SGLANG_ENGINE_API_KEY=k1 -e SGLANG_API_KEY_ALT=k2 \
      -v $PWD/deploy/enginepatch-next:/opt/enginepatch:ro \
      --entrypoint python3 <pinned image> /opt/enginepatch/verify_enginekey.py

1. The middleware is on the real http_server.app (what every worker imports).
2. With SGLang's real auth module, on a small app with one route per level:
   the key, no key, a wrong key, patch R's alternate key, /health and
   /metrics without a key, a loopback caller, admin-optional and admin-force
   routes; and fail-closed without a key configured.
"""

import os
import sys

import sglang.srt.entrypoints.http_server as hs  # noqa: E402  (sitecustomize patches it)
import sglang.srt.utils.auth as auth  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import enginekey as ek  # noqa: E402

fails = 0


def check(label, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {label}{'  ' + str(detail)[:200] if detail else ''}")


# --- 1. the hook --------------------------------------------------------------
check("installed on http_server.app", getattr(hs.app, "_engine_key", False))
check("middleware in the app's stack",
      any(getattr(m.cls, "__name__", "") == "EngineKeyMiddleware" for m in hs.app.user_middleware))
check("key read from SGLANG_ENGINE_API_KEY", ek.KEY == "k1", ek.KEY)

# --- 2. the rules -------------------------------------------------------------
app = FastAPI()


@app.post("/v1/chat/completions")
async def chat():
    return {"ok": True}


@app.get("/health")
async def health():
    return {"ok": True}


@app.get("/metrics")
async def metrics():
    return {"ok": True}


@app.post("/set_internal_state")
@auth.auth_level(auth.AuthLevel.ADMIN_OPTIONAL)
async def internal_state():
    return {"ok": True}


@app.post("/admin_force")
@auth.auth_level(auth.AuthLevel.ADMIN_FORCE)
async def admin_force():
    return {"ok": True}


app.add_middleware(ek.middleware(auth), fastapi_app=app)
remote = TestClient(app, client=("172.18.0.5", 40000))
local = TestClient(app, client=("127.0.0.1", 40000))
B = lambda k: {"Authorization": f"Bearer {k}"}  # noqa: E731

check("chat with the key: 200", remote.post("/v1/chat/completions", headers=B("k1")).status_code == 200)
check("chat without a key: 401", remote.post("/v1/chat/completions").status_code == 401)
check("chat with a wrong key: 401", remote.post("/v1/chat/completions", headers=B("nope")).status_code == 401)
check("chat with patch R's alternate key: 200",
      remote.post("/v1/chat/completions", headers=B("k2")).status_code == 200)
check("401 body as SGLang's", remote.post("/v1/chat/completions").json() == {"error": "Unauthorized"})
check("/health without a key: 200", remote.get("/health").status_code == 200)
check("/metrics without a key: 200", remote.get("/metrics").status_code == 200)
check("loopback without a key: 200 (warmup, health check)",
      local.post("/v1/chat/completions").status_code == 200)
check("admin-optional with the key: 200", remote.post("/set_internal_state", headers=B("k1")).status_code == 200)
check("admin-optional without a key: 401", remote.post("/set_internal_state").status_code == 401)
check("admin-force with the key: 403 (no admin key configured)",
      remote.post("/admin_force", headers=B("k1")).status_code == 403)

ek.KEY = ""
check("no key configured: chat 401 (fail closed)",
      remote.post("/v1/chat/completions", headers=B("k1")).status_code == 401)
check("no key configured: /health still 200", remote.get("/health").status_code == 200)
check("no key configured: loopback still 200", local.post("/v1/chat/completions").status_code == 200)

print(f"\n{'ALL PASS' if not fails else f'{fails} FAILED'}")
sys.exit(1 if fails else 0)
