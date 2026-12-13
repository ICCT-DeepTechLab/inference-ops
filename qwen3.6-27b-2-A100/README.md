# Qwen on 2×A100 — SGLang inference node

Engine settings, engine patches, metrics and tuning records for one host with
two A100 80GB PCIe GPUs (no P2P):

| GPU | Service | Model | Serving |
|---|---|---|---|
| GPU0 | `qwen36-27b-r0` behind `qwen36-27b-router` | `Qwen/Qwen3.8-27B-FP8` (W8A16 Marlin) | DFlash2 drafter (`incoai/Qwen3.8-27B-DFlash2`), HiCache host tier, `cache_aware` router |
| GPU1 | `qwen4-35b` | `Qwen/Qwen4-35B-A3B-FP8` | NEXTN 3 steps / 4 draft tokens, local SM80 build of sglang main |

GPU1 ran the second Qwen3.8 replica (`qwen36-27b-r1`) until 2026-12-06. That
service is still defined but parked behind the compose profile `r1`; GPU1 runs
`qwen4-35b` or r1, never both.

**Not in this repo:** the gateway in front (TLS, client keys, quotas, rate
limits), key management, alert delivery and the per-request usage store. The
engines publish no host ports; a gateway on the `gwr` network reaches the
router at `http://qwen36-27b-router:8000` and Qwen4 at `http://qwen4-35b:8005`.

> **Names still say `qwen36`.** Containers, networks, the router and the
> API-visible `--served-model-name` remain `qwen36-27b` after the 2026-08-15
> move to Qwen3.8-27B: renaming the services would make a replica-by-replica
> roll impossible. **Read `--model-path`, not the container name, to know which
> weights are loaded.** See [`tuning/docs/UPGRADE_QWEN3.8.md`](tuning/docs/UPGRADE_QWEN3.8.md).

## Compose files

| File | What it adds |
|---|---|
| `docker-compose.yml` | engines: r0, the router, qwen4-35b (r1 behind profile `r1`) |
| `docker-compose.metrics.yml` | Prometheus, Grafana, node-exporter, DCGM exporter |
| `docker-compose.embedder.yml` | **separate project**: TEI CPU embeddings |

> **Compose rule: pass the project files together.**
> ```bash
> docker compose -f docker-compose.yml -f docker-compose.metrics.yml <cmd>
> ```
> The overlay shares the project's networks and volumes; running compose with a
> single file lets the other file's services be treated as orphans.

## Quick start

```bash
# 1. .env with at least SGLANG_API_KEY, HF_TOKEN, GRAFANA_ADMIN_USER/PASSWORD.
#    Optional KEYPOLICY_DIR: directory holding policy.json for engine patch 5
#    (per-key context and reasoning effort); default ./keypolicy, missing = defaults.
# 2. external networks, once
docker network create --internal gwr
docker network create qwen36-27b-engines
# 3. start
docker compose -f docker-compose.yml -f docker-compose.metrics.yml up -d
docker compose -f docker-compose.yml -f docker-compose.metrics.yml ps
```

`qwen4-35b` uses `local/sglang:qwen4-sm80-v5`, built from
[ICCT-DeepTechLab/sglang](https://github.com/ICCT-DeepTechLab/sglang)
(branch `qwen4-sm80`, release `qwen4-sm80-v5`): sglang main plus SM80 fixes
that are not upstream yet (block-FP8 MoE on Marlin, split-K Marlin for small
batches, QSA split-KV decode on Triton, PLE byte decode). Build it with

```bash
git clone -b qwen4-sm80 https://github.com/ICCT-DeepTechLab/sglang.git && cd sglang
docker build -f docker/qwen4-sm80.Dockerfile -t local/sglang:qwen4-sm80-v5 .
```

The service header in `docker-compose.yml` records what is in it and how it
was measured.

## How a request is served

```text
gateway (not here) ──gwr──┬──► qwen36-27b-router :8000  cache_aware
                          │        └──► r0 :8001 (GPU0)   Qwen3.8-27B-FP8 + DFlash2, HiCache
                          └──► qwen4-35b :8005 (GPU1)     Qwen4-35B-A3B-FP8 + NEXTN 3/4

prometheus ──qwen36-27b-engines──► r0 · router · qwen4-35b      (5 s)
           ──qwen36-27b-backend──► dcgm · node-exporter · self
grafana ◄── prometheus     dashboards: overview · sglang · router · gpu · host
```

Decode is bandwidth-bound: at batch size 1 most of a forward pass is weight
movement, so speculative decoding (more tokens per pass) and kernels that move
fewer bytes per pass are what change the number. Host-side tweaks did not.

## Engine patches

The pinned images are patched at import time through `sitecustomize.py`
(mounted read-only at `/opt/enginepatch`), so no image rebuild is needed:

- [`deploy/enginepatch/`](deploy/enginepatch/README.md): Qwen3.8 replicas.
  [`PATCHES.md`](deploy/enginepatch/PATCHES.md) lists every patch with its
  failure mode and test. `enginepatch-next/` is the next set under test.
- [`deploy/qwen4-patch/`](deploy/qwen4-patch/sitecustomize.py): qwen4-35b.
  Patch 11 serves the waiting queue at `GET /metrics/queue`. Patch 12 sets the
  model card's no-thinking sampling defaults and stops requests whose output
  repeats itself (`sglang:loopguard_stops_total`).

## Metrics and alerts

- `prometheus/prometheus.yml`: scrape jobs `sglang-workers` (r0),
  `sglang-qwen4`, `sglang-router`, `dcgm`, `node`, `prometheus`.
- `prometheus/alerts.yml`: target down, GPU temperature and XID, host disk and
  memory, and the qwen4 group (stalled, KV saturated, repetition stops,
  30k+ token generations).
- `prometheus/rules.yml`: serving path, i.e. a replica that holds a queue and
  computes nothing, and router circuit breakers.
- Unit tests: `promtool test rules prometheus/serving_rules_test.yml prometheus/qwen4_alerts_test.yml`.
- There is no `alerting:` block: point Prometheus at your own Alertmanager.
- Grafana and Prometheus bind to `127.0.0.1` only; reach them over an SSH tunnel.

## Documentation

- [docs/OPERATIONS.md](docs/OPERATIONS.md): health checks, rolling a replica,
  logs, rollback, known warnings.
- [docs/INCIDENT-2026-09-20-IMAGE-TOKEN-CASCADE.md](docs/INCIDENT-2026-09-20-IMAGE-TOKEN-CASCADE.md):
  one malformed image prompt fails with a 500 on every replica, and the
  router's default retries and circuit breaker turn that into a fleet-wide 503.
- [tuning/README.md](tuning/README.md): the tuning campaign; decision records
  in `tuning/docs/`, results in `tuning/results/`.
- `benchmarks/`: latency and throughput harnesses.

## Layout

```text
.
├── docker-compose.yml            # engines: r0, router, qwen4-35b (r1 parked)
├── docker-compose.metrics.yml    # Prometheus + Grafana + exporters
├── docker-compose.embedder.yml   # TEI CPU embedding (separate project)
├── deploy/
│   ├── roll-replica.sh           # zero-downtime single-replica roll
│   ├── drain-replica.sh          # take a replica out of the router
│   ├── enginepatch/              # Qwen3.8 engine patches (sitecustomize)
│   └── qwen4-patch/              # Qwen4 engine patches 11-12
├── grafana/provisioning/         # datasource, dashboards, alert rules
├── prometheus/                   # scrape config, rules, rule tests
├── docs/                         # operations manual, incident write-up
├── benchmarks/                   # latency/throughput harnesses
└── tuning/                       # kernel/flag tuning campaign
```
