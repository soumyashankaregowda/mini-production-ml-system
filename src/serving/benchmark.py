"""Empirical latency / throughput profiling.

Run:  python -m src.serving.benchmark            (starts its own uvicorn server)
Measures
  A. Online API latency  - N sequential POST /predict over keep-alive HTTP
                           (client-observed + server-side), p50/p95/p99.
  B. API under concurrency - K threads, aggregate RPS and tail latency.
  C. /predict/batch       - 100-row payloads.
  D. In-process model     - single-row predict latency (no HTTP).
  E. Batch throughput     - vectorised scoring, 1k / 10k / 100k rows, + CLI end-to-end.
Writes reports/benchmark.json and reports/figures/latency_hist.png.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as C
from src.serving.inference import ChurnPredictor

PORT = int(os.environ.get("BENCH_PORT", 8011))
URL = f"http://127.0.0.1:{PORT}"
N_SEQ, N_WARMUP, N_THREADS, N_PER_THREAD, N_BATCH_REQ = 2000, 100, 8, 250, 200


def pct(a):
    a = np.asarray(a)
    return {"n": int(a.size), "mean": round(float(a.mean()), 3), "p50": round(float(np.percentile(a, 50)), 3),
            "p95": round(float(np.percentile(a, 95)), 3), "p99": round(float(np.percentile(a, 99)), 3),
            "max": round(float(a.max()), 3)}


def machine_info():
    cpu = platform.processor() or ""
    try:
        cpu = next(l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:  # noqa: BLE001
        pass
    return {"cpu": cpu, "logical_cpus": os.cpu_count(), "python": platform.python_version(),
            "os": platform.platform()}


def start_server():
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "src.serving.app:app", "--port", str(PORT),
                             "--log-level", "warning", "--workers", "1"],
                            cwd=C.ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(100):
        try:
            if httpx.get(f"{URL}/health", timeout=0.5).status_code == 200:
                return proc
        except httpx.HTTPError:
            time.sleep(0.1)
    proc.kill(); raise RuntimeError("server did not start")


def main():
    test = pd.read_csv(C.PROCESSED_DIR / "test.csv")
    recs = test[C.RAW_FEATURES + [C.ID_COL]].replace({np.nan: None}).to_dict("records")
    results = {"machine": machine_info()}

    proc = start_server()
    try:
        with httpx.Client(base_url=URL, timeout=5) as cli:
            for i in range(N_WARMUP):
                cli.post("/predict", json=recs[i % len(recs)])
            client_ms, server_ms = [], []
            for i in range(N_SEQ):
                t0 = time.perf_counter()
                r = cli.post("/predict", json=recs[i % len(recs)])
                client_ms.append((time.perf_counter() - t0) * 1000)
                server_ms.append(float(r.headers["x-latency-ms"]))
                assert r.status_code == 200
            results["api_single_sequential"] = {"client_ms": pct(client_ms), "server_ms": pct(server_ms),
                                                "rps": round(N_SEQ / (sum(client_ms) / 1000), 1)}
            batch_ms = []
            for i in range(N_BATCH_REQ):
                body = {"instances": [recs[(i * 100 + j) % len(recs)] for j in range(100)]}
                t0 = time.perf_counter(); r = cli.post("/predict/batch", json=body)
                batch_ms.append((time.perf_counter() - t0) * 1000)
            results["api_batch_100"] = {"client_ms": pct(batch_ms),
                                        "rows_per_s": round(100 * N_BATCH_REQ / (sum(batch_ms) / 1000), 1)}

        def worker(k):
            lat = []
            with httpx.Client(base_url=URL, timeout=10) as c:
                for i in range(N_PER_THREAD):
                    t0 = time.perf_counter(); c.post("/predict", json=recs[(k * 997 + i) % len(recs)])
                    lat.append((time.perf_counter() - t0) * 1000)
            return lat
        t0 = time.perf_counter()
        with ThreadPoolExecutor(N_THREADS) as ex:
            conc = [x for lat in ex.map(worker, range(N_THREADS)) for x in lat]
        wall = time.perf_counter() - t0
        results["api_concurrent"] = {"threads": N_THREADS, "client_ms": pct(conc),
                                     "rps": round(len(conc) / wall, 1)}
        results["server_metrics_snapshot"] = httpx.get(f"{URL}/metrics").json()
    finally:
        proc.terminate(); proc.wait(5)

    # D. in-process single-row model latency: generic pipeline path vs optimised fast path
    pr = ChurnPredictor()
    for _ in range(50):
        pr.predict_frame(pr.to_frame([recs[0]])); pr.predict_records([recs[0]])
    lat_pipe, lat_fast = [], []
    for i in range(1000):
        r = recs[i % len(recs)]
        t0 = time.perf_counter(); pr.predict_frame(pr.to_frame([r])); lat_pipe.append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter(); pr.predict_records([r]); lat_fast.append((time.perf_counter() - t0) * 1000)
    results["model_inprocess_single_ms"] = {"pipeline_path": pct(lat_pipe), "fast_path": pct(lat_fast)}

    # E. vectorised batch throughput
    thr = {}
    base = test[C.RAW_FEATURES + [C.ID_COL]]
    for n in (1_000, 10_000, 100_000):
        df = base.sample(n, replace=True, random_state=0).reset_index(drop=True)
        runs = []
        for _ in range(3):
            t0 = time.perf_counter(); pr.predict_frame(df); runs.append(time.perf_counter() - t0)
        thr[str(n)] = {"best_s": round(min(runs), 4), "rows_per_s": round(n / min(runs), 0)}
    results["batch_vectorised_throughput"] = thr

    big = C.ROOT / "outputs" / "bench_100k.csv"; big.parent.mkdir(exist_ok=True)
    base.sample(100_000, replace=True, random_state=1).to_csv(big, index=False)
    t0 = time.perf_counter()
    subprocess.run([sys.executable, "-m", "src.serving.predict_batch", "--input", str(big),
                    "--output", str(big.with_name("bench_100k_scored.csv"))], cwd=C.ROOT, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    e2e = time.perf_counter() - t0
    summ = json.loads(big.with_name("bench_100k_scored.summary.json").read_text())
    results["batch_cli_100k_end_to_end"] = {"wall_s_incl_python_startup": round(e2e, 3),
                                            "cli_reported_s": summ["elapsed_s"],
                                            "rows_per_s": summ["throughput_rows_per_s"]}

    (C.REPORT_DIR / "benchmark.json").write_text(json.dumps(results, indent=2))

    fig, ax = plt.subplots(figsize=(6, 3.4), dpi=150)
    cm = np.array(client_ms)
    ax.hist(cm[cm < np.percentile(cm, 99.5)], bins=60, color="#2e86c1", alpha=.85)
    for q, c in (("p50", "#27ae60"), ("p95", "#e67e22"), ("p99", "#c0392b")):
        v = results["api_single_sequential"]["client_ms"][q]
        ax.axvline(v, c=c, ls="--", lw=1.3, label=f"{q} = {v:.2f} ms")
    ax.set_xlabel("Client-observed latency, POST /predict (ms)"); ax.set_ylabel("Requests")
    ax.set_title(f"API latency over {N_SEQ} sequential requests"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "latency_hist.png"); plt.close(fig)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
