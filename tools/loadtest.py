"""Run Locust twice against a running container image, with and without dynamic batching,
and write results/loadtest.json. Used by the load-test workflow.

    python tools/loadtest.py --image tez:ci --users 64 --seconds 60
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def wait_ready(url: str, timeout: int = 90) -> None:
    for _ in range(timeout):
        try:
            urllib.request.urlopen(url + "/readyz", timeout=2)
            return
        except Exception:  # noqa: BLE001
            time.sleep(1)
    raise RuntimeError("container never became ready")


def one(image: str, max_batch: int, users: int, seconds: int, port: int, cpus: str) -> dict:
    name = f"tez-lt-{max_batch}"
    subprocess.run(["docker", "rm", "-f", name], capture_output=True)
    subprocess.run(["docker", "run", "-d", "--name", name, f"--cpus={cpus}", "-p", f"{port}:8000", "-e", f"TEZ_MAX_BATCH={max_batch}", "-e", "TEZ_THREADS=2", image], check=True)
    try:
        url = f"http://localhost:{port}"
        wait_ready(url)
        prefix = f"/tmp/locust-{max_batch}"
        subprocess.run(
            [
                "locust",
                "-f",
                str(ROOT / "tools/locustfile.py"),
                "--headless",
                "-u",
                str(users),
                "-r",
                str(users),
                "-t",
                f"{seconds}s",
                "--host",
                url,
                "--csv",
                prefix,
                "--only-summary",
            ],
            check=True,
        )
        row = next(r for r in csv.DictReader(open(prefix + "_stats.csv")) if r["Name"] == "/v1/classify")
        stats = json.loads(urllib.request.urlopen(url + "/api/stats").read())
        return {
            "max_batch": max_batch,
            "users": users,
            "seconds": seconds,
            "cpus": cpus,
            "requests": int(row["Request Count"]),
            "failures": int(row["Failure Count"]),
            "rps": round(float(row["Requests/s"]), 1),
            "p50_ms": float(row["50%"]),
            "p95_ms": float(row["95%"]),
            "p99_ms": float(row["99%"]),
            "avg_batch": stats.get("avg_batch"),
        }
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="tez:ci")
    ap.add_argument("--users", type=int, default=64)
    ap.add_argument("--seconds", type=int, default=60)
    ap.add_argument("--cpus", default="2")
    ap.add_argument("--out", default=str(ROOT / "results/loadtest.json"))
    a = ap.parse_args()
    runs = [one(a.image, 1, a.users, a.seconds, 8101, a.cpus), one(a.image, 32, a.users, a.seconds, 8102, a.cpus)]
    res = {
        "tool": "Locust",
        "runs": runs,
        "throughput_gain": round(runs[1]["rps"] / max(runs[0]["rps"], 1e-9), 2),
        "p99_change": round(runs[1]["p99_ms"] / max(runs[0]["p99_ms"], 1e-9), 2),
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
