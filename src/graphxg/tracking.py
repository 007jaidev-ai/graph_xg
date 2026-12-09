"""Local experiment logging (W&B-swappable).

log_run(name, config, metrics) -> results/<name>.json + a row in results/summary.csv.
No cloud; fits the owner's local-only decision. Swap the body for wandb later.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def log_run(name: str, config: dict, metrics: dict, results_dir: str = "results") -> dict:
    rd = ROOT / results_dir
    rd.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    rec = {"name": name, "ts": ts, "config": config, "metrics": metrics}
    (rd / f"{name}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")

    summary = rd / "summary.csv"
    row = {"name": name, "ts": ts, **{k: metrics[k] for k in metrics}}
    write_header = not summary.exists()
    with summary.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            w.writeheader()
        w.writerow(row)
    return rec
