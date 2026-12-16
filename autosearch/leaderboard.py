"""Append-only leaderboard at results/autosearch/leaderboard.csv."""
from __future__ import annotations
import csv, json, time
from pathlib import Path

LB = Path("./results/autosearch/leaderboard.csv")
FIELDS = ["timestamp", "run_id", "model", "dataset", "subjects", "seeds",
          "mean_val_bac", "mean_test_bac", "mean_test_kappa", "final", "config"]


def append(row: dict):
    LB.parent.mkdir(parents=True, exist_ok=True)
    new = not LB.exists()
    with LB.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FIELDS})


def make_row(model, dataset, subjects, seeds, res, cfg, final):
    return {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "run_id": f"{model}_{dataset}_{int(time.time())}",
        "model": model, "dataset": dataset,
        "subjects": ",".join(str(s) for s in subjects), "seeds": ",".join(str(s) for s in seeds),
        "mean_val_bac": round(res["mean_val_bac"], 4),
        "mean_test_bac": round(res["mean_test_bac"], 4),
        "mean_test_kappa": round(res["mean_test_kappa"], 4),
        "final": final, "config": json.dumps(cfg, default=str),
    }


def top(n=15):
    if not LB.exists():
        return []
    with LB.open() as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: float(r["mean_val_bac"] or 0), reverse=True)
    return rows[:n]
