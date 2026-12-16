"""
Config-driven runner.  Run from downstream/ as a module:

    python -m autosearch.run_experiment --model riemann --dataset 2b
    python -m autosearch.run_experiment --model atcnet --dataset 2a --subjects 1 3 7 --seeds 7 11 13
    python -m autosearch.run_experiment --model riemann --dataset 2b --final \
           --override bands=fine cov=oas clf=lda use_ea=false

Selection metric is validation balanced accuracy; test is reported but never
used for selection. --final refits on train+val before the test report.
"""
from __future__ import annotations
import json, argparse, time
from pathlib import Path
import numpy as np

from . import datamod, engine, leaderboard
from .registry import get_entry

RUNS = Path("./results/autosearch/runs")


def evaluate_config(model, dataset, cfg, subjects=None, seeds=(7,), final=False):
    entry = get_entry(model)
    kind = entry["kind"]
    use_ea = bool(cfg.get("use_ea", entry["defaults"].get("use_ea", True)))
    ids = datamod.subject_ids(dataset)
    if subjects:
        ids = [(s, sid) for (s, sid) in ids if s in subjects]
    seed_list = [seeds[0]] if kind == "sklearn" else list(seeds)   # sklearn is deterministic

    per_subject, vb, tb, tk = {}, [], [], []
    for s, sid in ids:
        data = datamod.get_subject(dataset, s, use_ea=use_ea)
        nc = data["n_classes"]
        sv, st, sk = [], [], []
        for seed in seed_list:
            if kind == "sklearn":
                val, test = engine.run_sklearn(entry["build"], cfg, data, nc, fit_on_trainval=final)
            else:
                val, test = engine.run_torch(entry["build"], cfg, data, nc, seed=seed, fit_on_trainval=final)
            sv.append(val["balanced_accuracy"]); st.append(test["balanced_accuracy"])
            sk.append(test["cohen_kappa"])
        per_subject[sid] = {"val_bac": float(np.mean(sv)), "test_bac": float(np.mean(st)),
                            "test_kappa": float(np.mean(sk))}
        vb.append(np.mean(sv)); tb.append(np.mean(st)); tk.append(np.mean(sk))
    return {"mean_val_bac": float(np.mean(vb)), "mean_test_bac": float(np.mean(tb)),
            "mean_test_kappa": float(np.mean(tk)), "per_subject": per_subject}


def _parse_overrides(pairs):
    out = {}
    for p in pairs or []:
        k, v = p.split("=", 1)
        try:
            out[k] = json.loads(v)
        except Exception:
            out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", default="2b")
    ap.add_argument("--subjects", type=int, nargs="*", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=[7])
    ap.add_argument("--override", nargs="*", default=[])
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args()

    entry = get_entry(args.model)
    cfg = {**entry["defaults"], **_parse_overrides(args.override)}
    print(f"[run] model={args.model} dataset={args.dataset} cfg={cfg}")
    t0 = time.time()
    res = evaluate_config(args.model, args.dataset, cfg, args.subjects, tuple(args.seeds), args.final)
    res["elapsed_seconds"] = time.time() - t0
    res["config"] = cfg

    RUNS.mkdir(parents=True, exist_ok=True)
    row = leaderboard.make_row(args.model, args.dataset,
                               args.subjects or [s for s, _ in datamod.subject_ids(args.dataset)],
                               args.seeds, res, cfg, args.final)
    (RUNS / f"{row['run_id']}.json").write_text(json.dumps(res, indent=2))
    leaderboard.append(row)
    print(f"[done] val_BAC={res['mean_val_bac']:.4f}  test_BAC={res['mean_test_bac']:.4f}  "
          f"test_kappa={res['mean_test_kappa']:.4f}  ({res['elapsed_seconds']:.1f}s)")
    print("per-subject test BAC:",
          " ".join(f"{k}:{v['test_bac']*100:.1f}" for k, v in res["per_subject"].items()))


if __name__ == "__main__":
    main()
