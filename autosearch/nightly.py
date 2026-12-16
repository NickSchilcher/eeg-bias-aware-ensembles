"""
One batch of automated search across several model/dataset jobs. Designed to be
called by a scheduler (Windows Task Scheduler) once a day. Each call adds N more
trials to each study (studies are resumable), then refreshes the best-config
test evaluation, then prints the current leaderboard.

    python -m autosearch.nightly --trials 15

Edit JOBS below to choose what the nightly sweep explores.
"""
from __future__ import annotations
import argparse, traceback
from . import leaderboard
from .search import run_search, best_final

# (model, dataset, search-subjects subset).  Subset = one strong / medium / weak
# subject for fast search; best config is re-evaluated on all 9 afterwards.
JOBS = [
    ("riemann",   "2b", [4, 6, 2]),
    ("atcnet",    "2a", [1, 4, 2]),
    ("eegnet",    "2a", [1, 4, 2]),
    ("conformer", "2a", [1, 4, 2]),
    ("mamba",     "2a", [1, 4, 2]),
    ("eegpt",     "2a", [1, 4, 2]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=15, help="trials to add per job per run")
    ap.add_argument("--seeds", type=int, nargs="*", default=[7, 11])
    ap.add_argument("--jobs", nargs="*", default=None,
                    help="optional subset of model names to run this batch")
    args = ap.parse_args()

    jobs = [j for j in JOBS if (args.jobs is None or j[0] in args.jobs)]
    for model, dataset, subs in jobs:
        print(f"\n========== {model} / {dataset} ==========")
        try:
            run_search(model, dataset, args.trials, subs, args.seeds)
            best_final(model, dataset, args.seeds)
        except Exception:
            print(f"[skip] {model}/{dataset} failed:\n{traceback.format_exc()}")

    print("\n================ LEADERBOARD (top 15 by val BAC) ================")
    for r in leaderboard.top(15):
        print(f"  {r['mean_val_bac']}  test={r['mean_test_bac']}  {r['model']:9s} {r['dataset']:3s}  "
              f"final={r['final']}  {r['config'][:80]}")


if __name__ == "__main__":
    main()
