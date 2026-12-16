"""Per-subject runner for the cheap-member pool + CLI.

Enforces the honest protocol for every member, identically:
  * data comes from the shared loader (default: datamod.get_subject) so all members and
    the heavy-model caches share one trial/val/test order per subject;
  * each member trains on Xtr (232) only; any internal selection uses Xval (56); session
    E (Xte) is scored once via predict_proba -> the `honest` softmax;
  * `final` (no-selection companion) comes from predict_final_proba (== honest for one-shot
    members); `val` is predict_proba(Xval), needed by the stacker.

Multiple members can be run in one call and are written to a single `.npz` (store.save_probs
schema), directly loadable by ensemble_honest / stack_honest.

Data provider abstraction: a provider exposes
    get_subject(dataset, subject) -> {Xtr,ytr,Xval,yval,Xte,yte,n_chans,n_classes}
    subject_ids(dataset)          -> [(subject_int, sid_str), ...]
The default provider wraps autosearch.datamod (imported lazily, so the self-test — which
injects a synthetic provider — needs neither scipy nor the real data on disk).
"""
from __future__ import annotations
import argparse
import time
import numpy as np

from .registry import get_member, default_spec, available
from . import store as store_mod


# --------------------------------------------------------------------------- providers
class DatamodProvider:
    """Default provider: the real BCIC-2a data via autosearch.datamod (lazy import)."""

    def __init__(self, use_ea=False):
        self.use_ea = use_ea

    def _dm(self):
        from .. import datamod
        return datamod

    def get_subject(self, dataset, subject):
        return self._dm().get_subject(dataset, subject, use_ea=self.use_ea)

    def subject_ids(self, dataset):
        return self._dm().subject_ids(dataset)


# --------------------------------------------------------------------------- core
def _seed_everything(seed):
    import os
    import random
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:                                   # only if a member pulls torch in
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def run_member_on_subject(name, spec, data, seeds):
    """Train `name` on one subject's data, seed-averaged over `seeds`; return
    (honest, val, final) softmax arrays. Cheap classical members are deterministic,
    so a single seed is normal; seeds>1 matters for RF/ESN/nets."""
    nc = int(data["n_classes"])
    Xtr, ytr = data["Xtr"], data["ytr"]
    Xval, yval = data["Xval"], data["yval"]
    Xte = data["Xte"]
    hon, val, fin = [], [], []
    for seed in seeds:
        _seed_everything(seed)
        m = get_member(name, nc, spec)
        m.fit(Xtr, ytr, Xval, yval)
        p_test = np.asarray(m.predict_proba(Xte), dtype=np.float32)
        p_val = np.asarray(m.predict_proba(Xval), dtype=np.float32)
        p_final = np.asarray(m.predict_final_proba(Xte), dtype=np.float32)
        for tag, p, n in (("honest", p_test, len(Xte)),
                          ("val", p_val, len(Xval)),
                          ("final", p_final, len(Xte))):
            if p.shape != (n, nc):
                raise ValueError(f"{name}: {tag} softmax shape {p.shape}, expected {(n, nc)}")
            if not np.allclose(p.sum(1), 1.0, atol=1e-4):
                raise ValueError(f"{name}: {tag} softmax rows do not sum to 1")
        hon.append(p_test); val.append(p_val); fin.append(p_final)
    return (np.mean(hon, 0).astype(np.float32),
            np.mean(val, 0).astype(np.float32),
            np.mean(fin, 0).astype(np.float32))


def build_store(members, dataset, provider=None, subjects=None, seeds=(0,), specs=None):
    """Run every member on every subject; return a filled store.

    members : list of member names (registry keys)
    specs   : optional {name: spec_dict}; defaults to each member's registry default
    """
    provider = provider or DatamodProvider()
    specs = specs or {}
    ids = provider.subject_ids(dataset)
    if subjects:
        ids = [(s, sid) for (s, sid) in ids if s in subjects]

    store = store_mod.new_store(members, [dataset] * len(members))
    t0 = time.time()
    for s, sid in ids:
        data = provider.get_subject(dataset, s)
        yte, yval = np.asarray(data["yte"]), np.asarray(data["yval"])
        store["order"].append(sid)
        store["y"][sid] = yte
        store["yval"][sid] = yval
        store["honest"][sid] = {}
        store["val"][sid] = {}
        store["final"][sid] = {}
        for name in members:
            spec = specs.get(name, default_spec(name))
            hon, val, fin = run_member_on_subject(name, spec, data, seeds)
            # honest protocol guard: the arrays we cache must line up with the labels
            # we cache for this subject, or the stacker would train on shuffled rows.
            if len(hon) != len(yte) or len(val) != len(yval):
                raise ValueError(f"{sid}/{name}: softmax length != label length "
                                 f"(test {len(hon)} vs {len(yte)}, val {len(val)} vs {len(yval)})")
            store["honest"][sid][name] = hon
            store["val"][sid][name] = val
            store["final"][sid][name] = fin
        print(f"  {sid}: {', '.join(members)}  ({time.time()-t0:.0f}s)", flush=True)
    return store


def report_member_bac(store):
    bac = store_mod.member_honest_bac(store)
    print("\n[honest single-model BAC, seed-avg over subjects]")
    for m, v in bac.items():
        print(f"  {m:28s} {v*100:6.2f}%")


# --------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description="Run cheap ensemble members -> honest val/test softmax cache.")
    ap.add_argument("--members", nargs="+", default=["mdm"],
                    help=f"member names (default: mdm). Available: {available()}")
    ap.add_argument("--dataset", default="2a_ee", help="dataset key passed to the provider (default 2a_ee)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0],
                    help="seeds to average (cheap classical members are deterministic; 1 is fine)")
    ap.add_argument("--subjects", type=int, nargs="*", default=None,
                    help="subset of subjects for a quick smoke run (default: all)")
    ap.add_argument("--use-ea", action="store_true", help="apply Euclidean Alignment in the provider")
    ap.add_argument("--epochs", type=int, default=None,
                    help="override training epochs for torch (Batch C) members; e.g. 5 for a smoke run")
    ap.add_argument("--device", default=None, help="torch device for net members (e.g. cuda, cpu)")
    ap.add_argument("--save-probs", default=None, help="write the member softmax cache to this .npz")
    ap.add_argument("--selftest", action="store_true", help="run the synthetic self-test and exit")
    args = ap.parse_args(argv)

    if args.selftest:
        from .selftest import run_selftest
        return run_selftest()

    for m in args.members:
        if m not in available():
            raise SystemExit(f"unknown member '{m}'. Available: {available()}")
    provider = DatamodProvider(use_ea=args.use_ea)
    # spec overrides (epochs/device) applied to every member; classical members ignore
    # keys they don't use, torch members pick them up.
    specs = {}
    if args.epochs is not None or args.device is not None:
        for m in args.members:
            s = default_spec(m)
            if args.epochs is not None:
                s["epochs"] = args.epochs
            if args.device is not None:
                s["device"] = args.device
            specs[m] = s
    print(f"[cheap_models] members={args.members} dataset={args.dataset} "
          f"seeds={args.seeds} subjects={args.subjects or 'all'}"
          + (f" epochs={args.epochs}" if args.epochs else ""))
    store = build_store(args.members, args.dataset, provider=provider,
                        subjects=args.subjects, seeds=tuple(args.seeds), specs=specs)
    report_member_bac(store)
    if args.save_probs:
        store_mod.save_probs(store, args.save_probs)
    else:
        print("\n(no --save-probs given; nothing written)")


if __name__ == "__main__":
    main()
