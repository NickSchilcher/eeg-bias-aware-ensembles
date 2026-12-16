"""Probability store: the on-disk `.npz` schema shared with ensemble_honest.py.

The layout is byte-compatible with `ensemble_honest.save_probs` / `load_probs`, so a
cache written here loads there and vice-versa, and the later `stack_honest.py` can pool
cheap-member caches and the heavy-model caches together with no format glue:

    __models__   : (M,) member names
    __datasets__ : (M,) one dataset key per member
    __order__    : (S,) subject ids, e.g. ['A01', ..., 'A09']
    <sid>|y      : (Nte,)      int test labels (session E)
    <sid>|yval   : (Nval,)     int val labels
    <sid>|<m>|honest : (Nte, C) test softmax at the member's honestly-selected state
    <sid>|<m>|val    : (Nval, C) val softmax at that same state
    <sid>|<m>|final  : (Nte, C) test softmax with NO selection (== honest for one-shot models)

Kept numpy-only on purpose (no torch/optuna import) so the CPU harness stays lean; the
schema is duplicated here rather than imported to keep that decoupling.
"""
from __future__ import annotations
import numpy as np


def new_store(models, datasets):
    return {"models": list(models), "datasets": list(datasets),
            "order": [], "y": {}, "yval": {}, "honest": {}, "val": {}, "final": {}}


def balanced_accuracy(y_true, y_pred) -> float:
    """Pure-numpy balanced accuracy (mean per-class recall); avoids an sklearn import
    so honest per-member BAC can be printed anywhere."""
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    recalls = []
    for c in np.unique(y_true):
        m = y_true == c
        recalls.append(float((y_pred[m] == c).mean()) if m.any() else 0.0)
    return float(np.mean(recalls)) if recalls else 0.0


def member_honest_bac(store):
    """Each member's own honest single-model BAC (seed-averaged softmax, argmax)."""
    out = {}
    for m in store["models"]:
        bacs = [balanced_accuracy(store["y"][sid], store["honest"][sid][m].argmax(1))
                for sid in store["order"]]
        out[m] = float(np.mean(bacs)) if bacs else 0.0
    return out


def save_probs(store, path):
    d = {"__models__": np.array(store["models"]),
         "__datasets__": np.array(store["datasets"]),
         "__order__": np.array(store["order"])}
    for sid in store["order"]:
        d[f"{sid}|y"] = store["y"][sid]
        d[f"{sid}|yval"] = store["yval"][sid]
        for m in store["models"]:
            d[f"{sid}|{m}|honest"] = store["honest"][sid][m]
            d[f"{sid}|{m}|val"] = store["val"][sid][m]
            d[f"{sid}|{m}|final"] = store["final"][sid][m]
    np.savez_compressed(path, **d)
    print(f"[saved] {len(store['models'])} member(s) x {len(store['order'])} subj "
          f"(test+val softmax) -> {path}")


def load_probs(path):
    z = np.load(path, allow_pickle=True)
    models = [str(x) for x in z["__models__"]]
    order = [str(x) for x in z["__order__"]]
    store = {"models": models, "datasets": [str(x) for x in z["__datasets__"]],
             "order": order, "y": {}, "yval": {}, "honest": {}, "val": {}, "final": {}}
    for sid in order:
        store["y"][sid] = z[f"{sid}|y"]
        store["yval"][sid] = z[f"{sid}|yval"]
        store["honest"][sid] = {m: z[f"{sid}|{m}|honest"] for m in models}
        store["val"][sid] = {m: z[f"{sid}|{m}|val"] for m in models}
        store["final"][sid] = {m: z[f"{sid}|{m}|final"] for m in models}
    print(f"[loaded] {len(order)} subjects, members {models} from {path}")
    return store


def assert_aligned(stores, names=None):
    """Guard for the aggregation step (Prompt 8): every cache must share the same
    subject order AND identical y / yval per subject, or merging their softmax columns
    would silently misalign trials. Raises ValueError on the first mismatch."""
    if not stores:
        return
    names = names or [f"store[{i}]" for i in range(len(stores))]
    ref, rname = stores[0], names[0]
    for st, nm in zip(stores[1:], names[1:]):
        if st["order"] != ref["order"]:
            raise ValueError(f"subject order differs: {rname}={ref['order']} vs {nm}={st['order']}")
        for sid in ref["order"]:
            if not np.array_equal(ref["y"][sid], st["y"][sid]):
                raise ValueError(f"{sid}: TEST-label order differs between {rname} and {nm}")
            if not np.array_equal(ref["yval"][sid], st["yval"][sid]):
                raise ValueError(f"{sid}: VAL-label order differs between {rname} and {nm}")


def merge_stores(stores):
    """Concatenate members from several aligned caches into one store (Prompt 8).
    Asserts alignment first."""
    assert_aligned(stores)
    ref = stores[0]
    out = new_store([], [])
    out["order"] = list(ref["order"])
    for sid in ref["order"]:
        out["y"][sid] = ref["y"][sid]
        out["yval"][sid] = ref["yval"][sid]
        out["honest"][sid] = {}
        out["val"][sid] = {}
        out["final"][sid] = {}
    for st in stores:
        for m, dset in zip(st["models"], st["datasets"]):
            if m in out["models"]:
                raise ValueError(f"duplicate member name across caches: '{m}'")
            out["models"].append(m)
            out["datasets"].append(dset)
            for sid in ref["order"]:
                out["honest"][sid][m] = st["honest"][sid][m]
                out["val"][sid][m] = st["val"][sid][m]
                out["final"][sid][m] = st["final"][sid][m]
    return out
