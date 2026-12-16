"""Synthetic self-test for the cheap-model harness. Runs with numpy alone (uses the
pure-numpy dummy member); optionally also exercises MDM if pyriemann is importable.

Verifies, without any real data or GPU:
  1. build_store runs a member over a synthetic multi-subject provider;
  2. the saved .npz has EXACTLY the ensemble_honest schema keys;
  3. save -> load round-trips every array bit-for-bit;
  4. every softmax is (N, n_classes), non-negative, rows sum to 1, and val/test row
     counts match yval/yte (the honest-protocol alignment inside one cache);
  5. assert_aligned RAISES when two caches disagree on trial order (the guard the
     aggregation step relies on), and merge_stores concatenates aligned caches;
  6. (optional) MDM trains and yields valid probabilities on the synthetic data.

Exit code 0 = all pass. Intended for `python -m autosearch.cheap_models.runner --selftest`.
"""
from __future__ import annotations
import tempfile
import os
import numpy as np

from . import store as store_mod
from . import registry
from .runner import build_store


# --------------------------------------------------------------------- synthetic data
class SyntheticProvider:
    """Class-separable Gaussian-ish trials so a member scores above chance.
    Fixed per-subject seed => deterministic, and a fixed stratified val holdout so
    val/test order is stable (mirrors datamod's contract)."""

    def __init__(self, n_subjects=3, n_chans=8, n_times=128, n_classes=4,
                 n_train=120, n_test=96):
        self.n_subjects = n_subjects
        self.n_chans = n_chans
        self.n_times = n_times
        self.n_classes = n_classes
        self.n_train = n_train
        self.n_test = n_test

    def _make(self, rng, n):
        y = rng.integers(0, self.n_classes, size=n)
        X = rng.standard_normal((n, self.n_chans, self.n_times)).astype(np.float32)
        # inject a per-class AMPLITUDE (variance) change on a class-specific channel,
        # so it's learnable by log-variance / covariance features (a mean shift would
        # leave variance untouched and the members near chance).
        for c in range(self.n_classes):
            X[y == c, c % self.n_chans, :] *= (1.5 + c)
        return X, y.astype(np.int64)

    def subject_ids(self, dataset):
        return [(s, f"A{s:02d}") for s in range(1, self.n_subjects + 1)]

    def get_subject(self, dataset, subject):
        rng = np.random.default_rng(1000 + subject)
        Xtr_full, ytr_full = self._make(rng, self.n_train)
        Xte, yte = self._make(rng, self.n_test)
        # fixed stratified 20% val holdout
        val_idx = []
        for c in np.unique(ytr_full):
            idx = np.where(ytr_full == c)[0]
            rng.shuffle(idx)
            k = max(1, int(round(len(idx) * 0.2)))
            val_idx.extend(idx[:k].tolist())
        mask = np.zeros(len(ytr_full), dtype=bool)
        mask[val_idx] = True
        return {"Xtr": Xtr_full[~mask], "ytr": ytr_full[~mask],
                "Xval": Xtr_full[mask], "yval": ytr_full[mask],
                "Xte": Xte, "yte": yte,
                "n_chans": self.n_chans, "n_classes": self.n_classes}


def _check_store_probs(store):
    nc = None
    for sid in store["order"]:
        yte, yval = store["y"][sid], store["yval"][sid]
        for m in store["models"]:
            for tag, arr, ref in (("honest", store["honest"][sid][m], yte),
                                  ("val", store["val"][sid][m], yval),
                                  ("final", store["final"][sid][m], yte)):
                assert arr.ndim == 2, f"{sid}/{m}/{tag} not 2-D"
                assert arr.shape[0] == len(ref), f"{sid}/{m}/{tag} rows {arr.shape[0]} != labels {len(ref)}"
                nc = nc or arr.shape[1]
                assert arr.shape[1] == nc, f"{sid}/{m}/{tag} class count inconsistent"
                assert (arr >= -1e-6).all(), f"{sid}/{m}/{tag} has negative probs"
                assert np.allclose(arr.sum(1), 1.0, atol=1e-4), f"{sid}/{m}/{tag} rows don't sum to 1"


EXPECTED_META = {"__models__", "__datasets__", "__order__"}


def _check_npz_schema(path, store):
    z = np.load(path, allow_pickle=True)
    keys = set(z.files)
    assert EXPECTED_META <= keys, f"missing meta keys: {EXPECTED_META - keys}"
    for sid in store["order"]:
        assert f"{sid}|y" in keys and f"{sid}|yval" in keys, f"missing labels for {sid}"
        for m in store["models"]:
            for tag in ("honest", "val", "final"):
                assert f"{sid}|{m}|{tag}" in keys, f"missing {sid}|{m}|{tag}"
    # no stray keys beyond the documented schema
    allowed = set(EXPECTED_META)
    for sid in store["order"]:
        allowed |= {f"{sid}|y", f"{sid}|yval"}
        for m in store["models"]:
            allowed |= {f"{sid}|{m}|{t}" for t in ("honest", "val", "final")}
    assert keys == allowed, f"unexpected keys: {keys ^ allowed}"


def _check_roundtrip(store, path):
    loaded = store_mod.load_probs(path)
    assert loaded["models"] == store["models"]
    assert loaded["order"] == store["order"]
    for sid in store["order"]:
        assert np.array_equal(loaded["y"][sid], store["y"][sid])
        assert np.array_equal(loaded["yval"][sid], store["yval"][sid])
        for m in store["models"]:
            for tag in ("honest", "val", "final"):
                assert np.array_equal(loaded[tag][sid][m], store[tag][sid][m]), f"roundtrip {sid}|{m}|{tag}"


def _check_alignment_guard(store):
    import copy
    good = copy.deepcopy(store)
    good["models"] = ["copy_" + m for m in good["models"]]
    for sid in good["order"]:                       # rename members so merge doesn't clash
        for d in ("honest", "val", "final"):
            good[d][sid] = {"copy_" + m: v for m, v in good[d][sid].items()}
    store_mod.assert_aligned([store, good])          # aligned -> no raise
    merged = store_mod.merge_stores([store, good])
    assert len(merged["models"]) == len(store["models"]) + len(good["models"])

    bad = copy.deepcopy(good)
    sid0 = bad["order"][0]
    bad["y"][sid0] = bad["y"][sid0][::-1].copy()      # scramble test-label order
    raised = False
    try:
        store_mod.assert_aligned([store, bad])
    except ValueError:
        raised = True
    assert raised, "assert_aligned did NOT catch a test-label order mismatch"


def run_selftest():
    print("=== cheap_models self-test ===")
    provider = SyntheticProvider()

    # register the numpy-only dummy member (test-only)
    registry.register("dummy", "autosearch.cheap_models.members.dummy")

    members = ["dummy"]
    store = build_store(members, "synthetic", provider=provider, seeds=(0,))
    _check_store_probs(store)
    print("[ok] build_store + probability validity")

    bac = store_mod.member_honest_bac(store)
    print(f"[ok] dummy honest BAC = {bac['dummy']*100:.1f}% (chance ~25%)")
    assert bac["dummy"] > 0.4, "dummy member at chance — synthetic signal broken"

    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "cheap_selftest.npz")
        store_mod.save_probs(store, path)
        _check_npz_schema(path, store)
        print("[ok] .npz schema matches ensemble_honest layout exactly")
        _check_roundtrip(store, path)
        print("[ok] save -> load round-trips bit-for-bit")

    _check_alignment_guard(store)
    print("[ok] assert_aligned catches order mismatch; merge_stores concatenates")

    # optional: real MDM member if pyriemann present
    try:
        import pyriemann  # noqa: F401
        have = True
    except Exception:
        have = False
    if have:
        mstore = build_store(["mdm"], "synthetic", provider=provider, seeds=(0,))
        _check_store_probs(mstore)
        mbac = store_mod.member_honest_bac(mstore)["mdm"]
        print(f"[ok] MDM runs end-to-end; honest BAC = {mbac*100:.1f}%")
        assert mbac > 0.4, "MDM at chance on synthetic data"
    else:
        print("[skip] pyriemann not installed — MDM check skipped (harness still validated)")

    print("=== ALL SELF-TESTS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_selftest())
