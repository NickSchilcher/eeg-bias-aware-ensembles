"""
HONEST-EPOCH cross-dataset ensemble — the honest counterpart to ensemble_peek.py,
with the ensemble WEIGHT held FIXED.

ensemble_peek.py full-trains each member (all 288 session-T trials) and reports the
softmax at each member's BEST-TEST epoch (peeked). This script evaluates the SAME
members honestly at the epoch level, while leaving the weight exactly where you put it:

  * each member trains on Xtr ONLY (20% of session T held out as validation -> 232 trials);
  * each member's reported epoch is the one with the best VALIDATION BAC — selection
    never sees session E (honest epoch selection, same rule as diagnose_ee / engine);
  * the ensemble WEIGHT is held FIXED at the value you pass (NOT tuned on test).

Purpose: ISOLATE the epoch-peek from the weight-peek. It answers "what does THIS specific
weighted ensemble (e.g. trial40 @ 0.60/0.40, or trial20 @ 0.50/0.50) score once each
member's epoch is chosen honestly, with the weight left exactly where the test sweep put it".

Reported numbers:
  * honest = ensemble of each member's best-VAL-epoch test softmax, fixed weights.
  * final  = ensemble of each member's LAST-epoch test softmax (no selection at all).
  * per-member honest single-model BAC is printed as a by-product (e.g. the augmented
    EEGEncoder winner's honest number, still missing from the paper's decomposition).

Two honesty levels, reported together:
  * honest-EPOCH (always): each member's epoch chosen on val, WEIGHT held fixed at --weights.
    Removes the epoch peek only. Comparable head-to-head with the peeked 88.12% (same weight).
  * FULLY honest (add --weight-on-val STEP): ALSO pick one global weight on pooled VAL BAC,
    never on E. Removes the epoch peek AND the weight peek.

Caveat that survives even the fully-honest number (state it in the paper, §6): the member
CONFIGS (trial 40/20, aug settings) were themselves chosen by the PEEKED Optuna search, so
config-level test-adaptation remains. Making that honest too needs a val-objective HP search
that includes the aug dims — see search_honest_aug.py.

    # honest-epoch (weight fixed 0.60/0.40) AND fully-honest (weight on val) — trial 40
    python -m autosearch.ensemble_honest --models eegencoder fbcnet \
           --datasets 2a_ee 2a_fb --studies peek_aug peek_aug --trials 40 -1 \
           --weights 0.6 0.4 --weight-on-val 0.05 --seeds 7 11 --epochs 500 \
           --save-probs ens_honest_t40.npz

    # same for trial 20 @ 0.50/0.50
    python -m autosearch.ensemble_honest --models eegencoder fbcnet \
           --datasets 2a_ee 2a_fb --studies peek_aug peek_aug --trials 20 -1 \
           --weights 0.5 0.5 --weight-on-val 0.05 --seeds 7 11 --epochs 500 \
           --save-probs ens_honest_t20.npz

    # re-report both instantly from saved probs (no GPU), any fixed weight + val weight:
    python -m autosearch.ensemble_honest --load-probs ens_honest_t40.npz \
           --weights 0.6 0.4 --weight-on-val 0.05

NOTE: weight-on-val needs the VAL softmax, which the FIRST honest run (before this feature)
did not cache — so re-run trial 40/20 once to populate ens_honest_t*.npz with val probs. The
honest-epoch numbers will reproduce exactly (the training RNG is unchanged); you additionally
get the fully-honest number and the free re-weighting.

Session E is the same trials in the same order across 2a_ee/2a_fb; this is ASSERTED per
subject (identical yte across members).
"""
from __future__ import annotations
import argparse, os, time
from pathlib import Path
import numpy as np
import optuna
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score

from . import datamod
from .engine import sr_augment
from .registry import get_entry

DB_DIR = Path("./results/autosearch")
PUBLISHED = {("eegencoder", "2a_ee"): 86.46}
_SUFFIX = {"honest": "", "peek": "_peek", "peek_aug": "_peek_aug",
           "honest_aug": "_honest_aug"}   # configs from search_honest_aug.py


def _load_cfg(model, dataset, kind, trial_num):
    """Fetch a member's config from its Optuna study. kind selects the DB
    (honest / peek / peek_aug); trial_num<0 uses the study's best trial.
    (Identical to ensemble_peek._load_cfg so both scripts read the same configs.)"""
    if kind not in _SUFFIX:
        raise SystemExit(f"--studies must be one of {list(_SUFFIX)}; got '{kind}'")
    # LOSO reuses the WITHIN-SUBJECT configs (studies were never re-searched cross-subject);
    # only the data changes. Normalize the loso data-key back to its base study dataset.
    study_ds = dataset.replace("_loso_ea", "").replace("_loso", "")
    name = f"{model}_{study_ds}{_SUFFIX[kind]}"
    storage = f"sqlite:///{DB_DIR}/optuna_{name}.db"
    study = optuna.load_study(study_name=name, storage=storage)
    if trial_num is not None and trial_num >= 0:
        cand = [t for t in study.trials if t.number == trial_num]
        if not cand:
            raise SystemExit(f"{name}: no trial #{trial_num}")
        cfg = cand[0].user_attrs.get("cfg")
        src = f"{name}#trial{trial_num}"
    else:
        cfg = study.best_trial.user_attrs.get("cfg")
        src = f"{name}#best(trial{study.best_trial.number})"
    if cfg is None:
        raise SystemExit(f"{src}: no stored cfg")
    return dict(cfg), src


def _train_member_honest(entry, dataset, subject, cfg, seed, epochs,
                         sam_rho=0.0, ckpt_out=None):
    """Honest-epoch train of one member; return
    (P_honest, V_honest, P_final, yte, yval, honest_bac).

    sam_rho > 0 swaps Adam for SAM(Adam) (Foret et al. 2021); rho is fixed by the
    caller and never tuned here. sam_rho == 0.0 (the default) leaves this function
    byte-identical to before, RNG stream included -- the SAM branch is never entered.

    ckpt_out, if given a dict, is filled IN PLACE with everything the checkpoint
    analysers (`loso_tta_bundle`, `loso_shot`) need for this subject:
    {"state", "Xte", "yte", "P_base", "nch", "ncl"}. `state` is captured at the
    best-VAL epoch -- the same epoch whose test softmax becomes P_honest -- so the
    saved model IS the honestly-selected one, and P_base == P_honest means the
    analysers' "baseline" anchor equals this member's honest single-model BAC.

    Trains on Xtr only (val held out). The training recipe (resample, S&R aug,
    label smoothing, Adam+weight_decay) is identical to ensemble_peek._train_member;
    the ONLY differences are (a) val is held out so we train on 232 not 288, and
    (b) the reported epoch is the best-VAL-BAC one, not the best-TEST one.

    P_honest = TEST softmax at the epoch of best VAL BAC (selection never sees test).
    V_honest = VAL  softmax at that SAME epoch (used to pick the ensemble weight on val).
    P_final  = test softmax at the last epoch (no selection at all).
    honest_bac = this member's own honest test BAC (P_honest argmax vs yte).

    Speedup vs the first version: the TEST softmax is computed ONLY when val improves
    (to capture P_honest) plus once at the last epoch (P_final). The val softmax is
    cheap and computed every epoch as the selection signal. Eval calls use no RNG
    (eval mode, no sampling), so the training RNG stream — hence every reported number —
    is byte-identical to computing test every epoch; only wasted test evals are removed.
    """
    import random, os
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed); os.environ["PYTHONHASHSEED"] = str(seed)

    cfg = dict(cfg); cfg["epochs"] = epochs
    dev = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    rs = cfg.get("resample_to", None)
    d = datamod.get_subject(dataset, subject, use_ea=bool(cfg.get("use_ea", False)),
                            val_strategy=cfg.get("val_strategy"))
    nc = d["n_classes"]

    def prep(X):
        t = torch.tensor(np.asarray(X), dtype=torch.float32)
        if rs and t.shape[-1] != rs:
            t = F.interpolate(t, size=rs, mode="linear", align_corners=False)
        return t

    Xtr = prep(d["Xtr"]); ytr = torch.tensor(d["ytr"]).long()
    Xval = prep(d["Xval"]); yval = torch.tensor(d["yval"]).long()
    Xte = prep(d["Xte"]); yte = torch.tensor(d["yte"]).long()

    model = entry["build"](cfg, n_chans=d["n_chans"], n_classes=nc,
                           n_samples=Xtr.shape[-1]).to(dev)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                           lr=cfg.get("lr", 1e-3), weight_decay=cfg.get("weight_decay", 0.0))
    sam_rho = float(sam_rho or 0.0)
    if sam_rho > 0:
        from .sam_opt import SAM, disable_bn_running, enable_bn_running
        sam = SAM(model.parameters(), opt, rho=sam_rho)
    else:
        sam = None
    bs = cfg.get("batch_size", 64)
    ls = cfg.get("label_smoothing", 0.0)
    use_aug = cfg.get("aug", False); aug_mult = cfg.get("aug_mult", 1.0)
    rng = np.random.default_rng(seed)

    @torch.no_grad()
    def softmax_on(X):
        model.eval()
        out = []
        for i in range(0, len(X), 256):
            out.append(torch.softmax(model(X[i:i+256].to(dev)), 1).cpu())
        return torch.cat(out, 0).numpy()

    best_val, P_honest, V_honest, P_final = -1.0, None, None, None
    try:
        for ep in range(epochs):
            if use_aug:
                xa, ya = sr_augment(Xtr.numpy(), ytr.numpy(), rng, multiplier=aug_mult)
                Xe = torch.cat([Xtr, torch.tensor(xa, dtype=torch.float32)], 0)
                ye = torch.cat([ytr, torch.tensor(ya).long()], 0)
            else:
                Xe, ye = Xtr, ytr
            perm = torch.randperm(len(Xe)); model.train()
            for i in range(0, len(Xe), bs):
                idx = perm[i:i+bs]
                if sam is None:
                    loss = F.cross_entropy(model(Xe[idx].to(dev)), ye[idx].to(dev),
                                           label_smoothing=ls)
                    opt.zero_grad(); loss.backward(); opt.step()
                else:
                    # canonical SAM ordering -- see autosearch/sam_opt.py
                    xb = Xe[idx].to(dev); yb = ye[idx].to(dev)
                    enable_bn_running(model)
                    loss = F.cross_entropy(model(xb), yb, label_smoothing=ls)
                    opt.zero_grad(); loss.backward(); sam.first_step()
                    disable_bn_running(model)      # don't double-update BN running stats
                    opt.zero_grad()
                    F.cross_entropy(model(xb), yb, label_smoothing=ls).backward()
                    sam.second_step()
                    enable_bn_running(model)
            Vsm = softmax_on(Xval)                       # cheap; selection signal (val only)
            v = balanced_accuracy_score(yval.numpy(), Vsm.argmax(1))
            if v > best_val:                             # honest selection — never sees test
                best_val = v
                P_honest = softmax_on(Xte)               # TEST eval only when val improves
                V_honest = Vsm
                if ckpt_out is not None:                 # snapshot the honestly-selected model
                    ckpt_out["state"] = {k: t.detach().cpu().clone()
                                         for k, t in model.state_dict().items()}
            if ep == epochs - 1:
                P_final = softmax_on(Xte)                # last-epoch test softmax, no selection
        honest_bac = balanced_accuracy_score(yte.numpy(), P_honest.argmax(1))
        if ckpt_out is not None:
            # Same blob fields loso_tent/loso_sam write, so loso_tta_bundle and
            # loso_shot consume within-subject checkpoints UNCHANGED. Xte is the
            # PREPPED (resampled) tensor the model actually sees.
            ckpt_out["Xte"] = Xte.detach().cpu().clone()
            ckpt_out["yte"] = yte.numpy()
            ckpt_out["P_base"] = P_honest
            ckpt_out["nch"] = d["n_chans"]
            ckpt_out["ncl"] = nc
        return P_honest, V_honest, P_final, yte.numpy(), yval.numpy(), honest_bac
    finally:
        import gc
        del model, opt; gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


CKPT_MODEL = "eegencoder"      # loso_tta_bundle/loso_shot hardcode get_entry("eegencoder")


def _ckpt_targets(save_ckpt, models, seeds):
    """Blob filename per (model, seed) for --save-ckpt. One model per blob, because the
    analysers rebuild a single architecture; one seed per blob, mirroring tent_ckpts*.pt."""
    if not save_ckpt:
        return {}
    base = save_ckpt[:-3] if save_ckpt.endswith(".pt") else save_ckpt
    return {(m, s): f"{base}_{m}_s{s}.pt"
            for m in models if m == CKPT_MODEL for s in seeds}


def train_all(models, datasets, cfgs, seeds, epochs, subjects=None, save_path=None, resume=True,
              sam_rho=0.0, save_ckpt=None):
    """Train every member on every subject once (honest-epoch); return a 'store' of
    seed-averaged per-member test softmax (honest-epoch and final) for fixed-weight combine.

    CHECKPOINT / RESUME (safe to interrupt): if save_path is given, the store is written to it
    after EVERY completed fold, so a Ctrl+C keeps all folds finished so far. On restart with the
    same save_path (and matching models/datasets) the completed folds are loaded and skipped, and
    training resumes where it stopped. A fold interrupted mid-training is simply re-done on resume
    (the checkpoint only ever contains fully-completed folds). Point --load-probs at the same file
    anytime to read the honest number over the folds completed so far.
    """
    import os
    entries = {m: get_entry(m) for m in models}
    for m in models:
        if entries[m]["kind"] != "torch":
            raise SystemExit(f"ensemble_honest supports torch models only; '{m}' is {entries[m]['kind']}")
    ids = datamod.subject_ids(datasets[0])
    if subjects:
        ids = [(s, sid) for (s, sid) in ids if s in subjects]
    store = {"models": list(models), "datasets": list(datasets),
             "order": [], "y": {}, "yval": {}, "honest": {}, "val": {}, "final": {}}
    done = set()
    if resume and save_path and os.path.exists(save_path):
        prev = load_probs(save_path)
        if prev["models"] == list(models) and prev["datasets"] == list(datasets):
            store = prev
            done = set(prev["order"])
            print(f"[resume] {len(done)} completed fold(s) in {save_path}: {prev['order']} — skipping these",
                  flush=True)
        else:
            print(f"[resume] {save_path} exists but models/datasets differ "
                  f"({prev['models']}/{prev['datasets']}); starting fresh", flush=True)
    ckpt_targets = _ckpt_targets(save_ckpt, models, seeds)
    if ckpt_targets and done:
        raise SystemExit(
            f"[abort] --save-ckpt cannot be combined with a resumed run: {len(done)} fold(s) "
            f"are already cached in {save_path} and would be SKIPPED, leaving the checkpoint "
            f"blob missing those subjects (the analysers would then silently report a mean "
            f"over fewer than 9). Use a fresh --save-probs name so every fold is retrained.")
    ckpt_blobs = {k: {} for k in ckpt_targets}          # (model, seed) -> {sid: fold dict}
    t0 = time.time()
    for s, sid in ids:
        if sid in done:
            print(f"  skip {sid} (already cached)", flush=True)
            continue
        store["order"].append(sid)
        store["honest"][sid] = {}; store["val"][sid] = {}; store["final"][sid] = {}
        yref = yvref = None
        for m, d in zip(models, datasets):
            hh, vv, fn = [], [], []
            for seed in seeds:
                ck = {} if (m, seed) in ckpt_targets else None
                Ph, Vh, Pf, yte, yval, _hb = _train_member_honest(
                    entries[m], d, s, cfgs[m], seed, epochs,
                    sam_rho=sam_rho, ckpt_out=ck)
                if ck is not None:
                    ckpt_blobs[(m, seed)][sid] = ck
                if yref is None:
                    yref, yvref = yte, yval
                else:
                    if not np.array_equal(yref, yte):
                        raise SystemExit(
                            f"subject {sid}: TEST-label order differs between members "
                            f"({models[0]} vs {m}) — datasets not aligned, aborting.")
                    if not np.array_equal(yvref, yval):
                        raise SystemExit(
                            f"subject {sid}: VAL-label order differs between members "
                            f"({models[0]} vs {m}) — val split not aligned, weight-on-val "
                            f"would be invalid, aborting.")
                hh.append(Ph); vv.append(Vh); fn.append(Pf)
            store["honest"][sid][m] = np.mean(hh, axis=0)   # seed-averaged
            store["val"][sid][m] = np.mean(vv, axis=0)
            store["final"][sid][m] = np.mean(fn, axis=0)
        store["y"][sid] = yref; store["yval"][sid] = yvref
        print(f"  trained {sid}  ({time.time()-t0:.0f}s elapsed)", flush=True)
        if save_path:
            save_probs(store, save_path)
            print(f"  [checkpoint] {len(store['order'])} fold(s) saved -> {save_path}", flush=True)
    for (m, seed), path in ckpt_targets.items():
        folds = ckpt_blobs[(m, seed)]
        if not folds:
            continue
        cfg_out = dict(cfgs[m]); cfg_out["epochs"] = epochs
        if sam_rho > 0:
            cfg_out["sam_rho"] = sam_rho
        torch.save({"cfg": cfg_out, "folds": folds}, path)
        print(f"[saved] {m} seed {seed}: {len(folds)} subject checkpoint(s) -> {path}", flush=True)
    return store


def member_honest(store):
    """Each member's own honest single-model BAC from its seed-averaged softmax."""
    out = {}
    for m in store["models"]:
        bacs = [balanced_accuracy_score(store["y"][sid], store["honest"][sid][m].argmax(1))
                for sid in store["order"]]
        out[m] = float(np.mean(bacs))
    return out


def combine(store, weights):
    """Apply a FIXED weighting to the cached per-member softmax; return metrics."""
    models = store["models"]
    w = np.array(weights, dtype=float); w = w / w.sum()
    per, h_bac, h_kap, f_bac = {}, [], [], []
    for sid in store["order"]:
        y = store["y"][sid]
        Ph = sum(w[i] * store["honest"][sid][m] for i, m in enumerate(models))
        Pf = sum(w[i] * store["final"][sid][m] for i, m in enumerate(models))
        bh = balanced_accuracy_score(y, Ph.argmax(1))
        per[sid] = {"honest": bh, "final": balanced_accuracy_score(y, Pf.argmax(1))}
        h_bac.append(bh); h_kap.append(cohen_kappa_score(y, Ph.argmax(1)))
        f_bac.append(per[sid]["final"])
    return {"mean_honest": float(np.mean(h_bac)), "mean_final": float(np.mean(f_bac)),
            "mean_kappa": float(np.mean(h_kap)), "per_subject": per, "weights": w.tolist()}


def select_weight_on_val(store, step):
    """FULLY-HONEST weight: pick ONE global ensemble weight on pooled VALIDATION BAC,
    then score session E once at that weight. Mirrors the peeked global sweep, but the
    selection signal is the val slice of session T — the test set is never consulted to
    choose the weight. Returns the chosen weight, its val BAC, the val-BAC-vs-weight grid,
    and the test metrics (from combine) at that weight.

    One global weight (not per-subject) matches the peeked sweep and avoids overfitting the
    ~56-trial per-subject val slice. Note the val slice is reused for BOTH the per-member
    epoch selection and this weight selection — a mild optimism, standard and worth a footnote.
    """
    models = store["models"]
    if len(models) != 2:
        raise SystemExit("--weight-on-val supports exactly 2 models.")
    if not store.get("val"):
        raise SystemExit("no val probabilities in the store — retrain (a loaded .npz saved "
                         "before this feature has no val probs).")
    grid, w0 = [], 0.0
    while w0 <= 1.0 + 1e-9:
        w = np.array([w0, 1.0 - w0])
        vb = [balanced_accuracy_score(
                  store["yval"][sid],
                  sum(w[i] * store["val"][sid][m] for i, m in enumerate(models)).argmax(1))
              for sid in store["order"]]
        grid.append((round(w0, 6), float(np.mean(vb))))
        w0 += step
    w0star = max(grid, key=lambda r: r[1])[0]            # argmax mean VAL BAC (ties -> lower w0)
    val_bac = dict(grid)[w0star]
    return {"w0": w0star, "val_bac": val_bac, "grid": grid,
            "test": combine(store, [w0star, 1.0 - w0star])}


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
    print(f"[saved] honest member probabilities (test + val) -> {path}")


def load_probs(path):
    z = np.load(path, allow_pickle=True)
    models = [str(x) for x in z["__models__"]]
    order = [str(x) for x in z["__order__"]]
    has_val = f"{order[0]}|{models[0]}|val" in z.files      # back-compat with pre-val caches
    store = {"models": models, "datasets": [str(x) for x in z["__datasets__"]],
             "order": order, "y": {}, "yval": {}, "honest": {}, "val": {}, "final": {}}
    for sid in order:
        store["y"][sid] = z[f"{sid}|y"]
        store["honest"][sid] = {m: z[f"{sid}|{m}|honest"] for m in models}
        store["final"][sid] = {m: z[f"{sid}|{m}|final"] for m in models}
        if has_val:
            store["yval"][sid] = z[f"{sid}|yval"]
            store["val"][sid] = {m: z[f"{sid}|{m}|val"] for m in models}
    note = "" if has_val else "  (no val probs — weight-on-val unavailable; retrain to enable)"
    print(f"[loaded] {len(order)} subjects, members {models} from {path}{note}")
    return store


def _report(store, res, tag):
    print(f"\n[{tag}]  weights={[round(x,3) for x in res['weights']]} (FIXED, not tuned on test)")
    print(f"  MEAN honest={res['mean_honest']*100:.2f}%  kappa={res['mean_kappa']:.4f}   "
          f"final={res['mean_final']*100:.2f}%")
    ref = PUBLISHED.get((store["models"][0], store["datasets"][0]))
    if ref is not None:
        d = res["mean_honest"]*100 - ref
        print(f"  reference: published peeked={ref:.2f}%  ->  honest is {abs(d):.2f} pts "
              f"{'above' if d > 0 else 'below'}")
    mh = member_honest(store)
    print("  per-member honest (single-model, seed-avg):",
          "  ".join(f"{m}={v*100:.2f}%" for m, v in mh.items()))
    print("  per-subject honest:",
          " ".join(f"{k}:{v['honest']*100:.1f}" for k, v in res["per_subject"].items()))


def _report_weight_on_val(store, sel, tag):
    m0, m1 = store["models"]
    w0, res = sel["w0"], sel["test"]
    print(f"\n[{tag}]  FULLY HONEST — weight chosen on VALIDATION: "
          f"w0({m0})={w0:.2f} / w1({m1})={1-w0:.2f}  (val BAC there={sel['val_bac']*100:.2f}%)")
    print(f"  test: honest={res['mean_honest']*100:.2f}%  kappa={res['mean_kappa']:.4f}   "
          f"final={res['mean_final']*100:.2f}%")
    ref = PUBLISHED.get((store["models"][0], store["datasets"][0]))
    if ref is not None:
        d = res["mean_honest"]*100 - ref
        print(f"  reference: published peeked={ref:.2f}%  ->  fully-honest is {abs(d):.2f} pts "
              f"{'above' if d > 0 else 'below'}")
    print("  per-subject honest:",
          " ".join(f"{k}:{v['honest']*100:.1f}" for k, v in res["per_subject"].items()))
    # Diagnostic only (NOT used for selection): the val-BAC-vs-weight curve, so you can see
    # whether val's chosen weight sits near the test optimum or not.
    print("  [diag] val BAC vs w0:",
          " ".join(f"{w:.2f}={v*100:.1f}" for w, v in sel["grid"]))


def _paired(name, lst, n, cast):
    if len(lst) == 1:
        return [cast(lst[0])] * n
    if len(lst) != n:
        raise SystemExit(f"--{name} needs 1 or {n} values, got {len(lst)}")
    return [cast(x) for x in lst]


def main():
    ap = argparse.ArgumentParser(
        description="Honest-epoch cross-dataset ensemble with the weight held FIXED.")
    ap.add_argument("--models", nargs="+", help="one or more registered torch models")
    ap.add_argument("--datasets", nargs="+", help="one dataset per model")
    ap.add_argument("--studies", nargs="+", default=["peek_aug"],
                    help="per model: honest | peek | peek_aug (1 value = same for all)")
    ap.add_argument("--trials", nargs="+", default=["-1"],
                    help="per model: trial number, or -1 for study best (1 value = all)")
    ap.add_argument("--weights", nargs="+", default=["1"],
                    help="per model softmax weight (auto-normalised), held FIXED — not tuned on test")
    ap.add_argument("--weight-on-val", type=float, default=None, metavar="STEP",
                    help="ALSO report the FULLY-honest number: pick one global weight on pooled "
                         "VAL BAC (grid step STEP, e.g. 0.05), then score test once. Needs val "
                         "probs (present after training or in a val-enabled .npz).")
    ap.add_argument("--seeds", type=int, nargs="*", default=[7, 11])
    ap.add_argument("--epochs", type=int, default=500)
    # speed overrides (applied to EVERY model's cfg). The stored configs were tuned for the
    # small within-subject set; cross-subject has ~17x the data, so batch_size=16 / aug_mult=3
    # are far too slow. These let you adapt the training schedule without hand-editing configs.
    ap.add_argument("--batch-size", type=int, default=None, help="override cfg batch_size for all models")
    ap.add_argument("--aug-mult", type=float, default=None, help="override cfg aug_mult (S&R amount); 0 disables aug")
    ap.add_argument("--lr", type=float, default=None, help="override cfg learning rate for all models")
    ap.add_argument("--subjects", type=int, nargs="*", default=None,
                    help="subset of subjects (default: all 9); use for a quick smoke test")
    ap.add_argument("--sam-rho", type=float, default=0.0, metavar="RHO",
                    help="train members with SAM(Adam) at this rho instead of plain Adam "
                         "(~2x train time). 0 = off (default, unchanged behaviour). Use the "
                         "SAME fixed rho as the LOSO arm (0.05) and do NOT tune it here — the "
                         "member configs are already peeked, so a tuned rho would add another "
                         "selection knob to an already-compromised path.")
    ap.add_argument("--save-ckpt", default=None, metavar="PREFIX",
                    help=f"also dump per-subject model checkpoints in the loso blob format, as "
                         f"PREFIX_{CKPT_MODEL}_s<seed>.pt (one blob per seed). Only the "
                         f"'{CKPT_MODEL}' member is saved — loso_tta_bundle/loso_shot hardcode "
                         f"that architecture. The blobs feed those analysers UNCHANGED, with "
                         f"leave-one-fold-out becoming leave-one-SUBJECT-out. Refuses to "
                         f"overwrite; incompatible with a resumed run.")
    ap.add_argument("--save-probs", default=None, help="cache trained member softmax to this .npz")
    ap.add_argument("--load-probs", default=None, help="skip training; load cached softmax and combine")
    args = ap.parse_args()

    # ---- obtain the store (train, or load cached probabilities) ----
    if args.load_probs:
        store = load_probs(args.load_probs)
    else:
        if not args.models or not args.datasets:
            raise SystemExit("--models and --datasets are required unless --load-probs is given")
        n = len(args.models)
        if len(args.datasets) != n:
            raise SystemExit(f"--datasets needs {n} values (one per model)")
        studies = _paired("studies", args.studies, n, str)
        trials = _paired("trials", args.trials, n, int)
        cfgs, srcs = {}, {}
        for m, d, k, tn in zip(args.models, args.datasets, studies, trials):
            cfgs[m], srcs[m] = _load_cfg(m, d, k, tn)
            if args.batch_size is not None: cfgs[m]["batch_size"] = args.batch_size
            if args.aug_mult is not None:   cfgs[m]["aug_mult"] = args.aug_mult; cfgs[m]["aug"] = args.aug_mult > 0
            if args.lr is not None:         cfgs[m]["lr"] = args.lr
        # --save-ckpt: refuse to overwrite, at PARSE time (before any training).
        if args.save_ckpt:
            targets = _ckpt_targets(args.save_ckpt, args.models, args.seeds)
            if not targets:
                raise SystemExit(
                    f"[abort] --save-ckpt needs '{CKPT_MODEL}' among --models "
                    f"(got {args.models}); the checkpoint analysers rebuild that "
                    f"architecture only.")
            clash = [p for p in targets.values() if os.path.exists(p)]
            if clash:
                raise SystemExit(f"[abort] these checkpoint file(s) exist: {clash} "
                                 f"-- pass a fresh --save-ckpt prefix.")
            print(f"[ensemble_honest] --save-ckpt -> {list(targets.values())}")
        ov = [f"{k}={v}" for k, v in (("batch_size",args.batch_size),("aug_mult",args.aug_mult),("lr",args.lr)) if v is not None]
        if args.sam_rho > 0:
            ov.append(f"SAM rho={args.sam_rho} (~2x train time)")
        print("[ensemble_honest] members (honest-epoch selection, weight FIXED):"
              + (f"   [overrides: {', '.join(ov)}]" if ov else ""))
        for m, dd in zip(args.models, args.datasets):
            print(f"   {m:12s} dataset={dd:6s}  cfg={srcs[m]}  "
                  f"(batch={cfgs[m].get('batch_size',64)}, aug_mult={cfgs[m].get('aug_mult',1.0)}, epochs={args.epochs})")
        store = train_all(args.models, args.datasets, cfgs, args.seeds, args.epochs, args.subjects,
                          save_path=args.save_probs,
                          sam_rho=args.sam_rho, save_ckpt=args.save_ckpt)
        if args.save_probs:
            save_probs(store, args.save_probs)   # final write (redundant with per-fold checkpoint)

    # ---- fixed-weight combine (honest-epoch; cheap, no training) ----
    weights = _paired("weights", args.weights, len(store["models"]), float)
    tag = "ens_honest(" + "+".join(f"{m}:{d}" for m, d in zip(store["models"], store["datasets"])) + ")"
    _report(store, combine(store, weights), tag)

    # ---- fully-honest: also pick the weight on validation ----
    if args.weight_on_val is not None:
        _report_weight_on_val(store, select_weight_on_val(store, args.weight_on_val), tag)


if __name__ == "__main__":
    main()
