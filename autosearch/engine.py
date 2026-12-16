"""
Training/eval engine. Two kinds of model:
  - 'sklearn' : object with fit(X,y)/predict(X)/predict_proba(X), X is (N,C,T) numpy.
  - 'torch'   : nn.Module, forward (B,C,T)->logits, trained with val-based selection.

Model/hyperparameter selection is ALWAYS on the validation set. Test is touched
once, for reporting. torch imports are lazy so the sklearn path runs without it.
"""
from __future__ import annotations
import numpy as np
from . import metrics


def sr_augment(X, y, rng, n_segments=8, multiplier=1.0):
    """Segmentation & Reconstruction: synthetic trials from recombined same-class segments."""
    if multiplier <= 0:
        return X[:0], y[:0]
    N, C, T = X.shape
    bounds = np.linspace(0, T, n_segments + 1).astype(int)
    classes = np.unique(y)
    pools = {c: np.where(y == c)[0] for c in classes}
    n_new = int(round(N * multiplier))
    Xn = np.empty((n_new, C, T), dtype=X.dtype)
    yn = np.empty((n_new,), dtype=y.dtype)
    for i in range(n_new):
        c = classes[i % len(classes)]
        for s in range(n_segments):
            src = pools[c][rng.integers(0, len(pools[c]))]
            Xn[i, :, bounds[s]:bounds[s+1]] = X[src, :, bounds[s]:bounds[s+1]]
        yn[i] = c
    return Xn, yn


# ----------------------------- sklearn ------------------------------------- #
def _eval_sklearn(model, X, y, n_classes):
    pred = model.predict(X)
    score = None
    if hasattr(model, "predict_proba"):
        try:
            score = model.predict_proba(X)
        except Exception:
            score = None
    return metrics.compute(y, pred, score, n_classes)


def run_sklearn(build, cfg, data, n_classes, fit_on_trainval=False):
    model = build(cfg)
    if fit_on_trainval:
        X = np.concatenate([data["Xtr"], data["Xval"]], 0)
        y = np.concatenate([data["ytr"], data["yval"]], 0)
        model.fit(X, y)
    else:
        model.fit(data["Xtr"], data["ytr"])
    val = _eval_sklearn(model, data["Xval"], data["yval"], n_classes)
    test = _eval_sklearn(model, data["Xte"], data["yte"], n_classes)
    return val, test


# ------------------------------- torch ------------------------------------- #
def run_torch(build, cfg, data, n_classes, seed=7, fit_on_trainval=False, return_proba=False):
    import torch
    import torch.nn.functional as F

    def seed_all(s):
        import random, os
        random.seed(s); np.random.seed(s); torch.manual_seed(s)
        torch.cuda.manual_seed_all(s); os.environ["PYTHONHASHSEED"] = str(s)
    seed_all(seed)

    dev = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    rs = cfg.get("resample_to", None)

    def prep(X):
        t = torch.tensor(np.asarray(X), dtype=torch.float32)
        if rs and t.shape[-1] != rs:
            t = F.interpolate(t, size=rs, mode="linear", align_corners=False)
        return t

    Xtr, ytr = prep(data["Xtr"]), torch.tensor(data["ytr"]).long()
    Xval, yval = prep(data["Xval"]), torch.tensor(data["yval"]).long()
    Xte, yte = prep(data["Xte"]), torch.tensor(data["yte"]).long()
    if fit_on_trainval:
        Xtr = torch.cat([Xtr, Xval], 0); ytr = torch.cat([ytr, yval], 0)

    model = build(cfg, n_chans=data["n_chans"], n_classes=n_classes,
                  n_samples=Xtr.shape[-1]).to(dev)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=cfg.get("lr", 1e-3),
                           weight_decay=cfg.get("weight_decay", 0.0))
    # SAM (Foret et al. 2021) -- OFF unless cfg["sam_rho"] > 0, in which case Adam
    # becomes the base optimizer of a two-step SAM update (~2x train time).
    # sam_rho == 0.0 (the default) leaves the path below byte-identical to before.
    sam_rho = float(cfg.get("sam_rho", 0.0) or 0.0)
    if sam_rho > 0:
        from .sam_opt import SAM, disable_bn_running, enable_bn_running
        sam = SAM(model.parameters(), opt, rho=sam_rho)
    else:
        sam = None
    bs = cfg.get("batch_size", 64)
    epochs = cfg.get("epochs", 300)
    label_smoothing = cfg.get("label_smoothing", 0.0)
    use_aug = cfg.get("aug", False)          # Segmentation & Reconstruction toggle
    aug_mult = cfg.get("aug_mult", 1.0)
    rng = np.random.default_rng(seed)

    @torch.no_grad()
    def evaluate(X, y):
        model.eval()
        logits = []
        for i in range(0, len(X), 256):
            logits.append(model(X[i:i+256].to(dev)).cpu())
        logits = torch.cat(logits, 0)
        score = torch.softmax(logits, 1).numpy()
        pred = logits.argmax(1).numpy()
        return metrics.compute(y.numpy(), pred, score, n_classes), score

    best_val, best_test, best_obj, best_proba = None, None, -1.0, None
    for ep in range(epochs):
        if use_aug:
            xa, ya = sr_augment(Xtr.numpy(), ytr.numpy(), rng, multiplier=aug_mult)
            Xe = torch.cat([Xtr, torch.tensor(xa, dtype=torch.float32)], 0)
            ye = torch.cat([ytr, torch.tensor(ya).long()], 0)
        else:
            Xe, ye = Xtr, ytr
        perm = torch.randperm(len(Xe))
        model.train()
        for i in range(0, len(Xe), bs):
            idx = perm[i:i+bs]
            xb = Xe[idx].to(dev); yb = ye[idx].to(dev)
            if sam is None:
                loss = F.cross_entropy(model(xb), yb, label_smoothing=label_smoothing)
                opt.zero_grad(); loss.backward(); opt.step()
            else:
                # canonical SAM ordering -- see autosearch/sam_opt.py
                enable_bn_running(model)
                loss = F.cross_entropy(model(xb), yb, label_smoothing=label_smoothing)
                opt.zero_grad(); loss.backward(); sam.first_step()
                disable_bn_running(model)          # don't double-update BN running stats
                opt.zero_grad()
                F.cross_entropy(model(xb), yb, label_smoothing=label_smoothing).backward()
                sam.second_step()
                enable_bn_running(model)
        vm, _ = evaluate(Xval, yval)
        if vm["balanced_accuracy"] > best_obj:
            best_obj = vm["balanced_accuracy"]
            best_val = vm
            best_test, best_proba = evaluate(Xte, yte)
    if return_proba:
        return best_val, best_test, best_proba
    return best_val, best_test
