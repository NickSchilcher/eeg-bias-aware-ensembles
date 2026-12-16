"""Compare a smoke-test run of loso_shot on a stripped checkpoint with the published cache.

    python -m autosearch.loso_shot --load-ckpt checkpoints\\tent_ckpts.pt --subjects 2 5 --steps 0 3 --save-probs outputs\\smoke_shot.npz
    python scripts\\check_smoke.py

Expected: labels and baseline identical; AdaBN and T3A identical (or within GPU rounding);
SHOT close but not identical, because SHOT adaptation is not seeded (~0.6 BAC run-to-run on average).
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.common import bac  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--new", default="outputs/smoke_shot.npz")
ap.add_argument("--ref", default="caches/ens_shot_steps.npz")
a = ap.parse_args()
new, ref = np.load(a.new, allow_pickle=True), np.load(a.ref, allow_pickle=True)
subs = sorted({k.split("|")[0] for k in new.files if k.endswith("|y")})
ok = True
print(f"{'subject':8}{'key':10}{'new BAC':>9}{'ref BAC':>9}{'max|dp|':>10}  verdict")
for s in subs:
    if not np.array_equal(new[f"{s}|y"], ref[f"{s}|y"]):
        print(f"{s}: LABELS DIFFER"); ok = False; continue
    y = ref[f"{s}|y"]
    for k in ["baseline", "adabn", "t3a"] + sorted({k.split('|', 1)[1] for k in new.files if k.startswith(f"{s}|shot|")}):
        if f"{s}|{k}" not in ref.files: continue
        pn, pr = new[f"{s}|{k}"], ref[f"{s}|{k}"]
        bn, br, d = bac(y, pn), bac(y, pr), float(np.abs(pn - pr).max())
        if k.startswith("shot"):
            v = "ok (SHOT is unseeded)" if abs(bn - br) <= 3 else "CHECK: large SHOT gap"
        else:
            v = "ok" if abs(bn - br) < 1e-9 and d < 1e-3 else "DIFFERS"
        ok &= v.startswith("ok")
        print(f"{s:8}{k:10}{bn:9.2f}{br:9.2f}{d:10.2e}  {v}")
print("\nSMOKE TEST PASSED" if ok else "\nSMOKE TEST: something differs; send me this output")
