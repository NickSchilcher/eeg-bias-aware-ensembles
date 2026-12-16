"""Recompute the paper's results tables from the saved probability caches (numpy only).

    python -m analysis.reproduce_tables              # print every table
    python -m analysis.reproduce_tables --table 6    # one table
    python -m analysis.reproduce_tables --check      # compare with the values printed in the paper

Covered here: Tables 3, 5, 6, 7, 8, 9 and the AaD comparison of Section 4.9. Table 4 (combiners and
stacking) needs scikit-learn/CatBoost: see README ("Table 4").
"""
import argparse, itertools
import numpy as np
from .common import load, bac, lofo, paired_se, SUBJECTS as S

ERM_S7, ERM_S11 = "tent_ckpts", "tent_ckpts_s11"
SAM_S7, SAM_S11 = "tent_ckpts_sam", "tent_ckpts_sam_s11"
STEP_CACHES = {ERM_S7: "ens_shot_steps.npz", ERM_S11: "ens_shot_steps_s11.npz",
               SAM_S7: "ens_shot_sam_steps.npz", SAM_S11: "ens_shot_sam_s11.npz"}
LR_GRID = [(l, b) for l in ("3e-4", "1e-3", "3e-3") for b in ("0", "0.3", "0.6")] + \
          [(l, "0") for l in ("6e-3", "1e-2", "2e-2")]          # second part added after the first grid hit its edge
SHORT_STEPS = (0, 3, 5, 10)


def mean_bac(zs, key):
    """Per-subject BAC of the probability average over caches `zs` for `key`."""
    return [bac(zs[0][f"{s}|y"], sum(z[f"{s}|{key}"] for z in zs) / len(zs)) for s in S]


def two_model(z, kind, w, y="y"):
    return [bac(z[f"{s}|{y}"], w * z[f"{s}|eegencoder|{kind}"] + (1 - w) * z[f"{s}|fbcnet|{kind}"]) for s in S]


# ---------------------------------------------------------------- Table 3
def table3():
    P, H = load("ens_probs.npz"), load("ens_honest_t40.npz")
    ws = np.round(np.arange(0, 1.0001, 0.05), 2)
    val = {w: np.mean(two_model(H, "val", w, "yval")) for w in ws}
    w_val = min(w for w in ws if np.isclose(val[w], max(val.values())))     # tie (0.75, 0.80) -> smaller
    rows = [("Fully peeked", two_model(P, "peek", .6)),
            ("Final epoch instead of best-test epoch", two_model(P, "final", .6)),
            ("Validation split withheld", two_model(H, "final", .6)),
            ("Epoch chosen on validation", two_model(H, "honest", .6)),
            (f"Weight chosen on validation (w = {w_val:.2f})", two_model(H, "honest", w_val)),
            ("No validation split, equal weight (reference)", two_model(P, "final", .5))]
    out = {}
    print("Table 3  decomposition of the two-model peeking gap (within subject, session E)")
    for i, (name, v) in enumerate(rows):
        d = "" if i in (0, 5) else "  Δ %+.2f ± %.2f" % paired_se(v, rows[i - 1][1])
        print(f"  {name:<50s} {np.mean(v):6.2f}{d}"); out[name.split(" (w")[0]] = np.mean(v)
    print(f"  (validation BAC at the chosen weight: {max(val.values()):.2f}; ties: "
          f"{[float(w) for w in ws if np.isclose(val[w], max(val.values()))]})")
    # selection inflation = epoch peek (row 1 - row 2) + weight peek (row 4 - row 5)
    out["selection inflation"] = (np.mean(rows[0][1]) - np.mean(rows[1][1])) + (np.mean(rows[3][1]) - np.mean(rows[4][1]))
    print(f"  selection inflation (epoch + weight peeks): {out['selection inflation']:.2f}")
    return out


# ---------------------------------------------------------------- Table 5
def table5():
    Z = load("ens_loso_ea_fast.npz")
    ws = np.round(np.arange(0, 1.0001, 0.05), 2)
    val = {w: np.mean(two_model(Z, "val", w, "yval")) for w in ws}
    w_val = max(ws, key=lambda w: (val[w], w))
    test = {w: np.mean(two_model(Z, "honest", w)) for w in ws}
    out = {"EEGEncoder alone": test[1.0], "FBCNet alone": test[0.0], "fixed 0.6/0.4": test[0.6],
           f"weight on validation (w = {w_val:.2f})": test[w_val], "peeked-optimal weight": max(test.values())}
    print("Table 5  subject-independent two-model ensemble (LOSO, EA on, held-out selection)")
    for k, v in out.items(): print(f"  {k:<40s} {v:6.2f}")
    return out


# ---------------------------------------------------------------- Table 6
def table6():
    out = {}
    for f, lab in (("ens_loso8_noea_final.npz", "strict-inductive"), ("ens_loso8_ea_final.npz", "+ EA")):
        z = load(f)
        for kind in ("final", "honest"):
            out[f"{lab} ({kind})"] = np.mean([bac(z[f"{s}|y"], z[f"{s}|eegencoder|{kind}"]) for s in S])
    erm = [load(STEP_CACHES[ERM_S7]), load(STEP_CACHES[ERM_S11])]
    sam = [load(STEP_CACHES[SAM_S7]), load(STEP_CACHES[SAM_S11])]
    steps = [int(x) for x in erm[0]["__steps__"]]
    out["baseline (seed-avg)"] = np.mean(mean_bac(erm, "baseline"))
    out["+ AdaBN (seed-avg)"] = np.mean(mean_bac(erm, "adabn"))
    out["+ T3A (seed-avg)"] = np.mean(mean_bac(erm, "t3a"))
    out["+ SHOT, steps LOFO (2 ERM models)"] = lofo({t: mean_bac(erm, f"shot|{t}") for t in steps})[0]
    out["+ SHOT, 4 models, fixed rule"] = lofo({t: mean_bac(erm + sam, f"shot|{t}") for t in steps})[0]
    out["SHOT + T3A composed (2 ERM models)"] = lofo({t: mean_bac(erm, f"shot_t3a|{t}") for t in steps})[0]
    out["SAM backbone after SHOT (2 SAM models)"] = lofo({t: mean_bac(sam, f"shot|{t}") for t in steps})[0]
    for n, cks in (("2 models", [ERM_S7, ERM_S11]), ("4 models", [ERM_S7, ERM_S11, SAM_S7, SAM_S11])):
        g = shot_grid(cks)
        out[f"+ SHOT, lr and β also LOFO, {n}"] = lofo(g)[0]
        if n == "4 models":
            out["peeked best of the tuning grid, 4 models"] = max(np.mean(v) for v in g.values())
            out["4 models, first grid only (before extension)"] = lofo({k: v for k, v in g.items() if k[0] in ("3e-4", "1e-3", "3e-3")})[0]
    z7 = erm[0]; o = ["A02", "A05", "A06"]
    out["outliers A02/A05/A06 baseline, seed 7"] = np.mean([bac(z7[f"{s}|y"], z7[f"{s}|baseline"]) for s in o])
    out["outliers A02/A05/A06 AdaBN, seed 7"] = np.mean([bac(z7[f"{s}|y"], z7[f"{s}|adabn"]) for s in o])
    print("Table 6  cross-subject ladder (LOSO, mean BAC over 9 held-out subjects)")
    for k, v in out.items(): print(f"  {k:<50s} {v:6.2f}")
    return out


def shot_grid(cks, grid=LR_GRID):
    g = {}
    for l, b in grid:
        zs = [load(f"ens_shot_hp_{c}_lr{l}_b{b}.npz") for c in cks]
        for t in SHORT_STEPS: g[(l, b, t)] = mean_bac(zs, f"shot|{t}")
    return g


# ---------------------------------------------------------------- Table 7
def table7():
    cks = [ERM_S7, ERM_S11, SAM_S7, SAM_S11]
    zs = {c: load(STEP_CACHES[c]) for c in cks}
    steps = [int(x) for x in zs[ERM_S7]["__steps__"]]
    cand = {(comb, t): mean_bac([zs[c] for c in comb], f"shot|{t}")
            for r in range(1, 5) for comb in itertools.combinations(cks, r) for t in steps}
    peek_key = max(cand, key=lambda k: np.mean(cand[k]))
    out = {"peeked best of %d candidates" % len(cand): np.mean(cand[peek_key]),
           "fixed rule (average all four)": lofo({t: mean_bac(list(zs.values()), f"shot|{t}") for t in steps})[0],
           "combination and steps LOFO": lofo(cand)[0]}
    out["combination-selection inflation"] = out["peeked best of %d candidates" % len(cand)] - out["combination and steps LOFO"]
    print("Table 7  ensemble search over 4 source models (15 combinations x %d SHOT step settings)" % len(steps))
    for k, v in out.items(): print(f"  {k:<40s} {v:6.2f}")
    print(f"  (peeked pick: {peek_key[0]} at step {peek_key[1]})")
    return out


# ---------------------------------------------------------------- Table 8 + AaD
MODELS = {"ERM s7": [ERM_S7], "ERM s11": [ERM_S11], "SAM s7": [SAM_S7], "SAM s11": [SAM_S11],
          "ERM 2 seeds": [ERM_S7, ERM_S11], "All 4": [ERM_S7, ERM_S11, SAM_S7, SAM_S11]}


def table8():
    out = {}
    lrs = ("3e-4", "1e-3", "3e-3", "6e-3", "1e-2", "2e-2")
    print("Table 8  SHOT, β = 0: best of 3/5/10 epochs by learning rate (descriptive), default and tuned (LOFO)")
    print("  %-12s" % "" + "".join(f"{l:>7s}" for l in lrs) + "  default    tuned   AaD(LOFO)")
    for name, cks in MODELS.items():
        g = shot_grid(cks)
        row = [max(np.mean(g[(l, "0", t)]) for t in (3, 5, 10)) for l in lrs]
        dflt = lofo({k: v for k, v in g.items() if k[:2] == ("1e-3", "0.3")})[0]
        tuned = lofo(g)[0]
        a = {}
        for l in ("1e-3", "3e-3"):
            zs = [load(f"ens_aad_{c}_lr{l}.npz") for c in cks]
            for t in SHORT_STEPS: a[(l, t)] = mean_bac(zs, f"aad|{t}")
        aad = lofo(a)[0]
        print("  %-12s" % name + "".join(f"{v:7.1f}" for v in row) + f"  {dflt:7.2f}  {tuned:7.2f}  {aad:7.2f}")
        out[f"{name} default"], out[f"{name} tuned"], out[f"{name} AaD"] = dflt, tuned, aad
    return out


# ---------------------------------------------------------------- Table 9
def table9():
    out = {}
    print("Table 9  label-free adaptation across a session shift (within) and a subject shift (across), seed 7, one model")
    for lab, f in (("Within ERM", "ws_shot_erm_s7.npz"), ("Within SAM", "ws_shot_sam_s7.npz"),
                   ("Across ERM", "ens_shot_steps.npz"), ("Across SAM", "ens_shot_sam_steps.npz")):
        z = load(f); steps = [int(x) for x in z["__steps__"]]
        r = {k: np.mean(mean_bac([z], k)) for k in ("baseline", "adabn", "t3a")}
        r["shot"] = lofo({t: mean_bac([z], f"shot|{t}") for t in steps})[0]
        r["SHOT gain beyond AdaBN"] = r["shot"] - r["adabn"]
        print(f"  {lab:<11s} none {r['baseline']:6.2f}  AdaBN {r['adabn']:6.2f}  T3A {r['t3a']:6.2f}  "
              f"SHOT {r['shot']:6.2f}  (SHOT - AdaBN {r['SHOT gain beyond AdaBN']:+.2f})")
        for k, v in r.items(): out[f"{lab} {k}"] = v
    return out


TABLES = {"3": table3, "5": table5, "6": table6, "7": table7, "8": table8, "9": table9}

# Values as printed in the paper (v25). --check compares the recomputed value, rounded to the
# paper's precision, with these.
PAPER = {
    "3": {"Fully peeked": 88.12, "Final epoch instead of best-test epoch": 85.34, "Validation split withheld": 82.72,
          "Epoch chosen on validation": 83.37, "Weight chosen on validation": 82.48,
          "No validation split, equal weight (reference)": 84.53, "selection inflation": 3.67},
    "5": {"EEGEncoder alone": 66.6, "FBCNet alone": 45.1, "fixed 0.6/0.4": 64.4, "peeked-optimal weight": 66.7},
    "6": {"strict-inductive (final)": 64.0, "strict-inductive (honest)": 64.5, "+ EA (final)": 67.7, "+ EA (honest)": 68.9,
          "baseline (seed-avg)": 69.06, "+ AdaBN (seed-avg)": 71.68, "+ T3A (seed-avg)": 72.80,
          "+ SHOT, steps LOFO (2 ERM models)": 76.93, "+ SHOT, 4 models, fixed rule": 77.39,
          "+ SHOT, lr and β also LOFO, 2 models": 78.55, "+ SHOT, lr and β also LOFO, 4 models": 80.52,
          "SHOT + T3A composed (2 ERM models)": 75.73, "SAM backbone after SHOT (2 SAM models)": 76.97,
          "peeked best of the tuning grid, 4 models": 81.29, "4 models, first grid only (before extension)": 79.17,
          "outliers A02/A05/A06 baseline, seed 7": 55.2, "outliers A02/A05/A06 AdaBN, seed 7": 59.1},
    "7": {"peeked best of 120 candidates": 78.51, "fixed rule (average all four)": 77.39,
          "combination and steps LOFO": 76.70, "combination-selection inflation": 1.81},
    "8": {"ERM s7 default": 75.89, "ERM s7 tuned": 77.39, "ERM s11 default": 74.81, "ERM s11 tuned": 77.35,
          "SAM s7 default": 75.89, "SAM s7 tuned": 77.16, "SAM s11 default": 76.97, "SAM s11 tuned": 79.94,
          "ERM 2 seeds default": 77.16, "ERM 2 seeds tuned": 78.55, "All 4 default": 77.66, "All 4 tuned": 80.52,
          "ERM s7 AaD": 76.08, "ERM s11 AaD": 76.27, "SAM s7 AaD": 74.73, "SAM s11 AaD": 76.62,
          "ERM 2 seeds AaD": 77.62, "All 4 AaD": 77.97},
    "9": {"Within ERM baseline": 79.36, "Within ERM adabn": 81.37, "Within ERM t3a": 81.44, "Within ERM shot": 83.33,
          "Within SAM baseline": 80.29, "Within SAM adabn": 82.29, "Within SAM t3a": 82.14, "Within SAM shot": 83.41,
          "Across ERM baseline": 68.56, "Across ERM adabn": 71.41, "Across ERM t3a": 72.61, "Across ERM shot": 76.39,
          "Across SAM baseline": 69.91, "Across SAM adabn": 70.91, "Across SAM t3a": 72.22, "Across SAM shot": 75.85,
          "Within ERM SHOT gain beyond AdaBN": 1.97, "Within SAM SHOT gain beyond AdaBN": 1.12,
          "Across ERM SHOT gain beyond AdaBN": 4.98, "Across SAM SHOT gain beyond AdaBN": 4.94},
}


def check(results):
    bad = 0
    for t, exp in PAPER.items():
        got = results[t]
        for k, v in exp.items():
            if k not in got: print(f"  [missing] Table {t}: {k}"); bad += 1; continue
            nd = len(str(v).split(".")[1]) if "." in str(v) else 0
            ok = round(got[k] + 1e-9, nd) == v
            bad += not ok
            print(f"  [{'ok' if ok else 'DIFF'}] Table {t}: {k:<50s} paper {v:<7} recomputed {got[k]:.4f}")
    print(f"\n{'ALL MATCH' if not bad else f'{bad} value(s) differ'}")
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", choices=sorted(TABLES))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    res = {}
    for t in ([a.table] if a.table else TABLES):
        res[t] = TABLES[t](); print()
    if a.check:
        raise SystemExit(1 if check({t: res[t] for t in res if t in PAPER} | {t: {} for t in PAPER if t not in res}) else 0)
