"""
Bandpassed variant of the EEGEncoder-style BCIC-IV-2a prep  ->  dataset key '2a_ee_bp'.

IDENTICAL to prepare_eegencoder.py in every respect EXCEPT one: a 4-40 Hz zero-phase
Butterworth bandpass is applied to each trial BEFORE standardization.

Rationale (see RESEARCH_next_models.md): the original 2a_ee prep applies no bandpass at
all (native 0.5-100 Hz + 50 Hz notch). Motor imagery is a mu (8-13 Hz) / beta (13-30 Hz)
phenomenon, and every strong protocol-matched result in the literature (FBCNet 76.2%,
FBMSNet 79.2%, filter-bank tangent space 77.3%) band-limits the signal. This is the
cheap A/B that tests whether broadband input is costing us accuracy.

Writes to data_bp/ -- it does NOT touch data_final/ (the original 2a_ee data).

Steps per subject (unchanged from the original except the marked line):
  - train = A0{s}T.mat, test = A0{s}E.mat
  - keep first 22 channels (drop 3 EOG)
  - per trial: 7 s window (1750 samples) from the trial-start marker
  - *** NEW: 4-40 Hz order-4 Butterworth, filtfilt (zero phase), applied per trial ***
  - crop 1.5-6.0 s -> [375:1500] = 1125 samples
  - labels - 1 -> {0,1,2,3}; all trials kept (no artifact rejection)
  - per-channel StandardScaler FIT ON TRAIN ONLY, applied to train + test

Output: data_bp/A0{s}.npz with X_train (N,1,22,1125), y_train, X_test, y_test.
"""
import os
import numpy as np
import scipy.io as sio
import scipy.signal as sg
from sklearn.preprocessing import StandardScaler

# --- paths (edit if the repo moves) ----------------------------------------- #
_HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("BCIC2A_RAW", os.path.join(_HERE, "raw") + os.sep)
OUT = os.environ.get("BP_OUT", os.path.join(_HERE, "prepared", "data_bp") + os.sep)
os.makedirs(OUT, exist_ok=True)

FS = 250
WIN = 7 * FS                        # 1750
T1, T2 = int(1.5 * FS), int(6 * FS)  # 375, 1500 -> 1125 samples
N_CH = 22

# --- the one substantive change -------------------------------------------- #
BP_LO, BP_HI, BP_ORDER = 4.0, 40.0, 4
_B, _A = sg.butter(BP_ORDER, [BP_LO / (FS / 2), BP_HI / (FS / 2)], btype="band")


def bandpass(x):
    """Zero-phase 4-40 Hz bandpass along the time axis. x: (..., T)."""
    return sg.filtfilt(_B, _A, x, axis=-1)


def load_subject_file(path, all_trials=True):
    a = sio.loadmat(path)
    a_data = a["data"]
    n_tests = 6 * 48
    X = np.zeros((n_tests, N_CH, WIN), dtype=np.float64)
    yv = np.zeros(n_tests, dtype=np.int64)
    k = 0
    nan_trials = 0
    for ii in range(a_data.size):
        run = a_data[0, ii][0, 0]
        a_X, a_trial, a_y, a_art = run[0], run[1].ravel(), run[2].ravel(), run[5].ravel()
        # runs without labels (e.g. the calibration runs) carry no trials we can use
        if a_y.size == 0 or a_trial.size == 0:
            continue
        for tr in range(a_trial.size):
            if (not all_trials) and int(a_art[tr]) != 0:
                continue
            start = int(a_trial[tr])
            seg = a_X[start:start + WIN, :N_CH].T      # (22, 1750)
            if seg.shape[-1] < WIN:                    # guard: truncated final trial
                continue
            if np.isnan(seg).any():
                nan_trials += 1
                seg = np.nan_to_num(seg)
            X[k] = seg
            yv[k] = int(a_y[tr])
            k += 1
    X = X[:k]
    # bandpass on the FULL 7 s window, then crop -> avoids filter edge artifacts
    # bleeding into the 1.5-6.0 s region of interest.
    X = bandpass(X)
    X = X[:, :, T1:T2]                                 # (k, 22, 1125)
    yv = (yv[:k] - 1).astype(int)
    return np.ascontiguousarray(X), yv, k, nan_trials


def standardize(Xtr, Xte):
    """Per-channel scaler fit on TRAIN only, applied to both (as in the original)."""
    Xtr = Xtr.reshape(Xtr.shape[0], 1, N_CH, -1)
    Xte = Xte.reshape(Xte.shape[0], 1, N_CH, -1)
    for j in range(N_CH):
        sc = StandardScaler()
        sc.fit(Xtr[:, 0, j, :])
        Xtr[:, 0, j, :] = sc.transform(Xtr[:, 0, j, :])
        Xte[:, 0, j, :] = sc.transform(Xte[:, 0, j, :])
    return Xtr, Xte


def _already_done(path):
    """True if `path` exists and is a complete, loadable npz with the right shapes.

    Makes the script resumable: a killed run leaves a truncated npz behind, which
    this detects (BadZipFile) and reports as not-done so it gets rewritten.
    """
    if not os.path.exists(path):
        return False
    try:
        d = np.load(path)
        return (d["X_train"].shape[1:] == (1, N_CH, T2 - T1)
                and d["X_test"].shape[1:] == (1, N_CH, T2 - T1))
    except Exception:
        os.remove(path)
        return False


def main():
    print(f"bandpass {BP_LO}-{BP_HI} Hz (order {BP_ORDER}, filtfilt)  ->  {OUT}", flush=True)
    print(f"{'sub':>3} {'ntr':>4} {'nte':>4} {'Xtr':>20} {'Xte':>20} "
          f"{'tr dist':>16} {'te dist':>16} {'nan':>4} {'mean':>7} {'std':>6}", flush=True)
    for s in range(1, 10):
        out_path = os.path.join(OUT, f"A{s:02d}.npz")
        if _already_done(out_path):
            print(f"{s:>3}  (already done, skipping)", flush=True)
            continue
        Xtr, ytr, ktr, nanTr = load_subject_file(os.path.join(DATA, f"A{s:02d}T.mat"))
        Xte, yte, kte, nanTe = load_subject_file(os.path.join(DATA, f"A{s:02d}E.mat"))
        Xtr_s, Xte_s = standardize(Xtr.copy(), Xte.copy())
        m, sd = float(np.nanmean(Xtr_s)), float(np.nanstd(Xtr_s))
        trd = np.bincount(ytr, minlength=4).tolist()
        ted = np.bincount(yte, minlength=4).tolist()
        # atomic write: a killed run must never leave a half-written .npz behind
        tmp = out_path + ".tmp.npz"
        np.savez_compressed(tmp,
                            X_train=Xtr_s.astype(np.float32), y_train=ytr,
                            X_test=Xte_s.astype(np.float32), y_test=yte)
        os.replace(tmp, out_path)
        print(f"{s:>3} {ktr:>4} {kte:>4} {str(Xtr_s.shape):>20} {str(Xte_s.shape):>20} "
              f"{str(trd):>16} {str(ted):>16} {nanTr + nanTe:>4} {m:>7.3f} {sd:>6.3f}",
              flush=True)
    print("\nSaved per-subject .npz to", OUT)


if __name__ == "__main__":
    main()
