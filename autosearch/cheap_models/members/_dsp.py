"""Tiny DSP helpers shared by the classical members (bandpass, PLV connectivity).
scipy is imported lazily by the callers' members, so importing this module needs numpy
only until a function is actually called."""
from __future__ import annotations
import numpy as np

SFREQ = 250.0   # BCIC-2a (EEGEncoder-prepped 2a_ee): 1125 samples @ 250 Hz

# BCIC-2a 22-channel order: Fz, FC3,FC1,FCz,FC2,FC4, C5,C3,C1,Cz,C2,C4,C6,
#                           CP3,CP1,CPz,CP2,CP4, P1,Pz,P2,POz
# "motor strip" = the FC/C/CP sensorimotor rows (drop Fz and the parietal midline tail),
# a spatial-subset lever for cheap decorrelated variants.
MOTOR_CHANNELS = list(range(1, 18))   # indices 1..17


def bandpass(X, lo, hi, order=4, sfreq=SFREQ):
    """Zero-phase Butterworth band-pass along the time axis of (N, C, T)."""
    import scipy.signal as sg
    b, a = sg.butter(order, [lo / (sfreq / 2), hi / (sfreq / 2)], btype="band")
    return sg.filtfilt(b, a, np.asarray(X, dtype=np.float64), axis=-1)


def plv_matrices(X, lo=8.0, hi=30.0, sfreq=SFREQ):
    """Phase-Locking Value connectivity per trial.

    Band-pass to [lo,hi], take the analytic-signal phase (Hilbert), then
    PLV_ij = | (1/T) sum_t exp(i(phi_i - phi_j)) |  -> (N, C, C) in [0,1].
    """
    import scipy.signal as sg
    Xb = bandpass(X, lo, hi, sfreq=sfreq)
    phase = np.angle(sg.hilbert(Xb, axis=-1))         # (N, C, T)
    z = np.exp(1j * phase)                             # unit phasors
    T = z.shape[-1]
    # (N,C,T) x (N,T,C) -> (N,C,C) mean cross-phasor
    plv = np.abs(np.matmul(z, np.conjugate(np.transpose(z, (0, 2, 1)))) / T)
    return plv.astype(np.float64)


def upper_tri_features(M):
    """Flatten the strict upper triangle of each (C,C) matrix -> (N, C*(C-1)/2)."""
    M = np.asarray(M)
    n = M.shape[-1]
    iu = np.triu_indices(n, k=1)
    return M[:, iu[0], iu[1]]
