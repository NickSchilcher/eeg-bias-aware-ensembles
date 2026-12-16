"""cheap_models — the decorrelated cheap-member pool for the CatBoost stacking study.

This package builds the *small, computationally cheap* ensemble members (Riemannian,
CSP, spectral, time-frequency, etc.) that sit alongside the two heavy models
(EEGEncoder, FBCNet). Each member emits per-subject VAL + TEST softmax in the SAME
`.npz` schema `ensemble_honest.py` uses, so the caches drop straight into the honest
stacker (`stack_honest.py`, later).

Design rules (deliberate):
  * This package imports with **numpy alone**. Every heavy dependency (scipy, sklearn,
    pyriemann, torch, braindecode, ...) is imported lazily inside the member that needs
    it — so the CPU harness and its self-test run in a lean environment, and a missing
    optional dep only breaks the one member that uses it.
  * The honest protocol is baked in at the harness level: members train on Xtr (232),
    any internal model selection (e.g. a net's epoch) is done on Xval only, and session
    E (Xte) is scored exactly once. See `runner.py`.
  * Nothing here touches existing files. New package, new cache filenames.
"""
