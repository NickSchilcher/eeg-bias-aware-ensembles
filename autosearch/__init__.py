"""autosearch package.

Windows/MKL DLL-order fix (HANDOFF 5.1): import torch BEFORE anything pulls in
scipy / numpy-MKL. If those MKL DLLs initialize before torch, torch's c10.dll
fails to load with `OSError: [WinError 1114] ... c10.dll`. Importing torch here,
at package load, forces the correct init order for every `python -m autosearch.*`
entry point. Guarded so the sklearn-only path still imports if torch is absent.
"""
try:
    import torch  # noqa: F401  -- imported for DLL-load-order side effect
except Exception:
    pass
