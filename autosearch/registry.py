"""Model registry. Lazy import so a model's heavy deps load only when used.

Clean slate: the old benchmark zoo (atcnet/eegnet/conformer/mamba/riemann/eegpt)
has been removed in favour of a single faithful EEGEncoder implementation run on
the EEGEncoder-style prepared data (dataset key '2a_ee'). The old model files can
be deleted from models/ if you want; nothing imports them anymore.
"""
from __future__ import annotations
import importlib

MODEL_MODULES = {
    "eegencoder": "autosearch.models.eegencoder",
    "atcnet":     "autosearch.models.atcnet",
    "conformer":  "autosearch.models.conformer",
    # filter-bank models (dataset key '2a_fb'); see RESEARCH_next_models.md
    "fbcnet":     "autosearch.models.fbcnet",
    "fbmsnet":    "autosearch.models.fbmsnet",
    # filter-bank Riemannian tangent space (sklearn kind; needs `pyriemann`).
    # Does its own internal bandpassing, so it runs on 2a_ee directly.
    "riemann":    "autosearch.models.riemann",
}


def get_entry(name: str) -> dict:
    if name not in MODEL_MODULES:
        raise KeyError(f"unknown model '{name}'. Known: {list(MODEL_MODULES)}")
    return importlib.import_module(MODEL_MODULES[name]).ENTRY


def list_models():
    return list(MODEL_MODULES)
