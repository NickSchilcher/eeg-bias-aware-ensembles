"""Remove the embedded EEG test trials from a checkpoint before publishing it.

The original checkpoints store, per fold, the preprocessed session-E trials (`Xte`) and labels
(`yte`) next to the model weights. BCI Competition IV 2a is CC BY-ND 4.0, so the released
checkpoints keep only weights, the baseline softmax and the config, plus the dataset key needed to
rebuild the trials from `data/prepared/` (see `autosearch/ckpt_data.py`).

Before writing, every fold is rebuilt from the prepared data and compared with the stored trials;
the script refuses to write anything if a single fold differs. It never overwrites an existing file.

Run from the repository root, after `python data/download_bciciv2a.py` and `python data/prepare_data.py`:

    python scripts/strip_checkpoint_data.py ORIGINAL.pt checkpoints/tent_ckpts.pt --dataset 2a_ee_loso8_ea
    python scripts/strip_checkpoint_data.py ORIGINAL.pt checkpoints/ws_erm_eegencoder_s7.pt --dataset 2a_ee
"""
import argparse, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from autosearch.ckpt_data import rebuild_test  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("src"); ap.add_argument("dst")
ap.add_argument("--dataset", required=True,
                help="2a_ee_loso8_ea for the cross-subject (LOSO, EA on) checkpoints; 2a_ee for within-subject")
ap.add_argument("--atol", type=float, default=1e-5)
a = ap.parse_args()
if os.path.exists(a.dst):
    raise SystemExit(f"[abort] {a.dst} exists; pick a new name")

blob = torch.load(a.src, map_location="cpu", weights_only=False)
cfg = blob["cfg"]
for sid, c in blob["folds"].items():
    X, y = rebuild_test(a.dataset, cfg, sid)
    Xs = torch.as_tensor(c["Xte"]).float()
    same = X.shape == Xs.shape and torch.allclose(X, Xs, atol=a.atol) and np.array_equal(np.asarray(c["yte"]), y)
    err = float((X - Xs).abs().max()) if X.shape == Xs.shape else float("nan")
    print(f"  {sid}: rebuilt {tuple(X.shape)}  max |diff| {err:.2e}  labels {'match' if np.array_equal(np.asarray(c['yte']), y) else 'DIFFER'}")
    if not same:
        raise SystemExit(f"[abort] {sid}: rebuilt trials differ from the stored ones; nothing written. "
                         "Check --dataset and that data/prepared/ was built with data/prepare_data.py.")
    del c["Xte"], c["yte"]
blob["dataset"] = a.dataset
os.makedirs(os.path.dirname(os.path.abspath(a.dst)), exist_ok=True)
torch.save(blob, a.dst)
print(f"[ok] {a.dst}: {os.path.getsize(a.dst) / 1e6:.1f} MB (was {os.path.getsize(a.src) / 1e6:.1f} MB)")
