"""Quick self-test (run on desktop): python -m autosearch.selftest_eegencoder
Builds the model on default + a couple of search configs and runs a forward +
one backward step on random (B,22,1125) data to confirm no runtime errors."""
import torch
from .models.eegencoder import build, ENTRY

def check(cfg, tag):
    m = build(cfg, n_chans=22, n_classes=4, n_samples=1125)
    x = torch.randn(4, 22, 1125)
    out = m(x)
    assert out.shape == (4, 4), out.shape
    loss = torch.nn.functional.cross_entropy(out, torch.randint(0, 4, (4,)))
    loss.backward()
    nps = sum(p.numel() for p in m.parameters())
    print(f"[{tag}] out={tuple(out.shape)} params={nps/1e3:.0f}k loss={loss.item():.3f} OK")

if __name__ == "__main__":
    check(ENTRY["defaults"], "defaults")
    check({**ENTRY["defaults"], "F1": 8, "trm_heads": 4, "n_windows": 3}, "F2=16/heads4/nw3")
    check({**ENTRY["defaults"], "F1": 24, "tcn_depth": 3, "trm_layers": 3}, "F2=48/deep")
    print("all configs forward+backward OK")
