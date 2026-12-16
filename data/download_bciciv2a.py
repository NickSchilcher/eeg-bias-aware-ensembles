"""Download BCI Competition IV dataset 2a (BNCI Horizon 2020 data set 001-2014) into data/raw/.

18 MATLAB files (A01T.mat ... A09E.mat; session T = training, session E = evaluation, with labels).
The dataset is licensed CC BY-ND 4.0 by the Institute for Knowledge Discovery, Graz University of
Technology, and is not redistributed in this repository. Cite: Brunner C et al. 2008, "BCI
Competition 2008 - Graz data set A". Existing files are skipped.

    python data/download_bciciv2a.py
"""
import os, sys, urllib.request

BASE = "https://bnci-horizon-2020.eu/database/data-sets/001-2014/"
OUT = os.environ.get("BCIC2A_RAW", os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw"))
os.makedirs(OUT, exist_ok=True)
for s in range(1, 10):
    for sess in "TE":
        name = f"A{s:02d}{sess}.mat"; dst = os.path.join(OUT, name)
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            print(f"[skip] {name}"); continue
        print(f"[get]  {BASE}{name}", flush=True)
        tmp = dst + ".part"
        try:
            urllib.request.urlretrieve(BASE + name, tmp)
        except Exception as e:
            if os.path.exists(tmp): os.remove(tmp)
            sys.exit(f"download failed for {name}: {e}")
        os.replace(tmp, dst)
print(f"done -> {OUT}")
