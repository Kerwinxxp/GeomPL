"""GeoCLIP location embeddings of the corpus photos' own GPS (StreetCLIP env) -> RUNS/emb_loc.npz."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

C.activate("streetclip")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from experiments.attacker_geoclip.adapter import GeoClipScorer  # noqa: E402


def location_features(geo, gps):
    out = []
    with torch.no_grad():
        for s in range(0, len(gps), 512):
            t = torch.tensor(gps[s:s + 512], dtype=torch.float32, device="cuda")
            out.append(torch.nn.functional.normalize(geo.location(t), dim=1).float().cpu().numpy())
    return np.concatenate(out)


def main():
    z = np.load(C.RUNS / "emb.npz")
    geo = GeoClipScorer([{"gps": [0.0, 0.0]}])
    e_corpus = location_features(geo, z["gps"])
    np.savez_compressed(C.RUNS / "emb_loc.npz", e_corpus=e_corpus,
                        logit_scale=float(geo.logit_scale.exp().cpu()))
    print("saved", e_corpus.shape, "logit scale", float(geo.logit_scale.exp().cpu()))


if __name__ == "__main__":
    main()
