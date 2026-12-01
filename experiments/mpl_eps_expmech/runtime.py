"""Paths and GPU-runtime bootstrap for the mPL-vs-epsilon experiment.

Everything this experiment writes lives in two places, both dedicated to it:
  - code, plan and small analysis outputs: experiments/mpl_eps_expmech/  (this folder)
  - large run data (renders, score tables):  D:/GeoBayes_runs/mpl_eps_expmech/
Deleting those two folders removes the experiment completely.

GPU scripts run with the uv CPython 3.12 interpreter plus existing site-packages
(nothing is installed into the shared environments):
  - GeoRanker + SD1.5 inpainting: belief_elicit/.venv_gr  (+ diffusers in RUNS/pydeps)
  - StreetCLIP:                   cue_extract/.venv
"""
import os
import site
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = Path(os.environ.get("MPL_EPS_RUNS", "D:/GeoBayes_runs/mpl_eps_expmech"))
PYDEPS = RUNS / "pydeps"
PYTHON312 = Path.home() / "AppData/Roaming/uv/python/cpython-3.12.13-windows-x86_64-none/python.exe"

SITE = {
    "georanker": ROOT / "belief_elicit/.venv_gr/Lib/site-packages",
    "streetclip": ROOT / "cue_extract/.venv/Lib/site-packages",
}
HUB = Path.home() / ".cache/huggingface/hub"
SD_INPAINT = HUB / "models--stable-diffusion-v1-5--stable-diffusion-inpainting/snapshots/8a4288a76071f7280aedbdb3253bdb9e9d5d84bb"
STREETCLIP = HUB / "models--geolocal--StreetCLIP/snapshots/e3561ba2ad9bf14c9efd6b0092607b8497efbfea"


def activate(env):
    """Put one research environment first on sys.path (plus diffusers for 'georanker')."""
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError(f"Run GPU scripts with {PYTHON312}")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    packages = SITE[env]
    site.addsitedir(str(packages))
    sys.path.remove(str(packages))
    sys.path.insert(0, str(packages))
    if env == "georanker":
        sys.path.insert(0, str(PYDEPS))
    for p in (str(ROOT), str(HERE)):
        if p not in sys.path:
            sys.path.insert(0, p)
