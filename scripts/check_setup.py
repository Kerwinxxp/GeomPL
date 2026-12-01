"""Read-only check of everything the main line needs, and of how far each stage has run.

Run this first on a new machine, and again whenever something fails:

    python scripts/check_setup.py

It changes nothing.  Every line is  [ OK ]  /  [MISS]  /  [INFO].  A [MISS] line says what is missing and which
section of HANDOVER.md explains how to get it.  Settings are the same two environment variables the run scripts use:
GEOBAYES_RUNS (default D:/GeoBayes_runs) and GEOBAYES_PY (default: the uv CPython 3.12).
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = Path(os.environ.get("GEOBAYES_RUNS", "D:/GeoBayes_runs"))
PY312 = Path(os.environ.get("GEOBAYES_PY", str(Path.home() / "AppData/Roaming/uv/python/cpython-3.12.13-windows-x86_64-none/python.exe")))
HUB = Path.home() / ".cache/huggingface/hub"
MISSING = []


def line(ok, text, hint=""):
    tag = "[ OK ]" if ok else "[MISS]"
    print(f"{tag} {text}" + (f"   -> {hint}" if hint and not ok else ""))
    if not ok:
        MISSING.append(text)


def info(text):
    print(f"[INFO] {text}")


def count(path, pattern="*"):
    return len(list(path.glob(pattern))) if path.exists() else 0


def interpreters():
    print("\n== 1. Python ==")
    info(f"this interpreter: {sys.version.split()[0]} ({sys.executable})  - used for the CPU scripts")
    for mod in ("numpy", "scipy", "matplotlib", "PIL"):
        line(importlib.util.find_spec(mod) is not None, f"CPU interpreter has {mod}", "pip install numpy scipy matplotlib pillow")
    line(PY312.exists(), f"GPU interpreter (Python 3.12): {PY312}", "HANDOVER.md section 3; or set GEOBAYES_PY")
    for name, rel, pkgs in (("SAM 3 / GeoCLIP environment", "cue_extract/.venv", ("torch", "transformers", "geoclip")),
                            ("Stable Diffusion environment", "belief_elicit/.venv_gr", ("torch", "transformers", "peft"))):
        sp = ROOT / rel / "Lib/site-packages"
        line(sp.exists(), f"{name}: {rel}", "HANDOVER.md section 3")
        for pkg in pkgs:
            line((sp / pkg).exists(), f"    package {pkg} in {rel}", "HANDOVER.md section 3")
    line((RUNS / "mpl_eps_expmech/pydeps/diffusers").exists(), "diffusers 0.35.2 in RUNS/mpl_eps_expmech/pydeps",
         "HANDOVER.md section 3")
    line((ROOT / "experiments/image_utility/lpips_pilot/_deps/lpips").exists(), "lpips package in experiments/image_utility/lpips_pilot/_deps",
         "needed only for the content-cost stage")
    smi = shutil.which("nvidia-smi")
    if smi:
        gpu = subprocess.run([smi, "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        info(f"GPU: {gpu}  (the runs were made on an RTX 5080, 16 GB)")
    else:
        line(False, "nvidia-smi found (a CUDA GPU with about 16 GB is needed for the GPU stages)")


def models():
    print("\n== 2. Model weights (Hugging Face cache, used offline) ==")
    need = {"facebook--sam3": "SAM 3, segmentation (gated on Hugging Face: request access with your own account)",
            "openai--clip-vit-large-patch14": "CLIP ViT-L/14, the backbone of GeoCLIP; also the scene task",
            "stable-diffusion-v1-5--stable-diffusion-inpainting": "SD 1.5 inpainting, the redraw",
            "h94--IP-Adapter": "IP-Adapter, image conditioning of the redraw",
            "Qwen--Qwen2-VL-7B-Instruct": "Qwen2-VL, captions and attribute questions (utility only)",
            "IDEA-Research--grounding-dino-base": "Grounding DINO, object detection task (utility only)",
            "roberta-large": "BERTScore (utility only)"}
    for name, what in need.items():
        line((HUB / f"models--{name}").exists(), f"{name.replace('--', '/')}: {what}", "HANDOVER.md section 3")
    gw = ROOT / "cue_extract/.venv/Lib/site-packages/geoclip/model/weights"
    line(count(gw, "*.pth") > 0, "GeoCLIP 1.2.0 weights inside the geoclip package", "pip install geoclip==1.2.0 in cue_extract/.venv")


def data():
    print("\n== 3. Data in the repository folder ==")
    items = [("data/subset200_hires.jsonl", "the pool of 200 im2gps3k photos (ids, GPS)"),
             ("data/sample_images", "the photos themselves"),
             ("cue_extract/results_sam3", "frame size of every photo (from the first SAM 3 extraction)"),
             ("output/location150_min1km_20261003/gallery.json", "the 150 fixed anchor places of the candidate set"),
             ("data/yfcc4k/images", "public photo corpus for the redraw (4368 YFCC photos; not in git)"),
             ("data/yfcc4k/zip_yfcc4k_places365.csv", "GPS of the public corpus (not in git)"),
             ("data/im2gps3k_effective200_20260915/candidate_order.json", "frozen order used to top up the photo list")]
    for rel, what in items:
        p = ROOT / rel
        n = f" ({count(p)} files)" if p.is_dir() else ""
        line(p.exists(), f"{rel}{n}: {what}", "HANDOVER.md section 4")


def stage(label, done, total, hint=""):
    ok = total > 0 and done >= total
    line(ok, f"{label}: {done} / {total}", hint)


def runs():
    print(f"\n== 4. Run data in {RUNS} ==")
    line(RUNS.exists(), f"run folder {RUNS}", "HANDOVER.md section 4; or set GEOBAYES_RUNS")
    line((RUNS / "cue_scale_pilot_20261005/plan.json").exists(), "cue_scale_pilot_20261005/plan.json (the first 48 photos)", "HANDOVER.md section 4")
    line((RUNS / "gps_control_pilot_20261004/emb.npz").exists(), "gps_control_pilot_20261004/emb.npz (embeddings of the public corpus)",
         "HANDOVER.md section 4")
    A = RUNS / "attacker_first_20261011"
    plan = A / "plan.json"
    if not plan.exists():
        line(False, "attacker_first_20261011/plan.json (the photo list)", "copy the run folder, or python photos.py")
        return
    n = len(json.loads(plan.read_text(encoding="utf-8")))
    table = ROOT / "experiments/attacker_first_20261011/cue_table/cue_table.json"
    photos = json.loads(table.read_text(encoding="utf-8"))["photos"] if table.exists() else []
    t = sum(any(c["selected"] for c in p["cues"]) for p in photos)       # photos with a sensitive region = photos protected
    info(f"photo list: {n} photos; cue table: {t} photos with at least one sensitive region")
    print("   main line, step 1-2 (select the sensitive regions):")
    stage("     SAM 3 masks", count(A / "masks_raw", "*.npz"), n, "./run_mainline.sh select")
    stage("     partitions", count(A / "partition", "*.npz"), n, "./run_mainline.sh select")
    stage("     coalition renders scored by GeoCLIP", count(A / "scores", "*.npz"), n, "./run_mainline.sh select")
    line((A / "shapley_groups.json").exists() and t > 0, "     Shapley selection and cue table", "./run_mainline.sh select")
    print("   main line, step 3 (mechanism A, loc200):")
    line((A / "corpus_geoclip_error.npz").exists(), "     corpus selection (photos GeoCLIP places within 200 km)", "<py312> corpus_select.py")
    stage("     releases rendered", count(A / "protect_a_loc200", "*/meta.json"), t, "./run_mainline.sh protect")
    stage("     releases scored by GeoCLIP", count(A / "protect_a_loc200_scores", "*.npz"), t, "./run_mainline.sh protect")
    print("   utility of the releases:")
    for folder, what in (("protect_a_loc200_content", "PSNR / LPIPS"), ("protect_a_loc200_coarse", "coarse location utility"),
                         ("protect_a_loc200_utility", "CLIP similarity"), ("protect_a_loc200_captions", "captions")):
        stage(f"     {what}", count(A / folder, "*_scores.json" if "captions" in folder else "*.npz"), t, "./run_mainline.sh utility")
    U = RUNS / "utility_tasks_20261019"
    for task in ("scene", "objects", "attributes"):
        stage(f"     downstream task: {task}", count(U / task), t, "experiments/utility_tasks_20261019/run.sh")
    print("   cue composition (single-cue releases):")
    Cc = RUNS / "cue_composition_20261021"
    info(f"     photos scored: {count(Cc / 'scores', '*.npz')} (150 = every photo of the cue table with 2 to 5 cues)")


def main():
    print(f"repository: {ROOT}")
    interpreters()
    models()
    data()
    runs()
    print("\n" + ("Everything needed is in place." if not MISSING else f"{len(MISSING)} item(s) missing - see the [MISS] lines above."))


if __name__ == "__main__":
    main()
