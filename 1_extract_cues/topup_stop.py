"""Top-up stopping point (rule in topup_fetch.py): the shortest prefix of batch 4 with which 200 photos of the plan have
at least one sensitive region.

  python topup_stop.py            report: photos with sensitive regions, stopping point (or how many are missing)
  python topup_stop.py --apply    plan truncated to the stopping point (photos.py N_TOPUP); files of the batch-4 photos
                                  beyond it moved to RUNS/beyond_stop/<folder>/.  Afterwards partition.py, players.py,
                                  shapley_groups.py and cue_table.py are rerun so that every table covers the plan only.
"""
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import repo_paths  # noqa: E402,F401  (puts common/ and every block folder on sys.path)
from segment import RUNS  # noqa: E402

TARGET = 200
TABLE = HERE / "cue_table"


def main(apply):
    plan = json.loads((RUNS / "plan.json").read_text(encoding="utf-8"))
    table = {p["key"]: any(c["selected"] for c in p["cues"])
             for p in json.loads((TABLE / "cue_table.json").read_text(encoding="utf-8"))["photos"]}
    assert all(p["key"] in table for p in plan), "cue table does not cover the plan yet"
    n, stop, b4 = 0, None, 0
    for p in plan:
        b4 += p["batch"] == 4
        n += table[p["key"]]
        if n == TARGET and stop is None:
            stop = b4
    print(f"plan {len(plan)} photos ({b4} in batch 4); with sensitive regions {n}")
    if stop is None:
        print(f"MISSING {TARGET - n}: fetch more candidates (topup_fetch.py) and rerun the select step")
        return
    beyond = [p["key"] for p in plan if p["batch"] == 4][stop:]
    print(f"stopping point: N_TOPUP = {stop} (200 with sensitive regions reached at batch-4 photo {stop}); "
          f"{len(beyond)} processed beyond it")
    if not apply:
        return
    import subprocess
    subprocess.run([sys.executable, str(HERE / "photos.py"), str(stop)], check=True)
    out = RUNS / "beyond_stop"
    for k in beyond:
        for src in [RUNS / d / f"{k}.npz" for d in ("masks_raw", "partition", "players", "scores")] + \
                   [RUNS / "originals" / f"{k}.png", RUNS / "render" / k, TABLE / "masks" / f"{k}.npz"]:
            if src.exists():
                dst = out / src.parent.name / src.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst))
    print("moved aside:", beyond)


if __name__ == "__main__":
    main("--apply" in sys.argv)
