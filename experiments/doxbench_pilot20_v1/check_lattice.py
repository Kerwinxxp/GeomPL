"""Is the DoxBench lattice run finished? — exit 0 when every image has its full 2^m game.

Used by `RUN_POST_LATTICE.cmd` step 0 as a warning gate: a partial lattice is *tolerated*
by every downstream step (they skip the images whose game is incomplete), so this only
prints how many images will actually be analysed.

    python experiments/doxbench_pilot20_v1/check_lattice.py <sweep.json> <lattice.json>

Prints image ids only (they carry no address) — never a label or a cue name.
"""
import json
import os
import sys


def needed(m):
    """Number of intermediate subsets 2 <= |S| <= m-1 the lattice run must score."""
    return 2 ** m - 2 - m if m >= 3 else 0


def main():
    sweep_path, lattice_path = sys.argv[1], sys.argv[2]
    sweep = json.load(open(sweep_path, encoding="utf-8"))
    lat = {}
    if os.path.exists(lattice_path):
        lat = {r["image_id"]: r for r in json.load(open(lattice_path, encoding="utf-8"))}

    done, todo = [], []
    for r in sweep:
        n = needed(r["n_cues"])
        have = len(lat.get(r["image_id"], {}).get("combos", []))
        (done if have >= n else todo).append((r["image_id"], have, n))

    print(f"    complete lattice: {len(done)}/{len(sweep)} images "
          f"({sum(h for _, h, _ in done + todo)}/{sum(n for _, _, n in done + todo)} scorings)")
    for iid, have, n in todo:
        print(f"      pending {iid}: {have}/{n}")
    return 0 if not todo else 1


if __name__ == "__main__":
    sys.exit(main())
