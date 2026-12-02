"""Step 2a: the players of the first-round game of every photo.

Decided by the user on 2026-10-11, before any attacker result on these regions: the regions of a photo's
partition (partition.py) are merged by vocabulary group (vocab.GROUPS); each group present is one player, and
"other" is one more.  The players tile the frame.

Writes RUNS/players/<key>.npz: labels (H x W, player index), names.
  python players.py
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import repo_paths  # noqa: E402,F401  (puts common/ and every block folder on sys.path)
from segment import RUNS, photos  # noqa: E402
from vocab import GROUP_OF, GROUPS  # noqa: E402


def load_players(key):
    d = np.load(RUNS / "players" / f"{key}.npz")
    return d["labels"], d["names"].tolist()


def coalitions(n):
    """All coalitions but the full one (= the original photo), as strings of n characters, 1 = kept."""
    return [format(i, f"0{n}b") for i in range(2 ** n - 1)]


def main():
    from partition import load_partition
    (RUNS / "players").mkdir(exist_ok=True)
    n_players, n_coal = Counter(), 0
    for p in photos():
        lab, names = load_partition(p["key"])
        group = ["other"] + [GROUP_OF[n] for n in names[1:]]
        present = [g for g in GROUPS + ["other"] if any(x == g and (lab == i).any() for i, x in enumerate(group))]
        out = np.zeros(lab.shape, np.uint8)
        for j, g in enumerate(present):
            out[np.isin(lab, [i for i, x in enumerate(group) if x == g])] = j
        if not (RUNS / "players" / f"{p['key']}.npz").exists():
            np.savez_compressed(RUNS / "players" / f"{p['key']}.npz", labels=out, names=np.array(present))
        n_players[len(present)] += 1
        n_coal += 2 ** len(present) - 1
    print("players per photo:", dict(sorted(n_players.items())), "| coalitions to render:", n_coal)


if __name__ == "__main__":
    main()
