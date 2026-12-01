"""Run-folder layout, and reading a stage's jobs.json + score table into merged log-beliefs
over the 137 cities (no GPU imports; safe for every environment)."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import data
from runtime import RUNS

SLUG = {"environment": "environment", "architecture": "architecture", "commercial/cultural": "commercial",
        "selected": "selected", "allcues": "allcues",      # C (c1) and B (b1) regions
        "cues": "cues"}                                    # per-cue releases (k1)
SCORE_FILE = {"georanker": "scores.jsonl", "streetclip": "scores_streetclip.jsonl"}


def release_path(out, image_id, target, seed):
    return out / "renders" / Path(image_id).stem / f"{target}_s{seed}.png"


def load(stage, category, attacker="georanker"):
    """-> (jobs dict, {image_id: {target: {seed: logq (137,)}}}); targets are int city or 'erase'/'original'."""
    out = RUNS / stage / SLUG[category]
    jobs = json.loads((out / "jobs.json").read_text(encoding="utf-8"))
    table = defaultdict(lambda: defaultdict(dict))
    for line in (out / SCORE_FILE[attacker]).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        lp = data.merge_logprobs(data.rewards_to_logprobs(r["rewards"]))
        table[r["image_id"]][r["target"]][r["seed"]] = lp
    return jobs, table


def seed_mean(by_seed):
    """Average log-beliefs over seeds (the renderer's own randomness), renormalised."""
    lp = np.mean(list(by_seed.values()), axis=0)
    return lp - np.logaddexp.reduce(lp)


def complete(item, rows):
    return all(t in rows and s in rows[t] for t, s in item["jobs"])
