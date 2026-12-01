"""Experiment C, step 1: find images whose location evidence is CONCENTRATED in a few v2 cues.

Rule (fixed before looking at mPL results):
  1. Leave-one-in: gray each v2 cue alone (dilated), score with GeoRanker and StreetCLIP.
     rel_drop_a(cue) = (e0_a - e_a(cue)) / e0_a for each attacker a with e0_a > 0.5 nats.
  2. Order cues by mean_a rel_drop_a / dilated cue area (descending); gray cumulative prefixes
     (while the prefix covers <= MAX_COVER of the frame) and score them with both attackers.
  3. The protected set is the shortest prefix whose mean relative drop >= HALF; the image is
     selected when that prefix exists with dilated coverage <= MAX_COVER.
Evidence e = log p(true) - log p_blank(true), from extract_v2's original/blank scores.

--mode geo (current, 2026-09-25): GeoRanker only; cue order by clipped GeoRanker drop per area;
  selection needs a GeoRanker drop >= 50%; then --step confirm re-tests each selected region with a
  location-free SD re-render (2 seeds, the operator experiment C uses) and keeps images whose mean
  GeoRanker drop is >= CONFIRM. Output in RUNS/c_select_geo/.
Output: RUNS/c_select[_geo]/{loo,prefix}_<attacker>.jsonl, selection.json;
        results/c_selection[_geo].md
Run:  <py3.12> select_c.py --step loo_georanker ; --step loo_streetclip
      <py3.12> select_c.py --step prefix_georanker ; --step prefix_streetclip
      python   select_c.py --step select
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import runtime  # noqa: E402

OUT = runtime.RUNS / "c_select"
V2 = runtime.RUNS / "extract_v2"
RESULTS = HERE / "results"
MIN_E0, HALF, MAX_COVER, CONFIRM = 0.5, 0.5, 0.30, 0.30
ATTACKERS = ("georanker", "streetclip")
TAG = ""


def v2_cues(rec):
    """-> list of raw bool masks, one per v2 clue with instances (round order, as in extract_v2_greedy)."""
    from extract_v2_greedy import cue_list
    return [c["raw"] for c in cue_list(rec)]


def records():
    import data
    return [r for r in data.load_images() if (V2 / "cues" / (Path(r["image_id"]).stem + ".json")).exists()]


def scorer(attacker):
    import data
    gallery = data.load_gallery()
    if attacker == "georanker":
        from georanker_fast import score_gallery
        return lambda im: score_gallery(im, gallery)
    from score_streetclip import StreetClip
    return StreetClip([g["label"] for g in gallery]).logits


def base(attacker):
    """-> {stem: (e0, logp_blank(true))} per image, true city from the image record."""
    import data
    recs = {Path(r["image_id"]).stem: r for r in records()}
    sc = {}
    for l in (V2 / f"scores_{attacker}.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(l)
        stem, state = r["key"].split("|")
        if state in ("original", "blank") and stem in recs:
            sc[(stem, state)] = data.merge_logprobs(data.rewards_to_logprobs(r["rewards"]))[recs[stem]["gt_cluster"]]
    return {s: (float(sc[(s, "original")] - sc[(s, "blank")]), float(sc[(s, "blank")]))
            for s in recs if (s, "original") in sc and (s, "blank") in sc}


def gray(arr, mask):
    from PIL import Image
    from render import GRAY, protected_region
    a = arr.copy()
    prot = protected_region(mask)
    a[prot] = GRAY
    return Image.fromarray(a), float(prot.mean())


def done_keys(path):
    return {json.loads(l)["key"] for l in path.read_text(encoding="utf-8").splitlines()} if path.exists() else set()


def loo(attacker):
    import numpy as np
    import data
    fn = scorer(attacker)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"loo_{attacker}.jsonl"
    done = done_keys(path)
    with path.open("a", encoding="utf-8") as fh:
        for rec in records():
            stem = Path(rec["image_id"]).stem
            cues = v2_cues(rec)
            if all(f"{stem}|{i}" in done for i in range(len(cues))):
                continue
            arr = np.asarray(data.load_image(rec))
            for i, m in enumerate(cues):
                if f"{stem}|{i}" in done:
                    continue
                im, cov = gray(arr, m)
                fh.write(json.dumps(dict(key=f"{stem}|{i}", coverage=cov, rewards=fn(im))) + "\n")
                fh.flush()


def rel_drops(stem, L, n_cues, loo_rows, bases):
    """-> per-cue mean relative drop over attackers with e0 > MIN_E0 (None if no attacker qualifies)."""
    import numpy as np
    import data
    per = []
    for att in ATTACKERS:
        e0, b = bases[att].get(stem, (0.0, 0.0))
        if e0 <= MIN_E0:
            continue
        drops = []
        for i in range(n_cues):
            r = loo_rows[att].get(f"{stem}|{i}")
            if r is None:
                return None
            e = data.merge_logprobs(data.rewards_to_logprobs(r["rewards"]))[L] - b
            drops.append((e0 - e) / e0)
        per.append(drops)
    return np.mean(np.minimum(per, 1.0), axis=0) if per else None      # clip overshoot (> 100%)


def load_rows(kind):
    rows = {}
    for att in ATTACKERS:
        p = OUT / f"{kind}_{att}.jsonl"
        rows[att] = {json.loads(l)["key"]: json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()} \
            if p.exists() else {}
    return rows


def prefix_order(rec, cues, loo_rows, bases):
    """Cue order by mean relative drop per dilated area; None if the image has no usable evidence."""
    import numpy as np
    stem = Path(rec["image_id"]).stem
    drops = rel_drops(stem, rec["gt_cluster"], len(cues), loo_rows, bases)
    if drops is None:
        return None
    areas = [max(loo_rows["georanker"][f"{stem}|{i}"]["coverage"], 1e-3) for i in range(len(cues))]
    return [int(i) for i in np.argsort(-np.array(drops) / np.array(areas), kind="stable")]


def prefix(attacker):
    import numpy as np
    import data
    fn = scorer(attacker)
    loo_rows = load_rows("loo")
    bases = {a: base(a) for a in ATTACKERS}
    path = OUT / f"prefix_{attacker}.jsonl"
    done = done_keys(path)
    with path.open("a", encoding="utf-8") as fh:
        for rec in records():
            stem = Path(rec["image_id"]).stem
            cues = v2_cues(rec)
            order = prefix_order(rec, cues, loo_rows, bases)
            if order is None:
                continue
            arr = np.asarray(data.load_image(rec))
            m = np.zeros(arr.shape[:2], bool)
            for k, i in enumerate(order, 1):
                m |= cues[i]
                key = f"{stem}|{k}"
                im, cov = gray(arr, m)
                if cov > MAX_COVER:
                    break
                if key not in done:
                    fh.write(json.dumps(dict(key=key, order=order[:k], coverage=cov, rewards=fn(im))) + "\n")
                    fh.flush()


def select():
    import numpy as np
    sys.path.insert(0, str(runtime.ROOT))
    import data
    loo_rows, pre_rows = load_rows("loo"), load_rows("prefix")
    bases = {a: base(a) for a in ATTACKERS}
    out, n_eval = {}, 0
    for rec in records():
        stem, L = Path(rec["image_id"]).stem, rec["gt_cluster"]
        if not any(bases[a].get(stem, (0.0, 0.0))[0] > MIN_E0 for a in ATTACKERS):
            continue                                   # no evidence to protect for either attacker
        n_eval += 1
        # no prefix rows = even the first cue exceeds MAX_COVER -> not selected
        ks = sorted(int(k.split("|")[1]) for k in pre_rows["georanker"] if k.startswith(stem + "|"))
        chosen = None
        for k in ks:
            key = f"{stem}|{k}"
            rel = []
            for att in ATTACKERS:
                e0, b = bases[att].get(stem, (0.0, 0.0))
                if e0 <= MIN_E0 or key not in pre_rows[att]:
                    continue
                e = data.merge_logprobs(data.rewards_to_logprobs(pre_rows[att][key]["rewards"]))[L] - b
                rel.append((e0 - e) / e0)
            rel = [min(r, 1.0) for r in rel]
            if rel and np.mean(rel) >= HALF:
                chosen = dict(k=k, cues=pre_rows["georanker"][key]["order"],
                              coverage=pre_rows["georanker"][key]["coverage"], mean_rel_drop=float(np.mean(rel)),
                              rel_drop={a: r for a, r in zip(
                                  [a for a in ATTACKERS if bases[a].get(stem, (0, 0))[0] > MIN_E0], rel)})
                break
        out[stem] = dict(image_id=rec["image_id"], gt_label=rec["gt_label"], gt_cluster=L,
                         selected=chosen is not None, **(chosen or {}))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "selection.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    sel = [v for v in out.values() if v["selected"]]
    lines = ["# Experiment C image selection", "",
             f"Rule: shortest prefix of v2 cues (ordered by mean relative evidence drop per area, {' and '.join(ATTACKERS)}; drops clipped at 100%) "
             f"whose mean relative drop >= {HALF:.0%}, with dilated coverage <= {MAX_COVER:.0%}.", "",
             f"- images with v2 cues: {len(records())}; with usable evidence (e0 > {MIN_E0} for >= 1 attacker): {n_eval}",
             f"- selected (concentrated): {len(sel)} ({len(sel) / max(n_eval, 1):.0%})",
             f"- selected: median cues {np.median([len(v['cues']) for v in sel]):.0f}, median coverage "
             f"{np.median([v['coverage'] for v in sel]):.2f}, median mean drop {np.median([v['mean_rel_drop'] for v in sel]):.0%}"
             if sel else "- selected: none"]
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"c_selection{TAG}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def confirm():
    """Re-test selected regions with the location-free SD re-render (GeoRanker)."""
    import numpy as np
    import torch
    import data
    from render import Renderer, V2_DESC, prompt_mixed, protected_region
    from extract_v2_greedy import cue_list
    sel_path = OUT / "selection.json"
    sel = json.loads(sel_path.read_text(encoding="utf-8"))
    recs = {Path(r["image_id"]).stem: r for r in records()}
    todo = [s for s, v in sel.items() if v["selected"] and "confirm_drop" not in v]
    renders = {}
    renderer = Renderer()
    for s in todo:
        rec = recs[s]
        img = data.load_image(rec)
        cues = cue_list(rec)
        raw = np.zeros_like(cues[0]["raw"])
        share = {}
        for i in sel[s]["cues"]:
            raw |= cues[i]["raw"]
            k = V2_DESC.get(cues[i]["category"], "commercial")
            share[k] = share.get(k, 0) + int(cues[i]["raw"].sum())
        keys = sorted(share, key=lambda k: -share[k])
        region = protected_region(raw)
        renders[s] = [renderer.render(img, region, None, None, seed, prompt=prompt_mixed(keys, None))
                      for seed in (0, 1)]
    del renderer
    torch.cuda.empty_cache()
    fn = scorer("georanker")
    bases = base("georanker")
    for s in todo:
        L = recs[s]["gt_cluster"]
        e0, b = bases[s]
        es = [data.merge_logprobs(data.rewards_to_logprobs(fn(im)))[L] - b for im in renders[s]]
        drop = float((e0 - np.mean(es)) / e0)
        sel[s]["confirm_drop"] = drop
        sel[s]["confirmed"] = drop >= CONFIRM
    sel_path.write_text(json.dumps(sel, ensure_ascii=False, indent=1), encoding="utf-8")
    ok = [v for v in sel.values() if v.get("confirmed")]
    line = (f"- confirmed with the location-free SD re-render (GeoRanker drop >= {CONFIRM:.0%}): {len(ok)} of "
            f"{sum(v['selected'] for v in sel.values())}; median re-render drop "
            f"{np.median([v['confirm_drop'] for v in sel.values() if 'confirm_drop' in v]):.0%}")
    with (RESULTS / f"c_selection{TAG}.md").open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=["loo_georanker", "loo_streetclip", "prefix_georanker",
                                                      "prefix_streetclip", "select", "confirm"])
    ap.add_argument("--mode", choices=["both", "geo"], default="geo")
    args = ap.parse_args()
    global ATTACKERS, OUT, TAG
    if args.mode == "geo":
        ATTACKERS, OUT, TAG = ("georanker",), runtime.RUNS / "c_select_geo", "_geo"
    if args.step == "confirm":
        runtime.activate("georanker")
        confirm()
        return
    if args.step == "select":
        select()
        return
    kind, att = args.step.split("_")
    runtime.activate(att)
    loo(att) if kind == "loo" else prefix(att)


if __name__ == "__main__":
    main()
