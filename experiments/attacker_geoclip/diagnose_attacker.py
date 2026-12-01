"""Original-image attacker sanity checks; not the privacy outcome or a filter."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from belief_elicit.geometry import build_geometry, merge_distribution


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def digest(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main(run):
    manifest = read(run / 'manifest.json')
    index = read(run / 'scoring/index.json')
    assert read(run / 'scoring/completion.json')['complete'] is True and len(index) == 2600
    gallery = read(manifest['gallery_path'])
    rep, locations, _ = build_geometry(gallery, merge_km=2.)
    labels = [g['label'] for g in gallery]
    truth_path = Path(manifest['gallery_path']).parent / 'subset200_effective.jsonl'
    truth = {r['image_id']: r['gt_location_label'] for r in
             map(json.loads, truth_path.read_text(encoding='utf-8-sig').splitlines())}
    old = read(Path(manifest['source_run']) / 'generation/manifest.json')
    old_index = {j['key']: j for j in old['reused_jobs'] if j['epsilon'] is None}
    rows, summary = [], []
    for attacker, lookup in [('GeoRanker', old_index), ('GeoCLIP', index)]:
        predictions, entropies, confidences = [], [], []
        top1 = top5 = 0
        for case in manifest['cases']:
            key = case['case'] + '/original'
            item = lookup[key]
            assert digest(item['cache_path']) == item['cache_sha256']
            record = read(item['cache_path'])
            assert record['labels'] == labels
            p = record['posterior']
            ordered = np.asarray([p[k] for k in labels], dtype=float)
            assert (ordered > 0).all() and abs(ordered.sum() - 1) < 1e-12
            merged = merge_distribution(p, rep)
            rank = sorted(locations, key=lambda k: merged[k], reverse=True)
            target = rep[truth[case['image_id']]]
            hit1, hit5 = target == rank[0], target in rank[:5]
            entropy = float(-np.sum(ordered * np.log(ordered)))
            top1 += hit1; top5 += hit5
            predictions.append(rank[0]); entropies.append(entropy); confidences.append(float(ordered.max()))
            rows.append({'attacker': attacker, 'case': case['case'], 'image_id': case['image_id'],
                         'ground_truth_label': truth[case['image_id']], 'merged_truth': target,
                         'top1': rank[0], 'top1_correct': hit1, 'top5_correct': hit5,
                         'entropy_nats_132_labels': entropy, 'maximum_label_probability': float(ordered.max())})
        summary.append({'attacker': attacker, 'images': 200, 'merged_top1_correct': int(top1),
                        'merged_top5_correct': int(top5), 'merged_top1_rate': top1 / 200,
                        'merged_top5_rate': top5 / 200, 'distinct_top1_locations': len(set(predictions)),
                        'most_common_predictions': Counter(predictions).most_common(5),
                        'mean_entropy_nats_132_labels': float(np.mean(entropies)),
                        'mean_maximum_label_probability': float(np.mean(confidences))})
    payload = {'complete': True, 'scope': 'original images only, all 200, no image selection or calibration',
               'note': 'Sanity checks of model discrimination; accuracy is not the mPL privacy outcome. Ground-truth labels are inherited from the frozen cohort and may include coarse administrative labels.',
               'summary': summary, 'rows': rows,
               'source_hashes': {str(p.resolve()): digest(p) for p in
                   [Path(__file__), truth_path, run / 'manifest.json', run / 'scoring/index.json']}}
    output = run / 'audit/attacker_sanity.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, default=Path(__file__).resolve().parent / 'runs/effective200_seed0_20260917')
    main(parser.parse_args().run.resolve())
