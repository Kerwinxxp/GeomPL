"""Independent completeness and reproducibility audit for the 200-image run."""
from pathlib import Path
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'output/reports/image_utility_lpips200_draw0_20260917'
PILOT = ROOT / 'output/reports/image_utility_lpips10_draw0_20260917'
SOURCE = ROOT / 'output/reports/image_utility_seed0_20260917/utility_metrics.jsonl'


def read_rows(path):
    return [json.loads(s) for s in path.read_text(encoding='utf8').splitlines() if s.strip()]


def key(row):
    return row['image_id'], row['draw_index'], row['mechanism'], row['epsilon']


def main():
    rows = read_rows(OUT / 'lpips_metrics.jsonl')
    index = {key(r): r for r in rows}
    source = {key(r): r for r in read_rows(SOURCE)}
    info = json.loads((OUT / 'run_info.json').read_text(encoding='utf8'))
    assert info['status'] == 'complete'
    assert len(rows) == len(index) == info['n_rows'] == 2200
    assert len({r['image_id'] for r in rows}) == len({r['case'] for r in rows}) == 200
    expected = {('original', None)} | {(m, e) for m in ('laplace', 'exponential') for e in (2, 4, 6, 8, 10)}
    for image_id in {r['image_id'] for r in rows}:
        image_rows = [r for r in rows if r['image_id'] == image_id]
        assert {(r['mechanism'], r['epsilon']) for r in image_rows} == expected
        assert all(r['draw_index'] == 0 for r in image_rows)
    for row in rows:
        assert all(row[k] == v for k, v in source[key(row)].items())
        assert math.isfinite(row['lpips_full']) and row['lpips_full'] >= 0
        assert len(row['lpips_per_layer']) == 5
        assert abs(sum(row['lpips_per_layer']) - row['lpips_full']) < 1e-6
    originals = [r for r in rows if r['mechanism'] == 'original']
    assert len(originals) == 200 and all(r['lpips_full'] == 0 for r in originals)
    pilot = read_rows(PILOT / 'lpips_metrics.jsonl')
    pilot_error = max(abs(row['lpips_full'] - index[key(row)]['lpips_full']) for row in pilot)
    assert len(pilot) == 110 and pilot_error < 1e-6
    result_hash = hashlib.sha256((OUT / 'lpips_metrics.jsonl').read_bytes()).hexdigest()
    assert result_hash == info['result_sha256']
    audit = {'complete': True, 'images': 200, 'views': 2200, 'draw_index': 0,
             'original_self_comparisons_zero': 200, 'all_source_fields_preserved': True,
             'complete_paired_coverage': True, 'all_layer_sums_valid': True,
             'pilot_overlap_rows': len(pilot), 'pilot_max_absolute_difference': pilot_error,
             'result_sha256': result_hash, 'verifier_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (OUT / 'verification.json').write_text(json.dumps(audit, indent=2) + '\n', encoding='utf8')
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
