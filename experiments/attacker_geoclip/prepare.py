"""Freeze the existing seed-0 images for an attacker-only GeoCLIP rerun."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'experiments/pixel_exponential_pilot/runs/effective200_seed0_20260917'
RUN = Path(__file__).resolve().parent / 'runs/effective200_seed0_20260917'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prepare(run):
    source_manifest = SOURCE / 'generation/manifest.json'
    old = read(source_manifest)
    completed = read(SOURCE / 'analysis/completion.json')
    assert old['complete'] is True and completed['complete'] is True
    assert len(old['cases']) == 200 and old['draw_indices'] == [0]
    assert old['epsilons'] == [2, 4, 6, 8, 10]
    gallery = read(old['gallery_path'])
    assert len(gallery) == len({g['label'] for g in gallery}) == 132
    assert sha(old['gallery_path']) == old['gallery_sha256']
    hashes = dict(old['source_hashes'])
    for path in [source_manifest, SOURCE / 'analysis/completion.json',
                 SOURCE / 'analysis/summary.json', SOURCE / 'generation/distortion_summary.json',
                 old['gallery_path'], old['selection_path'],
                 ROOT / 'belief_elicit/geometry.py', ROOT / 'belief_elicit/risk.py',
                 ROOT / 'experiments/pixel_laplace_pilot/effective200_fast.py',
                 ROOT / 'belief_elicit/georanker_belief.py',
                 ROOT / 'experiments/pixel_exponential_pilot/analyze.py',
                 Path(__file__), Path(__file__).with_name('PROTOCOL.md')]:
        hashes[str(Path(path).resolve())] = sha(path)
    for path, digest in hashes.items():
        assert sha(path) == digest, 'Source drift: ' + path
    allowed = ['key', 'case', 'image_id', 'condition', 'path', 'sha256', 'score_size',
               'draw_index', 'epsilon', 'epsilon_pixel_L1', 'mechanism', 'utility']
    jobs = []
    for case in old['cases']:
        for path_field, hash_field in [('original_path', 'original_sha256'),
                                      ('mask_path', 'mask_sha256'), ('cue_path', 'cue_sha256')]:
            assert sha(case[path_field]) == case[hash_field], 'Case input drift: ' + case['case']
        group = [j for j in old['reused_jobs'] + old['jobs'] if j['case'] == case['case']]
        assert len(group) == 13
        for source in group:
            job = {k: source[k] for k in allowed if k in source}
            assert sha(job['path']) == job['sha256'], 'Image drift: ' + job['key']
            assert job['score_size'] == case['score_size']
            assert job['draw_index'] == (None if job['epsilon'] is None else 0)
            job['mechanism'] = ('original' if job['epsilon'] is None else
                                'finite_rgb_exponential' if '_exponential_' in job['key'] else
                                'pixel_laplace')
            jobs.append(job)
    assert len(jobs) == len({j['key'] for j in jobs}) == 2600
    assert Counter(j['mechanism'] for j in jobs) == {
        'original': 200, 'finite_rgb_exponential': 1200, 'pixel_laplace': 1200}
    payload = {
        'complete': True, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'experiment': 'attacker-only substitution: GeoRanker -> GeoCLIP',
        'source_run': str(SOURCE), 'georanker_run': str(SOURCE),
        'source_generation_path': str(source_manifest),
        'source_generation_sha256': sha(source_manifest),
        'gallery_path': old['gallery_path'], 'gallery_sha256': old['gallery_sha256'],
        'selection_path': old['selection_path'], 'selection_sha256': old['selection_sha256'],
        'cases': old['cases'], 'jobs': jobs, 'expected_jobs': 2600,
        'epsilons': old['epsilons'], 'draw_indices': [0],
        'source_hashes': hashes,
        'preserved': ['cohort', 'cue records', 'union masks', 'all source image bytes',
                      'draw 0', 'noise mechanisms and epsilon grid', 'reference image bytes',
                      '132 gallery labels and coordinates in original order',
                      '2 km geometry merge and 8515 unordered pairs',
                      'mean-pair and maximum-pair mPL', 'budget B=0.1,0.2,0.3,0.4,0.5',
                      'external PIL BICUBIC resize then RGB then JPEG quality 90'],
        'changed': ['attacker and its pretrained native image/GPS encoders, learned logit scale, native preprocessing'],
        'posterior_rule': 'Every reference and scored view is independently rescored by GeoCLIP; softmax on all 132 logits, additional tau=1; no training or calibration.',
        'references': ['laplace_limit', 'exponential_uniform_limit'],
        'scope': 'All-cue union perturbation, im2gps3k effective200, one draw. Additional seeds remain paused.',
    }
    run.mkdir(parents=True, exist_ok=True)
    out = run / 'manifest.json'
    if out.exists():
        existing = read(out)
        for k, v in payload.items():
            if k != 'created_utc':
                assert existing[k] == v, 'Existing manifest drift: ' + k
    else:
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'complete': True, 'images': 200, 'jobs': 2600,
                      'gallery_labels': 132, 'manifest': str(out), 'sha256': sha(out)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, default=RUN)
    prepare(parser.parse_args().run.resolve())
