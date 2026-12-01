"""Score frozen draw-0 inputs with offline GeoCLIP; keep all 132 candidate labels."""
import argparse
import base64
from datetime import datetime, timezone, timedelta
import hashlib
import io
import json
import math
import os
from pathlib import Path
import site
import sys
import time
import traceback

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def bytes_sha(value): return hashlib.sha256(value).hexdigest()
def sha(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream, 'sha256').hexdigest()
def now(): return datetime.now(timezone.utc).isoformat()
def require(ok, reason):
    if not ok: raise ValueError(reason)
def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def softmax64(values):
    require(values and all(math.isfinite(v) for v in values), 'nonfinite or empty logits')
    peak = max(values); exp = [math.exp(v - peak) for v in values]; total = math.fsum(exp)
    p = [v / total for v in exp]
    require(all(v > 0 for v in p), 'Softmax underflow; refusing zero probabilities')
    return p


def prepare_input(job):
    """Exactly reproduce effective200_fast.prepared plus _img_str JPEG90 transport."""
    from PIL import Image
    require(sha(job['path']) == job['sha256'], 'Frozen input hash changed: ' + job['key'])
    with Image.open(job['path']) as im:
        source_size = list(im.size)
        image = im.resize(tuple(job['score_size']), Image.Resampling.BICUBIC).convert('RGB')
    buf = io.BytesIO(); image.convert('RGB').save(buf, format='JPEG', quality=90)
    jpeg = buf.getvalue()
    transport = 'data:image/jpeg;base64,' + base64.b64encode(jpeg).decode()
    with Image.open(io.BytesIO(jpeg)) as encoded:
        decoded = encoded.convert('RGB').copy()
    return decoded, dict(file_sha256=job['sha256'], input_size=source_size, score_size=job['score_size'],
        resize='PIL BICUBIC, resize then convert RGB', source_rgb_sha256=bytes_sha(image.tobytes()),
        rgb_sha256=bytes_sha(image.tobytes()), jpeg_bytes_sha256=bytes_sha(jpeg),
        jpeg_transport_sha256=bytes_sha(transport.encode()), transport_rgb_sha256=bytes_sha(decoded.tobytes()),
        image_transport='georanker_belief._img_str JPEG quality=90; decode to RGB before native GeoCLIP preprocessing')


def cache_path(run, key):
    return Path(run) / 'scoring/posteriors' / (bytes_sha(key.encode()) + '.json')


def validate_record(record, job, labels, gallery_hash, instrument):
    require(record.get('complete') is True and record.get('attacker') == 'geoclip', 'Incomplete/wrong attacker cache')
    require(record.get('instrument') == instrument, 'Cached instrument changed')
    require(record['key'] == job['key'] and record['gallery_sha256'] == gallery_hash, 'Cached key/gallery drift')
    require(record['labels'] == labels and len(record['rewards']) == len(labels), 'Cached label order changed')
    require(record['temperature'] == 1., 'Cached temperature changed')
    _, expected_input = prepare_input(job)
    require(all(record['input'].get(k) == v for k, v in expected_input.items()), 'Cached prepared input changed')
    expected = softmax64(record['rewards'])
    require(record['probs'] == expected and record['posterior'] == dict(zip(labels, expected)), 'Cached posterior not full tau1 softmax')
    require(record['reward_map'] == dict(zip(labels, record['rewards'])), 'Cached reward map mismatch')


def validated_index(run, jobs, labels, gallery_hash, instrument):
    path = Path(run) / 'scoring/index.json'
    index = read(path) if path.exists() else {}
    lookup = {j['key']: j for j in jobs}
    require(set(index) <= set(lookup), 'Index has unknown job keys')
    for key, row in index.items():
        require(all(row.get(k) == v for k, v in lookup[key].items()), 'Index job metadata drift')
        cache = cache_path(run, key)
        require(Path(row['cache_path']).resolve() == cache.resolve(), 'Cache path drift')
        require(sha(cache) == row['cache_sha256'], 'Posterior cache hash changed')
        validate_record(read(cache), lookup[key], labels, gallery_hash, instrument)
    done = Path(run) / 'scoring/completion.json'
    if done.exists():
        marker = read(done)
        require(marker.get('complete') is True and marker['views'] == len(jobs) and
                set(index) == set(lookup) and marker['index_sha256'] == sha(path) and
                marker['gallery_sha256'] == gallery_hash, 'Invalid scoring completion')
    return index


def run_jobs(run, jobs, labels, gallery_hash, instrument, get_scorer, batch_size=8, max_new=None):
    run = Path(run); started = time.perf_counter()
    index = validated_index(run, jobs, labels, gallery_hash, instrument)
    # A durable cache may precede its index update when a process is interrupted.
    for job in jobs:
        path = cache_path(run, job['key'])
        if job['key'] not in index and path.exists():
            validate_record(read(path), job, labels, gallery_hash, instrument)
            index[job['key']] = {**job, 'cache_path': str(path), 'cache_sha256': sha(path)}
    save(run / 'scoring/index.json', index)
    pending = [j for j in jobs if j['key'] not in index]
    if max_new is not None: pending = pending[:max_new]
    scorer = None; durations = []
    for offset in range(0, len(pending), batch_size):
        batch = pending[offset:offset + batch_size]
        prepared = [prepare_input(j) for j in batch]
        images = [v[0] for v in prepared]
        if scorer is None:
            scorer = get_scorer()
            benchmark = scorer.verify_equivalence(images)
            require(benchmark.get('complete') is True, 'Live equivalence incomplete')
            save(run / 'scoring/live_benchmark.json', {**benchmark, 'checked_utc': now(),
                'keys': [j['key'] for j in batch], 'instrument': instrument})
            print('LIVE GEocLIP EQUIVALENCE PASS ' + json.dumps(benchmark), flush=True)
        began = time.perf_counter(); rewards = scorer.score(images); elapsed = time.perf_counter() - began
        require(len(rewards) == len(batch), 'Scorer batch length mismatch')
        native = getattr(scorer, 'last_native_info', [{} for _ in batch])
        require(len(native) == len(batch), 'Native preprocessing metadata length mismatch')
        for job, (_, info), reward, native_info in zip(batch, prepared, rewards, native):
            require(len(reward) == len(labels), 'Scorer candidate count changed')
            p = softmax64(reward); path = cache_path(run, job['key'])
            rec = dict(complete=True, attacker='geoclip', key=job['key'], labels=labels,
                rewards=reward, probs=p, posterior=dict(zip(labels, p)), reward_map=dict(zip(labels, reward)),
                temperature=1., input={**info, **native_info}, gallery_sha256=gallery_hash, instrument=instrument,
                scoring_seconds=elapsed / len(batch), batch_size=len(batch), completed_utc=now())
            save(path, rec)
            index[job['key']] = {**job, 'cache_path': str(path), 'cache_sha256': sha(path)}
            save(run / 'scoring/index.json', index)
        durations.append(elapsed / len(batch)); speed = math.fsum(durations) / len(durations)
        remaining = (len(jobs) - len(index)) * speed
        save(run / 'status.json', dict(complete=False, stage='scoring', completed_views=len(index),
            expected_views=len(jobs), pid=os.getpid(), updated_utc=now(), seconds_per_view=speed,
            estimated_remaining_seconds=remaining,
            estimated_completion_utc=(datetime.now(timezone.utc) + timedelta(seconds=remaining)).isoformat()))
        print(f'DONE {len(index)}/{len(jobs)}; batch={len(batch)}; {speed:.3f}s/view; remaining~{remaining/60:.1f}min', flush=True)
    complete = len(index) == len(jobs)
    marker = dict(complete=complete, views=len(index), expected_views=len(jobs),
        index_sha256=sha(run / 'scoring/index.json'), gallery_sha256=gallery_hash,
        elapsed_seconds=time.perf_counter() - started, completed_utc=now())
    if complete:
        # Recheck durable records before certifying the run, including all posterior identities.
        validated_index(run, jobs, labels, gallery_hash, instrument)
        mp = run / 'scoring/manifest.json'
        if mp.exists(): marker['manifest_sha256'] = sha(mp)
        save(run / 'scoring/completion.json', marker)
    save(run / 'status.json', dict(marker, stage='scoring_complete' if complete else 'partial_complete',
        completed_views=len(index), pid=os.getpid(), updated_utc=now()))
    return marker


def preflight(run, batch_size):
    from adapter import fingerprint
    mp = run / 'manifest.json'; gen = read(mp)
    require(gen.get('complete') is True, 'Input manifest incomplete')
    require(gen['draw_indices'] == [0], 'Only completed draw0 is authorized')
    jobs = gen['jobs']; gallery = read(gen['gallery_path']); labels = [g['label'] for g in gallery]
    require(len(gallery) == len(set(labels)) == 132 and all(len(g['gps']) == 2 for g in gallery), 'Frozen132 gallery invalid')
    gh = sha(gen['gallery_path']); require(gh == gen['gallery_sha256'], 'Gallery hash changed')
    require(len(jobs) == len({j['key'] for j in jobs}) == 2600, 'Expected all2600 distinct input views')
    names = {j['case'] for j in jobs}
    require(len(names) == 200, 'Expected 200 cases')
    conditions = ['original'] + [f'draw_0_{m}_limit' for m in ['pixel', 'exponential']] + [
        f'draw_0_{m}_epsilon_{e}' for m in ['pixel', 'exponential'] for e in [2, 4, 6, 8, 10]]
    require({j['key'] for j in jobs} == {f'{name}/{condition}' for name in names for condition in conditions},
            'Missing or wrong mechanism/epsilon input')
    for path, digest in gen['source_hashes'].items(): require(sha(path) == digest, 'Frozen source hash changed: ' + path)
    for job in jobs:
        require(job['draw_index'] == (None if job['condition'] == 'original' else 0), 'Wrong job draw')
        require(sha(job['path']) == job['sha256'], 'Frozen input hash changed: ' + job['key'])
    instrument = fingerprint(batch_size)
    instrument['gallery_sha256'] = gh
    fixed = dict(attacker='geoclip', generation_sha256=sha(mp), gallery_sha256=gh,
        instrument=instrument, expected_views=2600, draw_indices=[0], n_images=200,
        source_hashes=gen['source_hashes'], started_utc=now())
    path = run / 'scoring/manifest.json'
    if path.exists():
        previous = read(path)
        require(all(previous.get(k) == v for k, v in fixed.items() if k != 'started_utc'), 'Scoring manifest drift')
        fixed = previous
    validated_index(run, jobs, labels, gh, instrument)
    return gen, gallery, fixed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--max-new', type=int)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv); run = args.run.resolve()
    require(run.is_relative_to(HERE / 'runs'), 'Run must be in isolated attacker_geoclip/runs')
    require(args.batch_size > 0 and (args.max_new is None or args.max_new > 0), 'Invalid batch/cap')
    for k in ['HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE']: os.environ[k] = '1'
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    site.addsitedir(str(ROOT / 'cue_extract/.venv/Lib/site-packages'))
    sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
    from adapter import GeoClipScorer
    from experiments.pixel_laplace_pilot.area_control20.score import run_guard
    if args.check_only:
        preflight(run, args.batch_size)
        print('PREFLIGHT PASS: all2600 inputs and frozen132 gallery; no model loaded.', flush=True)
        return
    with run_guard(run):
        try:
            gen, gallery, fixed = preflight(run, args.batch_size)
            save(run / 'scoring/manifest.json', fixed)
            result = run_jobs(run, gen['jobs'], [g['label'] for g in gallery], fixed['gallery_sha256'],
                fixed['instrument'], lambda: GeoClipScorer(gallery), args.batch_size, args.max_new)
            print(json.dumps(result), flush=True)
        except BaseException as exc:
            status = read(run / 'status.json') if (run / 'status.json').exists() else {}
            save(run / 'status.json', dict(status, complete=False, stage='needs_attention',
                error=str(exc), traceback=traceback.format_exc(), updated_utc=now()))
            raise


if __name__ == '__main__': main()
