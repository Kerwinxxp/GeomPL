"""Native RGB MSE and Gaussian SSIM for frozen draw-0 obfuscation images.

No attacker transport, resizing, noise generation or GPU operations occur here.
Each cache record is tied to file hashes, settings, versions, and this script.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

# Keep each of the at most four worker processes single-threaded.
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
_DEPS = Path(__file__).resolve().parent / '_deps'
if _DEPS.is_dir():
    sys.path.insert(0, str(_DEPS))

import numpy as np
from PIL import Image
import PIL
import scipy
import skimage
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LAPLACE = ROOT / 'experiments/pixel_laplace_pilot/runs/effective200_20260915/generation/manifest.json'
DEFAULT_EXPONENTIAL = ROOT / 'experiments/pixel_exponential_pilot/runs/effective200_seed0_20260917/generation/manifest.json'
DEFAULT_OUT = ROOT / 'output/reports/image_utility_seed0_20260917'
SETTINGS = dict(rgb_range=[0, 1], dtype='float64', win_size=11,
                gaussian_weights=True, sigma=1.5, use_sample_covariance=False,
                data_range=1.0, channel_average='arithmetic RGB',
                spatial_border_excluded=5, mask_ssim='same SSIM map, valid-window centers within mask',
                resize=False, attacker_transport=False)


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha256(path):
    return digest(Path(path).read_bytes())


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    for attempt in range(8):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.1 * (attempt + 1))


def checked_image(path, expected_hash, mode):
    data = Path(path).read_bytes()
    actual = digest(data)
    if actual != expected_hash:
        raise ValueError(f'Hash mismatch: {path}: {actual} != {expected_hash}')
    with Image.open(io.BytesIO(data)) as image:
        return np.asarray(image.convert(mode)).copy()


def ssim_rgb_map(original_float64, perturbed_float64):
    """Return standard RGB-mean SSIM and its RGB-averaged spatial map."""
    score, channel_maps = structural_similarity(
        original_float64, perturbed_float64, data_range=1.0,
        win_size=11, gaussian_weights=True, sigma=1.5,
        use_sample_covariance=False, channel_axis=-1, full=True,
    )
    spatial_map = channel_maps.mean(axis=-1, dtype=np.float64)
    valid_mean = float(spatial_map[5:-5, 5:-5].mean(dtype=np.float64))
    if not np.isclose(score, valid_mean, atol=1e-13, rtol=0):
        raise ValueError('SSIM full scalar disagrees with valid spatial-map average')
    return float(score), spatial_map


def measure_arrays(original, perturbed, mask):
    if original.shape != perturbed.shape or original.ndim != 3 or original.shape[-1] != 3:
        raise ValueError('Native RGB shapes must match')
    if original.dtype != np.uint8 or perturbed.dtype != np.uint8:
        raise ValueError('Expected original decoded uint8 RGB data')
    if mask.shape != original.shape[:2] or mask.dtype != bool:
        raise ValueError('Mask must be native-resolution bool H x W')
    if min(mask.shape) < 11 or not mask.any():
        raise ValueError('Need an image at least 11x11 with a nonempty mask')
    if not np.array_equal(original[~mask], perturbed[~mask]):
        raise ValueError('Pixels outside the protected mask changed')
    valid_mask = mask[5:-5, 5:-5]
    valid_count = int(valid_mask.sum())
    if not valid_count:
        raise ValueError('Mask has no centers with a complete 11x11 SSIM window')
    x = original.astype(np.float64) / 255.0
    y = perturbed.astype(np.float64) / 255.0
    squared = np.square(y - x)
    mse_full = float(squared.mean(dtype=np.float64))
    mse_mask = float(squared[mask].mean(dtype=np.float64))
    mask_fraction = float(mask.mean(dtype=np.float64))
    if not np.isclose(mse_full, mask_fraction * mse_mask, atol=1e-14, rtol=1e-13):
        raise ValueError('MSE does not obey unchanged-exterior area decomposition')
    ssim_full, spatial_map = ssim_rgb_map(x, y)
    ssim_mask = float(spatial_map[5:-5, 5:-5][valid_mask].mean(dtype=np.float64))
    return dict(width=int(mask.shape[1]), height=int(mask.shape[0]),
                mask_fraction=mask_fraction, mask_pixels=int(mask.sum()),
                mse_full=mse_full, mse_mask=mse_mask,
                ssim_full=ssim_full, ssim_mask=ssim_mask,
                ssim_valid_mask_pixels=valid_count,
                exterior_pixels_unchanged=True,
                mse_area_identity_error=float(abs(mse_full - mask_fraction * mse_mask)))


def prepare_tasks(laplace_path, exponential_path, cases=None):
    manifests = {}
    hashes = {}
    for name, path in [('laplace', laplace_path), ('exponential', exponential_path)]:
        raw = Path(path).read_bytes()
        manifests[name] = json.loads(raw)
        hashes[str(Path(path).resolve())] = digest(raw)
        if not manifests[name].get('complete'):
            raise ValueError(f'Incomplete source manifest: {path}')
    lap = manifests['laplace']
    exp = manifests['exponential']
    expected_lap_hash = exp.get('source_manifest_sha256')
    if expected_lap_hash and expected_lap_hash != hashes[str(Path(laplace_path).resolve())]:
        raise ValueError('Exponential manifest was built from a different Laplace manifest')
    lcases = {c['image_id']: c for c in lap['cases']}
    ecases = {c['image_id']: c for c in exp['cases']}
    if len(lcases) != 200 or lcases.keys() != ecases.keys():
        raise ValueError('Expected identical 200-image cohorts')
    ljobs = {}
    for job in lap['jobs']:
        if job.get('draw_index') == 0 or job['condition'] == 'original':
            key = (job['image_id'], job['epsilon'])
            if key in ljobs:
                raise ValueError(f'Duplicate original/Laplace view: {key}')
            ljobs[key] = job
    ejobs = {}
    for job in exp['jobs']:
        if job.get('draw_index') == 0:
            key = (job['image_id'], job['epsilon'])
            if key in ejobs:
                raise ValueError(f'Duplicate exponential view: {key}')
            ejobs[key] = job
    tasks = []
    for image_id, c in ecases.items():
        other = lcases[image_id]
        for field in ['case', 'original_sha256', 'mask_sha256', 'size', 'mask_pixels']:
            if c[field] != other[field]:
                raise ValueError(f'Case provenance disagreement: {image_id}: {field}')
        if cases and c['case'] not in cases:
            continue
        jobs = []
        for mechanism, epsilons, source in [('original', [None], ljobs),
                                            ('laplace', [0, 2, 4, 6, 8, 10], ljobs),
                                            ('exponential', [0, 2, 4, 6, 8, 10], ejobs)]:
            for epsilon in epsilons:
                job = source[(image_id, epsilon)]
                jobs.append(dict(image_id=image_id, case=c['case'], draw_index=0,
                                 mechanism=mechanism, epsilon=epsilon,
                                 condition=job['condition'],
                                 source_path=str(Path(job['path']).resolve()), source_sha256=job['sha256'],
                                 original_path=str(Path(c['original_path']).resolve()), original_sha256=c['original_sha256'],
                                 mask_path=str(Path(c['mask_path']).resolve()), mask_sha256=c['mask_sha256'],
                                 source_manifest_draw_index=job.get('draw_index'),
                                 saved_masked_rmse=(job.get('utility') or {}).get('masked_rmse')))
        tasks.append(dict(case=c, jobs=jobs))
    if cases and set(cases) != {t['case']['case'] for t in tasks}:
        raise ValueError(f'Unknown requested case: {cases}')
    return tasks, hashes


def run_case(task):
    start = time.perf_counter()
    c = task['case']
    original = checked_image(c['original_path'], c['original_sha256'], 'RGB')
    mask_u8 = checked_image(c['mask_path'], c['mask_sha256'], 'L')
    if not np.all(np.isin(np.unique(mask_u8), [0, 255])):
        raise ValueError(f'Non-binary mask: {c["case"]}')
    mask = mask_u8 > 0
    if list(original.shape[1::-1]) != c['size'] or mask.shape != original.shape[:2]:
        raise ValueError(f'Native dimensions disagree with manifest: {c["case"]}')
    if int(mask.sum()) != c['mask_pixels']:
        raise ValueError(f'Mask area disagrees with manifest: {c["case"]}')
    rows, reused = [], 0
    for job in task['jobs']:
        # Read/hash every file even when resuming; no resize or JPEG transport.
        view = checked_image(job['source_path'], job['source_sha256'], 'RGB')
        fingerprint = digest(canonical(dict(job=job, computation=task['computation_fingerprint'])))
        cache_path = Path(task['cache_dir']) / f'{fingerprint}.json'
        row = None
        if cache_path.exists():
            saved = json.loads(cache_path.read_text(encoding='utf-8'))
            if saved.get('complete') and saved.get('fingerprint') == fingerprint:
                candidate = saved['row']
                if saved.get('row_sha256') == digest(canonical(candidate)):
                    row = candidate
                    reused += 1
        if row is None:
            row = dict(job)
            row.update(measure_arrays(original, view, mask))
            expected_rmse = job['saved_masked_rmse']
            row['saved_masked_rmse_error'] = None
            if expected_rmse is not None:
                error = abs(float(np.sqrt(row['mse_mask'])) - expected_rmse)
                if error > 1e-12:
                    raise ValueError(f'Saved RMSE disagreement: {c["case"]}: {error}')
                row['saved_masked_rmse_error'] = error
            atomic_json(cache_path, dict(complete=True, fingerprint=fingerprint,
                                        row_sha256=digest(canonical(row)), row=row))
        rows.append(row)
    return dict(case=c['case'], image_id=c['image_id'], rows=rows, reused=reused,
                elapsed_seconds=time.perf_counter() - start)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--laplace-manifest', type=Path, default=DEFAULT_LAPLACE)
    parser.add_argument('--exponential-manifest', type=Path, default=DEFAULT_EXPONENTIAL)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--cases', nargs='+')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 4:
        parser.error('workers must be between 1 and 4')
    start = time.perf_counter()
    tasks, input_hashes = prepare_tasks(args.laplace_manifest, args.exponential_manifest, args.cases)
    versions = dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                    skimage=skimage.__version__, pillow=PIL.__version__)
    code_hash = sha256(__file__)
    fingerprint = digest(canonical(dict(settings=SETTINGS, versions=versions, code_sha256=code_hash)))
    args.out.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        task.update(cache_dir=str((args.out / 'cache').resolve()), computation_fingerprint=fingerprint)
    total = len(tasks) * 13
    print(json.dumps(dict(event='start', images=len(tasks), views=total, workers=args.workers,
                          draw_index=0, settings=SETTINGS)), flush=True)
    results = {}
    reused = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_case, task): task['case']['case'] for task in tasks}
        for future in as_completed(futures):
            result = future.result()
            results[result['image_id']] = result
            reused += result['reused']
            progress = dict(event='progress', complete_images=len(results), total_images=len(tasks),
                            complete_views=len(results) * 13, total_views=total,
                            case=result['case'], case_seconds=result['elapsed_seconds'],
                            elapsed_seconds=time.perf_counter() - start, cached_views=reused)
            atomic_json(args.out / 'progress.json', progress)
            print(json.dumps(progress), flush=True)
    rows = [r for task in tasks for r in results[task['case']['image_id']]['rows']]
    if len(rows) != total:
        raise ValueError('Incomplete output row count')
    unique = {(r['image_id'], r['mechanism'], r['epsilon'], r['draw_index']) for r in rows}
    if len(unique) != total:
        raise ValueError('Duplicate metric identities')
    output = args.out / 'utility_metrics.jsonl'
    temporary = output.with_suffix('.jsonl.tmp')
    temporary.write_text(''.join(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n' for r in rows), encoding='utf-8')
    os.replace(temporary, output)
    summary = dict(complete=True, partial=bool(args.cases), images=len(tasks), views=total,
                   draw_indices=[0], originals=len(tasks), laplace_views=len(tasks) * 6,
                   exponential_views=len(tasks) * 6, cached_views=reused,
                   input_manifest_hashes=input_hashes, code_sha256=code_hash,
                   settings=SETTINGS, versions=versions, computation_fingerprint=fingerprint,
                   output_path=str(output.resolve()), output_sha256=sha256(output),
                   all_source_reference_and_mask_hashes_verified=True,
                   all_native_shapes_verified=True, all_mask_exteriors_unchanged=True,
                   max_mse_area_identity_error=max(r['mse_area_identity_error'] for r in rows),
                   max_saved_rmse_error=max((r['saved_masked_rmse_error'] or 0) for r in rows),
                   original_metrics_identity=all(r['mse_full'] == 0 and r['mse_mask'] == 0 and r['ssim_full'] == 1 and r['ssim_mask'] == 1 for r in rows if r['mechanism'] == 'original'),
                   elapsed_seconds=time.perf_counter() - start,
                   completed_utc=datetime.now(timezone.utc).isoformat(),
                   notes=['Original rows use analysis draw_index=0; source originals have no random draw.',
                          'Limits retain epsilon=0 and explicit original condition names; epsilon=None is only original.',
                          'Protected-region SSIM averages valid-window centers inside mask; windows may include unchanged context.',
                          'No resizing, attacker transport, posterior inference, or noise resampling.'])
    atomic_json(args.out / 'computation_summary.json', summary)
    print(json.dumps(dict(event='complete', **summary)), flush=True)


if __name__ == '__main__':
    main()
