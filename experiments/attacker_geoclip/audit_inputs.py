"""CPU audit of shared outer exposure and a nearest-neighbor crop geometry proxy.

This does not load either attacker. Full completion requires all 2,600 GeoCLIP
caches; --allow-partial records the exact scored subset without a full marker.
"""
import argparse
import base64
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np
from PIL import Image

FIELDS = ['file_sha256', 'score_size', 'rgb_sha256', 'jpeg_transport_sha256']
ROOT = Path(__file__).resolve().parents[2]


def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def digest(value): return hashlib.sha256(value).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError('Input audit failed: ' + reason)


def outer_metadata(job):
    """Independent reconstruction of GeoRanker's non-native image exposure."""
    file_hash = sha(job['path'])
    require(file_hash == job['sha256'], 'source image bytes changed: ' + job['key'])
    with Image.open(job['path']) as source:
        resized = source.resize(tuple(job['score_size']), Image.Resampling.BICUBIC).convert('RGB')
    buffer = io.BytesIO(); resized.convert('RGB').save(buffer, format='JPEG', quality=90)
    jpeg = buffer.getvalue()
    transport = 'data:image/jpeg;base64,' + base64.b64encode(jpeg).decode()
    with Image.open(io.BytesIO(jpeg)) as encoded:
        decoded = encoded.convert('RGB')
        decoded_hash = digest(decoded.tobytes())
    return dict(file_sha256=file_hash, score_size=job['score_size'], rgb_sha256=digest(resized.tobytes()),
                jpeg_transport_sha256=digest(transport.encode()), jpeg_bytes_sha256=digest(jpeg),
                transport_rgb_sha256=decoded_hash)


def compare_fields(expected, actual, key):
    for field in FIELDS:
        require(field in actual and actual[field] == expected[field], key + ': ' + field + ' differs')


def crop_geometry(score_size, shortest_edge=224, crop_size=(224, 224)):
    """Slow CLIP processor geometry: truncate long edge, then center with floor."""
    width, height = score_size
    require(width > 0 and height > 0 and shortest_edge > 0, 'nonpositive geometry')
    if width <= height:
        resized = [shortest_edge, int(shortest_edge * height / width)]
    else:
        resized = [int(shortest_edge * width / height), shortest_edge]
    crop_width, crop_height = crop_size
    require(resized[0] >= crop_width and resized[1] >= crop_height, 'unexpected padded native crop')
    left = (resized[0] - crop_width) // 2; top = (resized[1] - crop_height) // 2
    return resized, [left, top, left + crop_width, top + crop_height]


def mask_proxy(mask, score_size, shortest_edge=224, crop_size=(224, 224)):
    """Geometry only; nearest masks do not model BICUBIC/JPEG signal spread."""
    mask = np.asarray(mask, bool)
    resized_size, crop_box = crop_geometry(score_size, shortest_edge, crop_size)
    raster = Image.fromarray(mask.astype(np.uint8) * 255)
    external = raster.resize(tuple(score_size), Image.Resampling.NEAREST)
    native = external.resize(tuple(resized_size), Image.Resampling.NEAREST)
    cropped = native.crop(tuple(crop_box))
    external_count = int((np.asarray(external) > 0).sum())
    before_count = int((np.asarray(native) > 0).sum())
    after_count = int((np.asarray(cropped) > 0).sum())
    return dict(original_mask_pixels=int(mask.sum()), external_score_size=list(score_size),
        external_nearest_mask_pixels=external_count, native_resized_size=resized_size, native_crop_box=crop_box,
        native_resized_mask_pixels=before_count, native_cropped_mask_pixels=after_count,
        fraction_resized_mask_retained=after_count / before_count if before_count else None,
        fraction_native_crop_protected=after_count / (crop_size[0] * crop_size[1]),
        vanished_before_crop=before_count == 0, vanished_after_crop=after_count == 0)


def audit(run, allow_partial=False):
    run = Path(run).resolve(); manifest_path = run / 'manifest.json'; gen = read(manifest_path)
    require(gen.get('complete') is True and gen['draw_indices'] == [0], 'wrong input manifest scope')
    require(len(gen['cases']) == 200 and len(gen['jobs']) == 2600, 'expected full 200 / 2600 source scope')
    source = Path(gen['source_run']); old_generation_path = Path(gen['source_generation_path'])
    require(sha(old_generation_path) == gen['source_generation_sha256'], 'source generation changed')
    old_generation = read(old_generation_path)
    require(gen['cases'] == old_generation['cases'], 'source cue/case metadata changed')
    require(gen['gallery_sha256'] == old_generation['gallery_sha256'] == sha(gen['gallery_path']), 'candidate gallery changed')
    require(len(read(gen['gallery_path'])) == 132, 'expected 132 labels before geometry merge')
    old_index_path = source / 'scoring/index.json'; old_index = read(old_index_path)
    old_done = read(source / 'scoring/completion.json')
    require(old_done.get('complete') is True and old_done['index_sha256'] == sha(old_index_path), 'source exponential index incomplete or changed')
    old_records = {j['key']: j for j in old_generation['reused_jobs']}
    old_records.update(old_index)
    jobs = {job['key']: job for job in gen['jobs']}
    require(len(jobs) == 2600 and set(jobs) == set(old_records), 'old/new exposure sets differ')
    scoring_path = run / 'scoring/manifest.json'
    require(scoring_path.is_file(), 'GeoCLIP native preprocessing manifest is not available yet')
    scoring = read(scoring_path)
    require(scoring['generation_sha256'] == sha(manifest_path), 'scoring input manifest drift')
    native = scoring['instrument']['native_preprocessing']
    config = native['native_preprocessor']
    require(native.get('use_fast') is False and config.get('do_resize', True) and config.get('do_center_crop', True),
            'crop proxy requires the frozen slow CLIP resize and center crop')
    size = config.get('size', 224); edge = size['shortest_edge'] if isinstance(size, dict) else size
    crop = config.get('crop_size', 224)
    crop_size = (crop['width'], crop['height']) if isinstance(crop, dict) else (crop, crop)
    require(edge == 224 and crop_size == (224, 224), 'expected native 224-pixel CLIP geometry')
    index_path = run / 'scoring/index.json'
    index_bytes = index_path.read_bytes() if index_path.exists() else b'{}'
    index = json.loads(index_bytes.decode('utf-8-sig'))
    require(set(index) <= set(jobs), 'unknown GeoCLIP scoring keys')
    marker_path = run / 'scoring/completion.json'
    complete = len(index) == 2600 and marker_path.is_file()
    if complete:
        marker = read(marker_path)
        require(marker.get('complete') is True and marker['views'] == 2600 and
                marker['index_sha256'] == digest(index_bytes), 'GeoCLIP completion/index mismatch')
    require(complete or allow_partial, f'GeoCLIP scoring incomplete: {len(index)}/2600; use --allow-partial for a labeled subset audit')
    rows = []
    for number, (key, job) in enumerate(jobs.items(), 1):
        old_item = old_records[key]
        require(Path(old_item['path']).resolve() == Path(job['path']).resolve() and old_item['score_size'] == job['score_size'],
                'old/new file or external resize differs: ' + key)
        require(sha(old_item['cache_path']) == old_item['cache_sha256'], 'old cache hash changed: ' + key)
        old_record = read(old_item['cache_path']); require(old_record.get('complete') is True, 'old posterior incomplete: ' + key)
        rebuilt = outer_metadata(job); compare_fields(rebuilt, old_record['input'], 'GeoRanker/' + key)
        row = dict(key=key, case=job['case'], condition=job['condition'], draw_index=job['draw_index'],
            epsilon=job['epsilon'], source_image_sha256=job['sha256'],
            old_cache_path=old_item['cache_path'], old_cache_sha256=old_item['cache_sha256'],
            outer_exposure=rebuilt, geoclip_compared=key in index)
        if key in index:
            item = index[key]
            require(all(item.get(field) == job[field] for field in ['key', 'case', 'path', 'sha256', 'score_size', 'epsilon', 'draw_index']),
                    'new index/job mismatch: ' + key)
            require(sha(item['cache_path']) == item['cache_sha256'], 'new cache hash changed: ' + key)
            record = read(item['cache_path'])
            require(record.get('complete') is True and record.get('attacker') == 'geoclip', 'wrong/incomplete GeoCLIP cache: ' + key)
            require(record['instrument'] == scoring['instrument'], 'native instrument drift: ' + key)
            compare_fields(old_record['input'], record['input'], 'GeoCLIP-vs-GeoRanker/' + key)
            for field in ['jpeg_bytes_sha256', 'transport_rgb_sha256']:
                require(record['input'].get(field) == rebuilt[field], 'JPEG decode metadata mismatch: ' + key)
            require(record['input'].get('native_tensor_shape') == [3, 224, 224] and
                    bool(record['input'].get('native_tensor_sha256')), 'native tensor evidence missing: ' + key)
            row.update(new_cache_path=item['cache_path'], new_cache_sha256=item['cache_sha256'],
                       native_tensor_sha256=record['input']['native_tensor_sha256'])
        rows.append(row)
        if number % 500 == 0:
            print(f'Exposure audit {number}/2600 source views; {len(index)} GeoCLIP caches in snapshot', flush=True)
    masks = []
    for case in gen['cases']:
        require(sha(case['mask_path']) == case['mask_sha256'], 'mask bytes changed: ' + case['case'])
        with Image.open(case['mask_path']) as im:
            mask = np.asarray(im.convert('L')) > 0
        require(int(mask.sum()) == case['mask_pixels'], 'mask count changed: ' + case['case'])
        masks.append(dict(case=case['case'], image_id=case['image_id'], mask_sha256=case['mask_sha256'],
                          **mask_proxy(mask, case['score_size'], edge, crop_size)))
    retained = np.asarray([m['fraction_resized_mask_retained'] for m in masks if m['fraction_resized_mask_retained'] is not None])
    result = dict(complete=complete, partial=not complete, audit_passed=True, images=200,
        source_views=2600, reconstructed_old_exposures_verified=2600, geoclip_exposures_compared=len(index),
        missing_geoclip_views=2600 - len(index), compared_fields=FIELDS,
        all_compared_outer_exposures_identical=True, native_tensors_compared_across_attackers=False,
        snapshot_index_sha256=digest(index_bytes), manifest_sha256=sha(manifest_path), scoring_manifest_sha256=sha(scoring_path),
        old_exponential_index_sha256=sha(old_index_path), source_generation_sha256=sha(old_generation_path),
        source_script_path=str(Path(__file__).resolve()), source_script_sha256=sha(__file__),
        native_preprocessing=native, created_utc=datetime.now(timezone.utc).isoformat(), exposure_evidence=rows,
        native_crop_geometric_proxy=dict(
            description='Nearest-neighbor binary mask mapping through the shared external score_size resize, then the frozen native shortest-edge resize and center crop. This is a geometric proxy only.',
            limitation='Does not model BICUBIC/JPEG signal spread, interpolation attenuation, CLIP receptive fields, or actual information removal. Native image normalization is not a geometric mask operation.',
            denominator='Number of protected pixels in the nearest-neighbor native resized mask before center crop; no denominator gives null retention.',
            configurations_verified_against_scoring_manifest=True, masks=masks,
            summary=dict(images=200, images_with_any_crop_loss=sum(m['fraction_resized_mask_retained'] is not None and m['fraction_resized_mask_retained'] < 1 for m in masks),
                masks_vanished_before_crop=sum(m['vanished_before_crop'] for m in masks), masks_vanished_after_crop=sum(m['vanished_after_crop'] for m in masks),
                retained_fraction_min=float(retained.min()), retained_fraction_median=float(np.median(retained)), retained_fraction_mean=float(retained.mean()))))
    out = run / 'audit/input_equivalence.json'; out.parent.mkdir(exist_ok=True)
    temporary = out.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(out)
    print(json.dumps({key: result[key] for key in ['complete', 'partial', 'source_views', 'geoclip_exposures_compared', 'missing_geoclip_views']}), flush=True)
    print('Saved ' + str(out), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args(); audit(args.run, args.allow_partial)


if __name__ == '__main__': main()
