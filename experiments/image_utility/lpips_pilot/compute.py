"""Native-resolution LPIPS on frozen historical10 or full200 draw-0 inputs."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE / '_deps'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
from PIL import Image

EPSILONS = (2, 4, 6, 8, 10)
UTILITY = ROOT / 'output/reports/image_utility_seed0_20260917/utility_metrics.jsonl'
COHORT = ROOT / 'experiments/pixel_laplace_pilot/runs/ten_image3_20260912/dense_epsilon_2_10/manifest/manifest.json'
FULL_COHORT = ROOT / 'experiments/pixel_laplace_pilot/runs/effective200_20260915/generation/manifest.json'
DEFAULT_OUTPUT = ROOT / 'output/reports/image_utility_lpips10_draw0_20260917'
FULL_OUTPUT = ROOT / 'output/reports/image_utility_lpips200_draw0_20260917'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')
    temp.replace(path)


def select_records(rows, historical, expected_images=10):
    """Select by a pre-existing cohort, never by any utility outcome."""
    cases = {r['case']: r for r in historical['cases']}
    if (len(cases) != expected_images or len(historical['cases']) != expected_images
            or len({r['image_id'] for r in cases.values()}) != expected_images
            or not historical['complete']):
        raise ValueError('Expected a complete cohort of %d distinct images' % expected_images)
    order = [c for c in ['statue', 'tram', 'stone_column'] if c in cases]
    order += [c for c in cases if c not in order]
    selected = [dict(r) for r in rows if r['case'] in cases and r['draw_index'] == 0
                and (r['mechanism'] == 'original' or
                     (r['mechanism'] in ('laplace', 'exponential') and r['epsilon'] in EPSILONS))]
    keys = [(r['image_id'], r['draw_index'], r['mechanism'], r['epsilon']) for r in selected]
    expected_rows = expected_images * 11
    if len(selected) != expected_rows or len(set(keys)) != expected_rows:
        raise ValueError('Expected %d unique original and noisy views' % expected_rows)
    wanted = {('original', None)} | {(m, e) for m in ('laplace', 'exponential') for e in EPSILONS}
    for case, historic in cases.items():
        case_rows = [r for r in selected if r['case'] == case]
        if {(r['mechanism'], r['epsilon']) for r in case_rows} != wanted:
            raise ValueError('Incomplete epsilon/method coverage: ' + case)
        for row in case_rows:
            for field in ('image_id', 'original_sha256', 'mask_sha256'):
                if row[field] != historic[field]:
                    raise ValueError('Historical cohort mismatch: ' + case + '/' + field)
    mechanism_order = {'original': 0, 'laplace': 1, 'exponential': 2}
    selected.sort(key=lambda r: (order.index(r['case']), mechanism_order[r['mechanism']], r['epsilon'] or 0))
    return selected, order


def load_checked(path, expected, mode):
    if sha256(path) != expected:
        raise ValueError('Input hash mismatch: ' + str(path))
    with Image.open(path) as image:
        return np.array(image.convert(mode), copy=True)


def rgb_tensor(rgb, device):
    import torch
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError('Expected native uint8 RGB')
    # The official LPIPS normalize=True path converts [0,1] to [-1,1].
    return torch.from_numpy(rgb.copy()).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0


def model_score(model, a, b, normalize=True):
    import torch
    with torch.inference_mode():
        value, layers = model(a, b, normalize=normalize, retPerLayer=True)
    scalar = float(value.item())
    layer_values = [float(v.item()) for v in layers]
    if not np.isfinite(scalar) or scalar < -1e-6 or not np.isclose(sum(layer_values), scalar, atol=1e-6, rtol=1e-6):
        raise ValueError('Invalid LPIPS result or layer aggregation')
    return scalar, layer_values


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--cohort', choices=('historical10', 'full200'), default='historical10')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    import torch
    import torchvision
    import lpips

    device = 'cuda' if args.device == 'auto' and torch.cuda.is_available() else args.device
    if device == 'auto':
        device = 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)

    rows = [json.loads(s) for s in UTILITY.read_text(encoding='utf8').splitlines() if s.strip()]
    cohort_path = FULL_COHORT if args.cohort == 'full200' else COHORT
    expected_images = 200 if args.cohort == 'full200' else 10
    historical = json.loads(cohort_path.read_text(encoding='utf8'))
    selected, case_order = select_records(rows, historical, expected_images)
    output = (args.output or (FULL_OUTPUT if args.cohort == 'full200' else DEFAULT_OUTPUT)).resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'selected_inputs.json', {'cohort_file': str(cohort_path), 'cohort_sha256': sha256(cohort_path),
               'utility_source': str(UTILITY), 'utility_source_sha256': sha256(UTILITY),
               'selection': 'Exactly the pre-existing %s cohort; display order only changed' % args.cohort,
               'case_order': case_order, 'records': selected})

    model = lpips.LPIPS(net='alex', version='0.1', pretrained=True, pnet_rand=False,
                        pnet_tune=False, spatial=False, eval_mode=True, verbose=False).eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    linear = Path(lpips.__file__).resolve().parent / 'weights/v0.1/alex.pth'
    backbone = Path(torch.hub.get_dir()) / 'checkpoints/alexnet-owt-7be5be79.pth'
    expected_backbone = '7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02'
    expected_linear = 'df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0'
    assert sha256(backbone) == expected_backbone and sha256(linear) == expected_linear
    run = {'status': 'running', 'started_utc': datetime.now(timezone.utc).isoformat(),
           'python': sys.version, 'executable': sys.executable, 'torch': torch.__version__,
           'torchvision': torchvision.__version__, 'lpips_package': importlib.metadata.version('lpips'),
           'numpy': np.__version__, 'device': device,
           'gpu': torch.cuda.get_device_name(0) if device == 'cuda' else None,
           'metric': 'Standard scalar LPIPS-AlexNet v0.1, whole image, lower is better',
           'settings': {'native_resolution': True, 'resize': False, 'mask_crop': False,
                        'input_rgb_range': [0, 1], 'normalize': True, 'dtype': 'float32',
                        'amp': False, 'tf32': False, 'eval_mode': True, 'batch_size': 1,
                        'deterministic_algorithms': True, 'draw_index': 0},
           'reference': 'Each exact original image',
           'backbone_sha256': expected_backbone, 'lpips_linear_sha256': expected_linear,
           'compute_code_sha256': sha256(__file__), 'utility_source_sha256': sha256(UTILITY),
           'cohort': args.cohort, 'cohort_path': str(cohort_path), 'cohort_sha256': sha256(cohort_path),
           'n_images': expected_images, 'expected_rows': len(selected), 'epsilons': list(EPSILONS),
           'case_order': case_order, 'mse_ssim': 'Reused frozen native-pixel measurements; all input hashes rechecked'}
    write_json(output / 'run_info.json', run)
    (output / 'compute_snapshot.py').write_bytes(Path(__file__).read_bytes())

    # Real-image identity, symmetry, normalization and CPU/CUDA agreement checks.
    first = selected[0]
    altered = next(r for r in selected if r['case'] == first['case'] and r['mechanism'] == 'laplace' and r['epsilon'] == 2)
    a = rgb_tensor(load_checked(first['original_path'], first['original_sha256'], 'RGB'), device)
    b = rgb_tensor(load_checked(altered['source_path'], altered['source_sha256'], 'RGB'), device)
    same = model_score(model, a, a)[0]
    forward = model_score(model, a, b)[0]
    reverse = model_score(model, b, a)[0]
    explicit = model_score(model, 2*a-1, 2*b-1, normalize=False)[0]
    if abs(same) > 1e-7 or abs(forward-reverse) > 1e-6 or abs(forward-explicit) > 1e-6:
        raise ValueError('LPIPS preflight failed')
    checks = {'identity': same, 'symmetry_error': abs(forward-reverse),
              'normalization_error': abs(forward-explicit), 'first_real_distortion': forward}
    if device == 'cuda':
        model.to('cpu')
        cpu_score = model_score(model, a.cpu(), b.cpu())[0]
        checks['cpu_cuda_absolute_error'] = abs(cpu_score-forward)
        if checks['cpu_cuda_absolute_error'] > 1e-5:
            raise ValueError('CPU and CUDA disagree beyond 1e-5')
        model.to(device)
    write_json(output / 'preflight_checks.json', checks)
    del a, b

    results = []
    started = time.perf_counter()
    for case in case_order:
        case_rows = [r for r in selected if r['case'] == case]
        first = case_rows[0]
        original = load_checked(first['original_path'], first['original_sha256'], 'RGB')
        mask_image = load_checked(first['mask_path'], first['mask_sha256'], 'L')
        if not np.isin(mask_image, [0, 255]).all():
            raise ValueError('Non-binary mask')
        mask = mask_image > 0
        if original.shape[:2] != (first['height'], first['width']) or mask.shape != original.shape[:2]:
            raise ValueError('Native input dimensions differ')
        if not np.isclose(mask.mean(), first['mask_fraction'], rtol=0, atol=1e-12):
            raise ValueError('Protected-area fraction differs')
        reference = rgb_tensor(original, device)
        for row in case_rows:
            image = load_checked(row['source_path'], row['source_sha256'], 'RGB')
            if image.shape != original.shape or not np.array_equal(image[~mask], original[~mask]):
                raise ValueError('Image shape or unprotected pixels changed')
            inp = rgb_tensor(image, device)
            if device == 'cuda': torch.cuda.synchronize()
            t0 = time.perf_counter()
            score, layers = model_score(model, reference, inp)
            if device == 'cuda': torch.cuda.synchronize()
            if row['mechanism'] == 'original' and abs(score) > 1e-7:
                raise ValueError('Original self-comparison is not zero')
            result = dict(row, lpips_full=score, lpips_per_layer=layers, lpips_seconds=time.perf_counter()-t0)
            results.append(result)
            del inp
        # Replace a complete, valid JSONL prefix after each image; never append duplicates.
        text = ''.join(json.dumps(r, ensure_ascii=False, allow_nan=False)+'\n' for r in results)
        (output / 'lpips_metrics.jsonl.tmp').write_text(text, encoding='utf8')
        (output / 'lpips_metrics.jsonl.tmp').replace(output / 'lpips_metrics.jsonl')
        write_json(output / 'progress.json', {'completed_images': len(results)//11, 'rows': len(results),
                                            'elapsed_seconds': time.perf_counter()-started})
        print('%d/%d images, %d/%d views: %s' % (len(results)//11, expected_images, len(results), len(selected), case), flush=True)
        del reference

    with (output / 'lpips_metrics.csv').open('w', newline='', encoding='utf8') as stream:
        fields = [k for k in results[0] if k != 'lpips_per_layer']
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(results)
    run.update(status='complete', completed_utc=datetime.now(timezone.utc).isoformat(), n_rows=len(results),
               elapsed_seconds=time.perf_counter()-started,
               result_sha256=sha256(output / 'lpips_metrics.jsonl'),
               csv_sha256=sha256(output / 'lpips_metrics.csv'), preflight=checks)
    if device == 'cuda': run['peak_gpu_memory_mib'] = torch.cuda.max_memory_allocated()/1024**2
    write_json(output / 'run_info.json', run)
    print(json.dumps({'complete': True, 'output': str(output), 'rows': len(results),
                      'elapsed_seconds': run['elapsed_seconds']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
