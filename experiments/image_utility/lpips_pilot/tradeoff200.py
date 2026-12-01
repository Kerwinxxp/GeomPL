"""Join measured LPIPS to frozen GeoRanker mPL and plot shared references."""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from belief_elicit.geometry import build_geometry

OUT = ROOT / 'output/reports/image_utility_lpips200_draw0_20260917'
UTILITY = ROOT / 'output/reports/image_utility_seed0_20260917'
MPL = ROOT / 'experiments/pixel_exponential_pilot/runs/effective200_seed0_20260917/analysis/metrics.jsonl'
GALLERY = ROOT / 'data/im2gps3k_effective200_20260915/gallery.json'
EPS = [2, 4, 6, 8, 10]
REFS = ['laplace_limit', 'exponential_uniform_limit']
METHODS = ['laplace', 'exponential']
COLORS = {'laplace': '#187D8D', 'exponential': '#BC833C', 'original': '#77818B'}
LABELS = {'laplace': 'Laplace', 'exponential': 'Exponential', 'original': 'Original'}
MARKERS = {'laplace': 'o', 'exponential': 's', 'original': 'D'}


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row):
    return row['image_id'], row['draw_index'], row['mechanism'], row['epsilon']


def join():
    lpips_path = OUT / 'lpips_metrics.jsonl'
    lpips = read_rows(lpips_path)
    assert len(lpips) == 2200
    index = {key(r): r for r in lpips}
    assert len(index) == 2200 and {r['draw_index'] for r in lpips} == {0}
    ids = sorted({r['image_id'] for r in lpips})
    assert len(ids) == 200
    conditions = [('original', None)] + [(m, e) for m in METHODS for e in EPS]
    assert set(index) == {(iid, 0, m, e) for iid in ids for m, e in conditions}
    metric_index = {(r['reference'], key(r)): r for r in read_rows(MPL)}
    cached = read_rows(UTILITY / 'utility_mpl_joined.jsonl')
    selected = [r for r in cached if r['attacker'] == 'GeoRanker' and key(r) in index]
    assert len(selected) == 4400
    seen = set()
    joined = []
    for row in selected:
        k = key(row)
        mk = row['reference'], k
        assert mk not in seen and row['reference'] in REFS
        seen.add(mk)
        native = index[k]
        for field in ['case', 'condition', 'source_path', 'source_sha256', 'original_path',
                      'original_sha256', 'mask_path', 'mask_sha256', 'mse_full', 'ssim_full']:
            assert native[field] == row[field], (k, field)
        original_metric = metric_index[mk]
        assert all(row[field] == value for field, value in original_metric.items())
        suffix = 'draw_0_pixel_limit' if row['reference'] == REFS[0] else 'draw_0_exponential_limit'
        assert row['reference_key'] == row['case'] + '/' + suffix
        assert row['posterior_key'] == row['case'] + '/' + row['condition']
        assert 0 <= row['pair_mean'] <= row['pair_max']
        assert np.isfinite([native['lpips_full'], row['pair_mean'], row['pair_max']]).all()
        joined.append({**row, 'lpips_full': native['lpips_full']})
    assert seen == {(ref, k) for ref in REFS for k in index}
    gallery = json.loads(GALLERY.read_text(encoding='utf-8'))
    _, locations, _ = build_geometry(gallery, merge_km=2.)
    geometry = {'belief_labels': len(gallery), 'merged_locations': len(locations),
                'unordered_pairs': len(locations) * (len(locations) - 1) // 2,
                'merge_km': 2.}
    assert geometry == dict(belief_labels=132, merged_locations=131, unordered_pairs=8515, merge_km=2.)
    groups = []
    for reference in REFS:
        for method, epsilon in conditions:
            values = [r for r in joined if r['reference'] == reference and
                      r['mechanism'] == method and r['epsilon'] == epsilon]
            assert len(values) == 200
            groups.append(dict(reference=reference, mechanism=method, epsilon=epsilon,
                               images=200, **{field: float(np.mean([r[field] for r in values]))
                               for field in ['lpips_full', 'pair_mean', 'pair_max']}))
    summary = dict(complete=True, images=200, joined_rows=len(joined), draw_index=0,
                   epsilons=EPS, attacker='GeoRanker', geometry=geometry,
                   aggregation='Equal weight for each image; original and every condition have the same 200 images.',
                   utility_reference='Exact original RGB image; native saved resolution; LPIPS AlexNet v0.1.',
                   privacy_reference='Within each panel, both methods and original use the same indicated draw-0 limit image.',
                   mpl_units='nats / 1,000 km',
                   mpl_formula='1000 * abs(log(q_i/p_i) - log(q_j/p_j)) / haversine_distance_km(i,j)',
                   pair_mean='Mean over city pairs within each image, then mean over images.',
                   pair_max='Maximum over city pairs within each image, then mean over images.',
                   groups=groups, hashes={str(p): sha(p) for p in
                   [lpips_path, MPL, GALLERY, UTILITY / 'utility_mpl_joined.jsonl', Path(__file__)]})
    return joined, summary


def plot(summary):
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'],
                         'font.size': 10, 'axes.labelsize': 10, 'axes.titlesize': 11,
                         'xtick.labelsize': 9, 'ytick.labelsize': 9, 'pdf.fonttype': 42,
                         'text.color': '#233D4A', 'axes.labelcolor': '#233D4A',
                         'axes.edgecolor': '#B7C1C8', 'axes.linewidth': .7,
                         'grid.color': '#E7EBEE', 'grid.linewidth': .7,
                         'legend.frameon': False})
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.7), sharex=True, sharey='row')
    for col, ref in enumerate(REFS):
        for row, metric in enumerate(['pair_mean', 'pair_max']):
            ax = axes[row, col]
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(True, zorder=0)
            for method in METHODS:
                points = [next(g for g in summary['groups'] if g['reference'] == ref and
                               g['mechanism'] == method and g['epsilon'] == e) for e in EPS]
                xs, ys = [g['lpips_full'] for g in points], [g[metric] for g in points]
                ax.plot(xs, ys, color=COLORS[method], marker=MARKERS[method], ms=5,
                        lw=1.8, label=LABELS[method], zorder=3)
                for e, x, y in zip(EPS, xs, ys):
                    # Distinct sides keep labels separate near crossing curves.
                    offset = (5, 8) if method == 'laplace' else (-9, -11)
                    ax.annotate(str(e), (x, y), xytext=offset, textcoords='offset points',
                                fontsize=8, color=COLORS[method],
                                ha='left' if method == 'laplace' else 'right')
            original = next(g for g in summary['groups'] if g['reference'] == ref and
                            g['mechanism'] == 'original')
            ax.scatter([0], [original[metric]], marker='D', s=34, color=COLORS['original'], zorder=4)
            ax.annotate('Original', (0, original[metric]), xytext=(7, -2),
                        textcoords='offset points', va='center', fontsize=9, color=COLORS['original'])
            ax.set_xlim(left=-.015)
            ax.set_ylim(bottom=0)
            ax.margins(x=.12, y=.14)
            if row == 0:
                ax.set_title(['Shared Laplace-limit reference', 'Shared uniform-RGB-limit reference'][col], pad=13)
            if col == 0:
                name = 'Mean-pair mPL' if metric == 'pair_mean' else 'Maximum-pair mPL'
                ax.set_ylabel(name + ' ↓\n(nats / 1,000 km)', labelpad=9)
            if row == 1:
                ax.set_xlabel('Whole-image LPIPS ↓', labelpad=8)
    handles = [Line2D([0], [0], color=COLORS[m], marker=MARKERS[m], lw=1.8,
                      label=LABELS[m]) for m in METHODS]
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(.965, .977), ncol=2,
               handlelength=2., columnspacing=1.6)
    fig.text(.078, .965, 'Privacy and visual fidelity', fontsize=17, weight='bold')
    fig.text(.078, .929, '200 im2gps3k images  |  GeoRanker  |  Default draw 0', fontsize=10, color='#667580')
    fig.text(.078, .040, 'Lower left is preferable. Point labels: noise ε. Points: means over the same 200 images.',
             fontsize=9, color='#667580')
    fig.text(.078, .018, 'Both methods share the reference within each column. Lines connect measured settings; no matched-privacy claim.',
             fontsize=8.5, color='#667580')
    fig.subplots_adjust(left=.095, right=.975, bottom=.125, top=.865, hspace=.24, wspace=.19)
    for ext in ['png', 'pdf']:
        fig.savefig(OUT / ('04_privacy_utility.' + ext), dpi=260, facecolor='white', bbox_inches='tight')
    plt.close(fig)


def save(joined, summary):
    fields = ['image_id', 'case', 'draw_index', 'mechanism', 'epsilon', 'attacker', 'reference',
              'lpips_full', 'pair_mean', 'pair_max', 'posterior_key', 'reference_key',
              'source_path', 'source_sha256', 'original_path', 'original_sha256', 'mask_path', 'mask_sha256']
    with (OUT / 'lpips_mpl_joined.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader(); writer.writerows(joined)
    (OUT / 'tradeoff_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    shutil.copy2(__file__, OUT / 'tradeoff200_snapshot.py')
    lines = ['# LPIPS–mPL trade-off: 200 images', '',
             'All points use the same 200 im2gps3k images, saved draw 0, and ε = 2, 4, 6, 8, 10. No images or posteriors were regenerated.', '',
             '- X axis: whole-image LPIPS AlexNet v0.1 relative to the exact original RGB image; lower means greater visual fidelity.',
             '- Y axis: empirical GeoRanker mPL relative to the stated limit image; lower means less belief change from that reference.',
             '- Top row: mean over city pairs, then mean over images. Bottom row: maximum city pair per image, then mean over images.',
             '- Left column: shared Laplace clipping limit, with binary RGB endpoints in the protected regions.',
             '- Right column: shared finite-RGB exponential limit, with uniformly sampled channel values in those regions.',
             '- Within each column, original and both mechanisms use exactly the same reference for each image. Neither reference is a uniform distribution over cities.', '',
             'The frozen candidate space has 132 city labels, merged at 2 km into 131 metric points and 8,515 unordered pairs. mPL units are nats / 1,000 km.', '',
             'Lower-left operating points offer lower empirical leakage and lower perceptual distortion. Same ε does not mean matched city-level privacy. Compare mechanisms within a column; absolute mPL across the two reference columns is not a direct mechanism ranking. Curves describe one saved draw; no confidence intervals or seed robustness claim is made.', '',
             '| Shared reference | Method | ε | LPIPS ↓ | Mean-pair mPL ↓ | Maximum-pair mPL ↓ |',
             '|---|---|---:|---:|---:|---:|']
    for g in summary['groups']:
        lines.append(f"| {g['reference']} | {g['mechanism']} | {g['epsilon'] if g['epsilon'] is not None else 'Original'} | {g['lpips_full']:.4f} | {g['pair_mean']:.4f} | {g['pair_max']:.3f} |")
    lines += ['', 'Files: `04_privacy_utility.png/.pdf`, `lpips_mpl_joined.csv`, `tradeoff_summary.json`.', '']
    (OUT / 'TRADEOFF.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    joined, summary = join()
    save(joined, summary)
    plot(summary)
    print(json.dumps({'complete': True, 'images': 200, 'joined_rows': len(joined),
                      'output': str(OUT / '04_privacy_utility.png'), 'geometry': summary['geometry']}))
