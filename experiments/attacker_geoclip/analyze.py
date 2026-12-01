"""CPU-only GeoCLIP analysis on the exact frozen 200-image RGB-noise inputs.

No attacker import or training. The original GeoRanker experiment is read only.
Full mode requires 2,600 newly scored GeoCLIP views; fixed pilot mode is explicitly
descriptive. Both models retain their own native logits, with no fitted temperature.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from experiments.pixel_exponential_pilot import analyze as base

RUN = Path(__file__).resolve().parent / 'runs/effective200_seed0_20260917'
GEORANKER_RUN = ROOT / 'experiments/pixel_exponential_pilot/runs/effective200_seed0_20260917'


def check(path, digest, hashes):
    path = base.absolute(path).resolve()
    key = str(path)
    if key not in hashes:
        base.require(path.is_file(), 'missing source: ' + key)
        hashes[key] = base.sha(path)
    base.require(hashes[key] == digest, 'source hash changed: ' + key)
    return path


def arm_of(job):
    if job['epsilon'] is None:
        return 'original'
    key = job['key'].lower()
    if '_exponential_' in key:
        return 'exponential'
    if '_pixel_' in key:
        return 'laplace'
    base.require(False, 'unrecognized frozen condition key: ' + job['key'])


def validate_scope(manifest, index, completion=None, selected=None):
    base.require(manifest.get('complete') is True and manifest['epsilons'] == base.EPS and
                 manifest['draw_indices'] == [0], 'expected complete fixed draw-0 manifest')
    cases = manifest['cases']; jobs = manifest['jobs']
    names = {c['case'] for c in cases}
    base.require(len(cases) == len(names) == len({c['image_id'] for c in cases}) == 200,
                 'expected 200 distinct frozen cases')
    expected = {(name, arm, eps) for name in names for arm, eps in base.CONDITIONS}
    actual = {(j['case'], arm_of(j), j['epsilon']) for j in jobs}
    keys = {j['key'] for j in jobs}
    base.require(len(jobs) == len(keys) == 2600 and actual == expected, 'expected all 2600 original/Laplace/exponential slots')
    base.require(all(j['draw_index'] == (None if j['epsilon'] is None else 0) for j in jobs), 'wrong noise draw')
    base.require(set(index).issubset(keys), 'unexpected GeoCLIP posterior keys')
    if selected is None:
        base.require(set(index) == keys, 'full analysis requires all 2600 GeoCLIP posteriors')
        base.require(completion is not None and completion.get('complete') is True and completion.get('views') == 2600,
                     'full scoring completion certificate missing or incomplete')
    else:
        base.require(selected == base.PILOT_CASES and set(selected).issubset(names), 'only the fixed 3-image pilot is supported')
        chosen_keys = {j['key'] for j in jobs if j['case'] in selected}
        base.require(chosen_keys.issubset(index), 'fixed pilot needs all 39 posteriors')


def validate_record(record, job, labels, instrument, gallery_hash):
    base.require(record.get('complete') is True and record.get('attacker') == 'geoclip', 'not a complete GeoCLIP posterior')
    base.require(record['instrument'] == instrument and record['gallery_sha256'] == gallery_hash,
                 'posterior instrument/gallery mismatch')
    base.require(record['temperature'] == 1., 'post-hoc temperature changed')
    base.require(record['input']['file_sha256'] == job['sha256'] and record['input']['score_size'] == job['score_size'],
                 'posterior raster hash/size mismatch')
    error = base.validate_posterior(record, labels, job['key'])
    if 'probs' in record:
        np.testing.assert_array_equal(record['probs'], [record['posterior'][label] for label in labels])
    return error


def validate(run, selected=None):
    mp = run / 'manifest.json'; sp = run / 'scoring/manifest.json'; ip = run / 'scoring/index.json'
    base.require(all(p.is_file() for p in [mp, sp, ip]), 'manifest/scoring files missing')
    manifest, scoring, index = [base.read(p) for p in [mp, sp, ip]]
    hashes = {str(p.resolve()): base.sha(p) for p in [mp, sp, ip]}
    gp = check(manifest['gallery_path'], manifest['gallery_sha256'], hashes)
    gallery = base.read(gp); labels = [g['label'] for g in gallery]
    base.require(len(labels) == len(set(labels)) == 132, 'expected 132 frozen gallery labels')
    base.require(scoring['generation_sha256'] == hashes[str(mp)] and
                 scoring['gallery_sha256'] == manifest['gallery_sha256'], 'scoring source linkage mismatch')
    instrument = scoring['instrument']
    base.require(instrument.get('attacker') == 'geoclip' and instrument.get('tau') == 1.,
                 'expected native GeoCLIP logits with tau=1')
    base.require(scoring['draw_indices'] == [0] and scoring['expected_views'] == 2600, 'scoring scope mismatch')
    for path, digest in manifest.get('source_hashes', {}).items():
        check(path, digest, hashes)
    for path, digest in scoring.get('source_hashes', {}).items():
        check(path, digest, hashes)
    base.require(bool(instrument.get('source_hashes')), 'GeoCLIP instrument lacks frozen weight/source hashes')
    for path, digest in instrument['source_hashes'].items():
        check(path, digest, hashes)
    cp = run / 'scoring/completion.json'
    done = base.read(cp) if cp.is_file() else None
    validate_scope(manifest, index, done, selected)
    if selected is None:
        base.require(done['index_sha256'] == hashes[str(ip)] and done['gallery_sha256'] == manifest['gallery_sha256'],
                     'completion does not seal current index/gallery')
        base.require(done['manifest_sha256'] == hashes[str(sp)], 'completion scoring manifest hash mismatch')
        hashes[str(cp)] = base.sha(cp)
    chosen = manifest['cases']
    if selected is not None:
        lookup = {c['case']: c for c in chosen}; chosen = [lookup[name] for name in selected]
    selected_names = {c['case'] for c in chosen}; idmap = {c['case']: c['image_id'] for c in chosen}
    beliefs, slots, evidence, error = {}, {}, [], 0.
    selected_jobs = [j for j in manifest['jobs'] if j['case'] in selected_names]
    for number, job in enumerate(selected_jobs, 1):
        key = job['key']; item = index[key]
        base.require(job['image_id'] == idmap[job['case']], 'view/image mismatch')
        for field in ['key', 'case', 'image_id', 'epsilon', 'draw_index', 'sha256', 'score_size']:
            base.require(item[field] == job[field], 'index/job mismatch: ' + key + '/' + field)
        image = check(job['path'], job['sha256'], hashes)
        base.require(base.absolute(item['path']).resolve() == image, 'index/job path mismatch')
        cache = check(item['cache_path'], item['cache_sha256'], hashes)
        record = base.read(cache)
        error = max(error, validate_record(record, job, labels, instrument, manifest['gallery_sha256']))
        slot = (job['case'], arm_of(job), job['epsilon'])
        base.require(slot not in slots, 'duplicate posterior slot')
        slots[slot] = key; beliefs[key] = record['posterior']
        evidence.append({'key': key, 'case': job['case'], 'image_id': job['image_id'],
            'cache_path': str(cache), 'cache_sha256': item['cache_sha256'],
            'image_path': str(image), 'image_sha256': job['sha256']})
        if number % 200 == 0:
            print(f'Validated {number}/{len(selected_jobs)} GeoCLIP posteriors and rasters', flush=True)
    for c in chosen:
        for field in ['mask', 'original']:
            check(c[field + '_path'], c[field + '_sha256'], hashes)
    for p in [Path(__file__), Path(__file__).with_name('test_analyze.py'), Path(base.__file__),
              ROOT / 'belief_elicit/geometry.py', ROOT / 'belief_elicit/risk.py']:
        hashes[str(p.resolve())] = base.sha(p)
    return manifest, chosen, gallery, beliefs, slots, hashes, evidence, instrument, error


def georanker_baseline(manifest, cases, hashes):
    """Validate existing complete results and prove that every input raster is shared."""
    run = base.absolute(manifest.get('georanker_run', str(GEORANKER_RUN))).resolve()
    output = run / 'analysis'; cp = output / 'completion.json'
    done = base.read(cp)
    base.require(done.get('complete') is True and done.get('full_cohort_complete') is True and
                 done.get('partial') is False and done.get('images') == 200 and done.get('n_draws') == 1 and
                 done.get('metric_rows') == 5200, 'GeoRanker comparison source incomplete')
    for name, record in done['artifacts'].items():
        p = (output / name).resolve(); base.require(p.parent == output, 'invalid GeoRanker artifact path')
        check(p, record['sha256'], hashes)
    result = base.read(output / 'summary.json')
    base.require(result['source_hashes'] == done['source_hashes'] and result['draw_indices'] == [0],
                 'GeoRanker result/certificate mismatch')
    expected_axes = {'values': ['reference', 'condition', 'metric'], 'references': base.REFS,
                     'conditions': [{'mechanism': m, 'epsilon': e} for m, e in base.CONDITIONS],
                     'metrics': base.METRICS}
    base.require(result['array_axes'] == expected_axes, 'GeoRanker condition/reference axes differ')
    base.require((result['geometry']['labels'], result['geometry']['merged_locations'],
                  result['geometry']['unordered_pairs']) == (132, 131, 8515), 'GeoRanker geometry differs')
    for path, digest in done['source_hashes'].items():
        check(path, digest, hashes)
    genpath = run / 'generation/manifest.json'; generation = base.read(genpath)
    base.require(generation['gallery_sha256'] == manifest['gallery_sha256'], 'attacker galleries differ')
    oldjobs = {j['key']: j for j in generation['jobs'] + generation['reused_jobs']}
    jobs = {j['key']: j for j in manifest['jobs']}
    base.require(set(oldjobs) == set(jobs) and len(jobs) == 2600, 'attacker input view sets differ')
    for key, job in jobs.items():
        for field in ['image_id', 'case', 'draw_index', 'epsilon', 'sha256', 'score_size']:
            base.require(job[field] == oldjobs[key][field], 'attacker input differs: ' + key + '/' + field)
    oldcases = {c['image_id']: c for c in generation['cases']}
    base.require({c['image_id'] for c in manifest['cases']} == set(oldcases), 'attacker cohorts differ')
    for case in manifest['cases']:
        for field in ['case', 'mask_sha256', 'original_sha256']:
            base.require(case[field] == oldcases[case['image_id']][field], 'attacker case/mask differs')
    lookup = {r['image_id']: r for r in result['per_image']}
    values = np.asarray([lookup[c['image_id']]['values'] for c in cases])
    base.require(values.shape == (len(cases), 2, len(base.CONDITIONS), 2), 'GeoRanker metric shape mismatch')
    base.require(np.isfinite(values).all() and (values >= 0.).all(), 'invalid GeoRanker metric values')
    for c in cases:
        base.require(lookup[c['image_id']]['case'] == c['case'], 'GeoRanker image/case mismatch')
    hashes[str(cp.resolve())] = base.sha(cp)
    return values, run, result


def compare_attackers(geoclip, georanker, cases, full):
    base.require(geoclip.shape == georanker.shape == (len(cases), 2, len(base.CONDITIONS), 2), 'cross-attacker shape mismatch')
    n = len(cases)
    samples = np.random.default_rng(base.BOOTSTRAP_SEED).integers(0, n, size=(base.BOOTSTRAP_REPETITIONS, n)) if full else None
    rows = []
    for ri, ref in enumerate(base.REFS):
        for mi, metric in enumerate(base.METRICS):
            for ci, (arm, eps) in enumerate(base.CONDITIONS):
                row = {'reference': ref, 'metric': metric, 'mechanism': arm, 'epsilon': eps, 'images': n}
                boot_gain = {}
                for model, values in [('georanker', georanker), ('geoclip', geoclip)]:
                    original = values[:, ri, 0, mi]; noisy = values[:, ri, ci, mi]; gain = original - noisy
                    data = {'original_mean': float(original.mean()), 'condition_mean': float(noisy.mean()),
                        'mean_gain_from_original': float(gain.mean()),
                        'relative_reduction_of_cohort_mean': float(gain.mean()/original.mean()) if original.mean() else None,
                        'images_lower_than_original': int((gain > base.TOL).sum()),
                        'images_higher_than_original': int((gain < -base.TOL).sum())}
                    if full:
                        bg = gain[samples].mean(axis=1); bo = original[samples].mean(axis=1)
                        data['mean_gain_ci95'] = np.quantile(bg, [.025, .975]).tolist()
                        valid = bo > 0
                        data['relative_reduction_ci95'] = np.quantile(bg[valid]/bo[valid], [.025, .975]).tolist() if valid.all() else None
                        boot_gain[model] = bg
                    row[model] = data
                row['gain_direction_agreement_images'] = int((np.sign(geoclip[:, ri, 0, mi] - geoclip[:, ri, ci, mi]) ==
                                                              np.sign(georanker[:, ri, 0, mi] - georanker[:, ri, ci, mi])).sum())
                rows.append(row)
    return {'rows': rows, 'models': ['georanker', 'geoclip'],
        'protocol': 'Same 200 images, same original and perturbed rasters, same masks, draw 0, epsilons, city gallery, and metric. Each attacker freshly evaluates both shared reference rasters using its native image encoder and logits.',
        'interpretation': 'Compare within-model reductions and direction agreement. Native logit scales and preprocessing differ; raw mPL magnitudes or fixed-threshold rates across attackers are not calibrated to a common probability scale.',
        'temperature': 'No post-hoc temperature fitting; softmax(native logits / 1).',
        'bootstrap': 'Paired image bootstrap, same sampled image IDs for both attackers; one noise draw.' if full else 'Disabled for fixed 3-image descriptive pilot.'}


def figures(output, result, values, cases, full):
    plt = base.plt
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'mathtext.fontset': 'stix', 'font.size': 10, 'axes.titlesize': 10, 'axes.labelsize': 10,
        'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
        'axes.spines.top': False, 'axes.spines.right': False, 'svg.fonttype': 'none', 'savefig.facecolor': 'white'})
    paths = []
    def finish(fig, name):
        for ext in ['png', 'svg']:
            p = output / f'{name}.{ext}'; fig.savefig(p, dpi=230, bbox_inches='tight', pad_inches=.06); paths.append(p)
        plt.close(fig)
    def chart(matrix, title, name, intervals=False):
        fig, axes = plt.subplots(2, 2, figsize=(8., 5.5))
        fig.subplots_adjust(left=.11, right=.98, bottom=.13, top=.80, hspace=.58, wspace=.36)
        for ri, ref in enumerate(base.REFS):
            for mi, metric in enumerate(base.METRICS):
                ax = axes[mi, ri]
                ax.axhline(matrix[ri, 0, mi], color=base.COLORS['original'], linestyle='--', label='Original')
                for arm, marker in [('laplace', 'o'), ('exponential', 's')]:
                    indices = [base.CONDITIONS.index((arm, e)) for e in base.EPS]
                    y = matrix[ri, indices, mi]; error = None
                    if intervals:
                        ci = [next(r['bootstrap_ci95'] for r in result['cohort'] if r['reference'] == ref and r['metric'] == metric and r['mechanism'] == arm and r['epsilon'] == e) for e in base.EPS]
                        lo, hi = np.asarray(ci).T; error = np.maximum(0., np.asarray([y-lo, hi-y]))
                    ax.errorbar(base.EPS, y, yerr=error, color=base.COLORS[arm], marker=marker,
                                linewidth=1.5, markersize=4, capsize=3, label=arm.capitalize())
                ax.set_title(base.REF_LABELS[ri] + '\n' + base.METRIC_LABELS[mi], loc='left')
                ax.set_xlabel(r'Noise parameter $\varepsilon$'); ax.set_xticks(base.EPS)
                ax.set_ylabel('mPL (nats / 1,000 km)'); ax.set_ylim(bottom=0.); ax.grid(axis='y', color='#E6E9EC')
        fig.suptitle(title, y=.995, fontsize=12)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.53, .93), ncol=3, frameon=False)
        fig.text(.53, .015, 'Larger epsilon = weaker noise. Native GeoCLIP logits; no fitted temperature.', ha='center', fontsize=9)
        finish(fig, name)
    chart(values.mean(axis=0), f'GeoCLIP | {len(cases)} images | draw 0' + (' | image-bootstrap 95% CI' if full else ' | descriptive pilot'), 'main_curves', full)
    lookup = {c['case']: i for i, c in enumerate(cases)}
    for name in base.PILOT_CASES:
        if name in lookup:
            chart(values[lookup[name]], 'GeoCLIP | ' + name.replace('_', ' ').title() + ' | draw 0', 'case_' + name)
    fig, axes = plt.subplots(2, 2, figsize=(8., 5.5))
    fig.subplots_adjust(left=.11, right=.98, bottom=.13, top=.77, hspace=.59, wspace=.36)
    for ri, ref in enumerate(base.REFS):
        for mi, metric in enumerate(base.METRICS):
            ax = axes[mi, ri]
            for arm, marker in [('laplace', 'o'), ('exponential', 's')]:
                for model, style in [('georanker', '--'), ('geoclip', '-')]:
                    rows = [next(r for r in result['cross_attacker']['rows'] if r['reference'] == ref and r['metric'] == metric and r['mechanism'] == arm and r['epsilon'] == eps) for eps in base.EPS]
                    y = [100*r[model]['relative_reduction_of_cohort_mean'] if r[model]['relative_reduction_of_cohort_mean'] is not None else np.nan for r in rows]
                    label = ('GeoRanker' if model == 'georanker' else 'GeoCLIP') + ' / ' + arm.capitalize()
                    ax.plot(base.EPS, y, color=base.COLORS[arm], linestyle=style, marker=marker,
                            markersize=3.5, linewidth=1.4, label=label)
            ax.axhline(0., color='#777E87', linewidth=.8); ax.grid(axis='y', color='#E6E9EC')
            ax.set_title(base.REF_LABELS[ri] + '\n' + base.METRIC_LABELS[mi], loc='left')
            ax.set_xlabel(r'Noise parameter $\varepsilon$'); ax.set_xticks(base.EPS)
            ax.set_ylabel('Reduction from original (%)')
    fig.suptitle('Attacker comparison | reduction within each model | draw 0', y=.995, fontsize=12)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.53, .935), ncol=2, frameon=False)
    fig.text(.53, .015, '100 x (original mean - perturbed mean) / original mean. Native scores are not cross-model calibrated.', ha='center', fontsize=8.5)
    finish(fig, 'attacker_relative_reductions')
    return paths


def report_text(result, full):
    lines = ['# GeoCLIP attacker replication of RGB perturbation', '',
        ('Complete 200-image cohort, one noise draw.' if full else '**Fixed 3-image descriptive pilot; full cohort is not yet complete.**'), '',
        'The original images, cue masks, 2,600 input rasters, epsilon values, noise draw, and candidate gallery are unchanged. GeoCLIP replaces GeoRanker and uses its native image preprocessing and native logits. No post-hoc temperature is fitted.', '',
        'Beliefs have 132 labels. Metric evaluation merges locations within 2 km into 131 points and uses 8,515 unordered pairs. mPL units are nats / 1,000 km. Mean-pair and maximum-pair statistics are reported separately.', '',
        'The Laplace-limit reference uses binary endpoint channels; the exponential-limit reference uses uniform 256-level RGB channels. The exact same two saved reference rasters are newly scored by GeoCLIP. Each comparison uses one shared reference for both mechanisms within the same attacker. These are reference beliefs, not uniform city priors.', '',
        '| Shared reference | Metric | Epsilon | GeoCLIP original | Laplace | Exponential |',
        '|---|---|---:|---:|---:|---:|']
    for ref in base.REFS:
        for metric in base.METRICS:
            for eps in base.EPS:
                def mean(arm, e):
                    return next(r['mean'] for r in result['cohort'] if r['reference'] == ref and r['metric'] == metric and r['mechanism'] == arm and r['epsilon'] == e)
                lines.append(f'| {ref} | {metric} | {eps:g} | {mean("original",None):.4f} | {mean("laplace",eps):.4f} | {mean("exponential",eps):.4f} |')
    lines += ['', 'Full-cohort uncertainty uses 2,000 paired image-bootstrap replicates; it is conditional on one noise draw. The fixed 3-image pilot has no population confidence intervals.', '',
        '## Cross-attacker interpretation', '',
        'Compare the direction of change and reductions relative to each attacker\'s own original-image leakage. Native logits, learned score scale, and preprocessing differ, so a smaller raw GeoCLIP mPL does not by itself demonstrate stronger protection. Both models use softmax(native logits / 1), which does not equalize their native logit scales.', '',
        'summary.json contains each attacker\'s cohort estimates, paired mechanism differences, strict budget violations mPL > B at B=0.1,...,0.5, and cross-attacker per-image gain-direction agreement. B is a threshold on empirical city mPL, distinct from pixel mechanism epsilon.', '',
        'Pixel distortion is unchanged because the raster inputs are identical. This is a same-epsilon comparison, not matched distortion. No city-level differential-privacy guarantee is inferred from these attacker measurements.', '',
        'Next step: assess whether leakage reduction and mechanism ordering persist across both shared references under GeoCLIP. Additional noise draws can be resumed after this attacker check.', '']
    return '\n'.join(lines)


def analyze(run=RUN, cases=None):
    run = Path(run).resolve(); selected = base.resolve_scope(cases); full = selected is None
    base.require(run.is_relative_to(Path(__file__).resolve().parent / 'runs'), 'run outside isolated GeoCLIP experiment')
    manifest, chosen, gallery, beliefs, slots, hashes, evidence, instrument, softmax_error = validate(run, selected)
    values, rows, geometry = base.compute(chosen, gallery, beliefs, slots)
    for row in rows:
        row['attacker'] = 'geoclip'
    result = base.aggregate(values, chosen, full)
    old_values, old_run, old_result = georanker_baseline(manifest, chosen, hashes)
    old_aggregate = base.aggregate(old_values, chosen, full)
    result['georanker_comparison'] = {k: old_aggregate[k] for k in ['cohort', 'paired_differences', 'pvr', 'trends', 'per_image']}
    result['cross_attacker'] = compare_attackers(values, old_values, chosen, full)
    result.update({'complete': True, 'partial': not full, 'full_cohort_complete': full,
        'attacker': 'geoclip', 'instrument': instrument, 'images': len(chosen), 'n_draws': 1,
        'draw_indices': [0], 'epsilons': base.EPS, 'new_views': len(chosen)*13, 'reused_views': 0,
        'scope': 'full200_geoclip_seed0' if full else 'fixed_pilot3_geoclip_seed0', 'geometry': geometry,
        'maximum_softmax_error': softmax_error, 'validated_views': evidence,
        'georanker_run': str(old_run), 'created_utc': datetime.now(timezone.utc).isoformat()})
    dp = old_run / 'generation/distortion_summary.json'
    if dp.is_file():
        hashes[str(dp)] = base.sha(dp)
        result['distortion'] = base.select_distortion(base.read(dp), base.sha(old_run / 'generation/manifest.json'),
            [c['case'] for c in manifest['cases']], [c['case'] for c in chosen])
    result['source_hashes'] = hashes
    output = run / ('analysis' if full else 'analysis/pilot3'); output.mkdir(parents=True, exist_ok=True)
    if full:
        base.require(base.sha(run / 'scoring/index.json') == hashes[str(run / 'scoring/index.json')], 'scoring index changed during analysis')
    base.save(output / 'summary.json', result)
    metric_path = output / 'metrics.jsonl'
    metric_path.write_text(''.join(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n' for row in rows), encoding='utf-8')
    (output / 'report.md').write_text(report_text(result, full), encoding='utf-8')
    paths = [output / 'summary.json', metric_path, output / 'report.md'] + figures(output, result, values, chosen, full)
    base.save(output / 'completion.json', {'complete': True, 'partial': not full, 'full_cohort_complete': full,
        'attacker': 'geoclip', 'scope': result['scope'], 'images': len(chosen), 'n_draws': 1, 'draw_indices': [0],
        'new_views': len(chosen)*13, 'reused_views': 0, 'metric_rows': len(rows), 'source_hashes': hashes,
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'artifacts': {p.name: {'sha256': base.sha(p), 'bytes': p.stat().st_size} for p in paths}})
    print('GeoCLIP analysis complete: ' + str(output), flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--cases', nargs='+', default=None)
    args = parser.parse_args(argv)
    analyze(args.run, args.cases)


if __name__ == '__main__':
    main()
