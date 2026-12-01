"""CPU-only schema and estimand checks; synthetic logits are test fixtures."""
import copy
import unittest
import numpy as np
from experiments.attacker_geoclip import analyze as a


class GeoCLIPAnalysisTests(unittest.TestCase):
    def test_complete_actual_manifest_scope_and_fixed_pilot(self):
        manifest = a.base.read(a.RUN / 'manifest.json')
        index = {j['key']: {} for j in manifest['jobs']}
        a.validate_scope(manifest, index, {'complete': True, 'views': 2600})
        pilot = {j['key']: {} for j in manifest['jobs'] if j['case'] in a.base.PILOT_CASES}
        a.validate_scope(manifest, pilot, None, a.base.PILOT_CASES)
        with self.assertRaises(RuntimeError):
            a.validate_scope(manifest, pilot, {'complete': True, 'views': 39})
        bad = copy.deepcopy(manifest); bad['jobs'][1]['draw_index'] = 1
        with self.assertRaises(RuntimeError):
            a.validate_scope(bad, index, {'complete': True, 'views': 2600})
        bad = copy.deepcopy(manifest); bad['jobs'][1]['epsilon'] = 7
        with self.assertRaises(RuntimeError):
            a.validate_scope(bad, index, {'complete': True, 'views': 2600})

    def test_native_logits_probability_and_input_contract(self):
        job = {'key': 'case/original', 'sha256': 'raster', 'score_size': [10, 10]}
        instrument = {'attacker': 'geoclip', 'native': True}
        record = {'complete': True, 'attacker': 'geoclip', 'instrument': instrument,
            'gallery_sha256': 'gallery', 'temperature': 1.,
            'input': {'file_sha256': 'raster', 'score_size': [10, 10]},
            'labels': ['a', 'b'], 'rewards': [0., np.log(3)], 'posterior': {'a': .25, 'b': .75},
            'probs': [.25, .75], 'reward_map': {'a': 0., 'b': np.log(3)}}
        self.assertLess(a.validate_record(record, job, ['a', 'b'], instrument, 'gallery'), 1e-12)
        for field, value in [('attacker', 'georanker'), ('temperature', .5)]:
            bad = copy.deepcopy(record); bad[field] = value
            with self.assertRaises(RuntimeError):
                a.validate_record(bad, job, ['a', 'b'], instrument, 'gallery')
        bad = copy.deepcopy(record); bad['posterior'] = {'a': .5, 'b': .5}
        with self.assertRaises(RuntimeError):
            a.validate_record(bad, job, ['a', 'b'], instrument, 'gallery')
        bad = copy.deepcopy(record); bad['input']['file_sha256'] = 'changed'
        with self.assertRaises(RuntimeError):
            a.validate_record(bad, job, ['a', 'b'], instrument, 'gallery')

    def test_arm_mapping_has_no_georanker_inference_reuse(self):
        self.assertEqual(a.arm_of({'key': 'a/original', 'epsilon': None}), 'original')
        self.assertEqual(a.arm_of({'key': 'a/draw_0_pixel_limit', 'epsilon': 0}), 'laplace')
        self.assertEqual(a.arm_of({'key': 'a/draw_0_exponential_epsilon_2', 'epsilon': 2}), 'exponential')
        with self.assertRaises(RuntimeError):
            a.arm_of({'key': 'a/unknown', 'epsilon': 2})

    def test_cross_attacker_reduction_uses_each_native_original(self):
        shape = (3, 2, len(a.base.CONDITIONS), 2)
        ranker = np.ones(shape) * .5; ranker[:, :, 0] = 1.
        geoclip = ranker * 20.
        cases = [{'case': str(i), 'image_id': str(i)} for i in range(3)]
        result = a.compare_attackers(geoclip, ranker, cases, full=False)
        row = next(r for r in result['rows'] if r['mechanism'] == 'exponential' and r['epsilon'] == 2)
        self.assertEqual(row['georanker']['mean_gain_from_original'], .5)
        self.assertEqual(row['geoclip']['mean_gain_from_original'], 10.)
        self.assertEqual(row['georanker']['relative_reduction_of_cohort_mean'], .5)
        self.assertEqual(row['geoclip']['relative_reduction_of_cohort_mean'], .5)
        self.assertEqual(row['gain_direction_agreement_images'], 3)

    def test_reused_independent_metric_formula(self):
        geometry = a.base.PairGeometry([{'label': 'a', 'gps': [0., 0.]}, {'label': 'b', 'gps': [0., 1.]}])
        score, _ = geometry.evaluate({'a': .75, 'b': .25}, {'a': .5, 'b': .5})
        expected = np.log(3) / (6371*np.pi/180) * 1000
        np.testing.assert_allclose(score, [expected, expected])


if __name__ == '__main__':
    unittest.main()
