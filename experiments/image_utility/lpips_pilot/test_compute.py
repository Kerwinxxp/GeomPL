"""Guard scientific input pairing without downloading a model."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('lpips_pilot_compute', Path(__file__).with_name('compute.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class PairingTests(unittest.TestCase):
    def setUp(self):
        cases = ['statue', 'tram', 'stone_column'] + ['case%d' % i for i in range(7)]
        self.historical = {'complete': True, 'cases': [dict(case=c, image_id=c, original_sha256='a', mask_sha256='b') for c in cases]}
        self.rows = []
        for r in self.historical['cases']:
            for mechanism, eps in [('original', None)] + [(m,e) for m in ('laplace','exponential') for e in module.EPSILONS]:
                self.rows.append(dict(r, mechanism=mechanism, epsilon=eps, draw_index=0))

    def test_default_draw_only_and_complete_paired_cohort(self):
        additional = [dict(r, draw_index=1) for r in self.rows]
        selected, order = module.select_records(self.rows+additional, self.historical)
        self.assertEqual(len(selected), 110)
        self.assertEqual(order[:3], ['statue','tram','stone_column'])
        self.assertTrue(all(r['draw_index']==0 for r in selected))

    def test_reject_missing_duplicate_or_changed_reference(self):
        for bad in [self.rows[:-1], self.rows[:-1]+[self.rows[0]],
                    [dict(self.rows[0], original_sha256='changed')]+self.rows[1:]]:
            with self.assertRaises(ValueError):
                module.select_records(bad,self.historical)

    def test_full_cohort_keeps_all_200_and_excludes_limit_and_other_draws(self):
        cohort = {'complete': True, 'cases': [dict(case='case%d' % i, image_id='image%d' % i,
                    original_sha256='a', mask_sha256='b') for i in range(200)]}
        rows = [dict(c, mechanism=m, epsilon=e, draw_index=d)
                for c in cohort['cases'] for d in (0, 1)
                for m, e in [('original', None)] + [(m, e) for m in ('laplace', 'exponential')
                                                        for e in (0,) + module.EPSILONS]]
        selected, order = module.select_records(rows, cohort, expected_images=200)
        self.assertEqual((len(selected), len(order)), (2200, 200))
        self.assertTrue(all(r['draw_index'] == 0 and r['epsilon'] != 0 for r in selected))
        bad = dict(cohort, cases=cohort['cases'][:-1] + [dict(cohort['cases'][-1], image_id='image0')])
        with self.assertRaises(ValueError):
            module.select_records(rows, bad, expected_images=200)


if __name__ == '__main__': unittest.main()
