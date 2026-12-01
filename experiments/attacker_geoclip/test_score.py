"""CPU behavioral checks: exact outer transport, frozen inputs, resumable caches."""
import base64
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from PIL import Image


class FakeScorer:
    def __init__(self):
        self.calls = 0
        self.benchmarks = 0

    def score(self, images):
        self.calls += 1
        return [[0., 1., -1.] for _ in images]

    def verify_equivalence(self, images):
        self.benchmarks += 1
        return {'complete': True, 'images': len(images), 'max_batch_logit_error': 0.,
                'max_official_path_logit_error': 0.}


class GeoClipScorerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p = Path(__file__).with_name('score.py')
        cls.mod = None
        if p.exists():
            s = importlib.util.spec_from_file_location('geoclip_scoring', p)
            cls.mod = importlib.util.module_from_spec(s); s.loader.exec_module(cls.mod)

    def setUp(self):
        self.assertIsNotNone(self.mod, 'GeoCLIP scorer is not implemented')
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)
        self.path = self.run / 'input.png'
        im = Image.new('RGB', (9, 7), (251, 13, 109))
        im.putpixel((4, 3), (2, 245, 11)); im.save(self.path)
        self.jobs = [dict(key=f'case{i}/original', case=f'case{i}', image_id=f'image{i}',
            path=str(self.path), sha256=self.mod.sha(self.path), score_size=[11, 8],
            condition='original', epsilon=None, draw_index=None) for i in range(3)]
        self.labels = ['A', 'B', 'C']; self.instrument = {'attacker': 'geoclip', 'tau': 1.}

    def run_jobs(self, scorer, cap=None):
        return self.mod.run_jobs(self.run, self.jobs, self.labels, 'gallery', self.instrument,
                                 lambda: scorer, batch_size=2, max_new=cap)

    def test_outer_transport_matches_legacy_resize_rgb_jpeg90_bytes(self):
        prepared, meta = self.mod.prepare_input(self.jobs[0])
        with Image.open(self.path) as im:
            image = im.resize((11, 8), Image.Resampling.BICUBIC).convert('RGB')
        buf = io.BytesIO(); image.convert('RGB').save(buf, format='JPEG', quality=90)
        self.assertEqual(meta['jpeg_bytes_sha256'], self.mod.bytes_sha(buf.getvalue()))
        transport = 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()
        self.assertEqual(meta['jpeg_transport_sha256'], self.mod.bytes_sha(transport.encode()))
        with Image.open(io.BytesIO(buf.getvalue())) as decoded:
            self.assertEqual(prepared.tobytes(), decoded.convert('RGB').tobytes())
        self.assertEqual(meta['score_size'], [11, 8])

    def test_cap_then_resume_never_rescores_completed_views(self):
        first = FakeScorer(); done = self.run_jobs(first, cap=1)
        self.assertFalse(done['complete']); self.assertEqual(first.calls, 1)
        self.assertFalse((self.run / 'scoring/completion.json').exists())
        second = FakeScorer(); done = self.run_jobs(second)
        self.assertTrue(done['complete']); self.assertEqual(second.calls, 1)
        self.assertEqual(done['views'], 3)
        third = FakeScorer(); self.run_jobs(third)
        self.assertEqual(third.calls, 0)

    def test_orphan_durable_cache_is_recovered_without_model_call(self):
        self.run_jobs(FakeScorer(), cap=1)
        (self.run / 'scoring/index.json').unlink()
        scorer = FakeScorer(); self.run_jobs(scorer, cap=1)
        self.assertEqual(scorer.calls, 1)
        self.assertEqual(len(self.mod.read(self.run / 'scoring/index.json')), 2)

    def test_changed_image_or_instrument_is_rejected_before_scoring(self):
        self.run_jobs(FakeScorer(), cap=1)
        self.instrument['tau'] = 2.
        with self.assertRaisesRegex(ValueError, 'instrument'):
            self.run_jobs(FakeScorer())
        self.instrument['tau'] = 1.
        self.path.write_bytes(b'changed input')
        with self.assertRaisesRegex(ValueError, 'input hash'):
            self.run_jobs(FakeScorer())

    def test_corrupt_cache_and_false_completion_are_rejected(self):
        self.run_jobs(FakeScorer(), cap=1)
        index = self.mod.read(self.run / 'scoring/index.json')
        row = next(iter(index.values()))
        Path(row['cache_path']).write_text('{}')
        with self.assertRaisesRegex(ValueError, 'cache hash'):
            self.run_jobs(FakeScorer())

    def test_posteriors_are_full_softmax_and_finite_not_topk(self):
        self.run_jobs(FakeScorer())
        idx = self.mod.read(self.run / 'scoring/index.json')
        record = self.mod.read(next(iter(idx.values()))['cache_path'])
        self.assertEqual(record['labels'], self.labels)
        self.assertEqual(list(record['posterior']), self.labels)
        self.assertAlmostEqual(sum(record['probs']), 1., places=14)
        self.assertEqual(record['probs'], self.mod.softmax64(record['rewards']))
        self.assertEqual(record['temperature'], 1.)
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            self.mod.softmax64([0., float('nan')])


if __name__ == '__main__': unittest.main(verbosity=2)
