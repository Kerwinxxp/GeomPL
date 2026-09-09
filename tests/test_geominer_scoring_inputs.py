import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from belief_elicit.run_georanker_sweep import (
    parse_args as sweep_args, cue_source_metadata, validate_cue_source, OUT as SWEEP)
from belief_elicit.run_georanker_lattice import parse_args as lattice_args, OUT as LATTICE


class ScoringInputTests(unittest.TestCase):
    def test_defaults_preserved(self):
        self.assertEqual(sweep_args([]).out, SWEEP)
        args = lattice_args([])
        self.assertEqual(args.out, LATTICE)
        self.assertEqual(args.sweep, SWEEP)

    def test_custom_inputs_cannot_use_default_outputs(self):
        cases = [
            (sweep_args, ["--cue-dir", "custom"]),
            (sweep_args, ["--cue-dir", "custom", "--out", SWEEP]),
            (lattice_args, ["--cue-dir", "custom", "--out", "new.json"]),
            (lattice_args, ["--cue-dir", "custom", "--out", LATTICE, "--sweep", "new.json"]),
            (lattice_args, ["--sweep", "same.json", "--out", "same.json"]),
        ]
        for parser, argv in cases:
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parser(argv)

    def test_custom_inputs_accepted(self):
        self.assertTrue(sweep_args(["--cue-dir", "custom", "--out", "new.json"]).custom_cues)
        args = lattice_args(["--cue-dir", "custom", "--out", "lattice.json", "--sweep", "sweep.json"])
        self.assertEqual(args.sweep, "sweep.json")

    def test_changed_mask_order_or_missing_provenance_rejects_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "image.jpg.json"
            original = {"cues": [{"name": "A", "mask": [1, 2]}, {"name": "B", "mask": [3]}]}
            path.write_text(json.dumps(original), encoding="utf-8")
            row = {"image_id": "image.jpg", "cue_source": cue_source_metadata(tmp, "image.jpg")}
            validate_cue_source(row, tmp)
            with self.assertRaises(ValueError):
                validate_cue_source({"image_id": "image.jpg"}, tmp)
            original["cues"].reverse()
            path.write_text(json.dumps(original), encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_cue_source(row, tmp)
            row["cue_source"] = cue_source_metadata(tmp, "image.jpg")
            original["cues"][0]["mask"] = [4]
            path.write_text(json.dumps(original), encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_cue_source(row, tmp)


if __name__ == "__main__":
    unittest.main()
