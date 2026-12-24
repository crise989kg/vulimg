"""Offline checks. No data downloads, optimization steps or changes to experiment results."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from feature_analysis import export_projections
from run_experiments import reusable_run


class ReproductionTests(unittest.TestCase):
    def test_resume_needs_matching_checkpoint(self):
        import torch

        rid = "cnn_111_s0"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            data = {"run_id": rid, "kind": "cnn", "seed": 0, "channels": "111",
                    "config": {"epochs": 20}, "test": {"n": 10, "f1": .5, "auc": .6}}
            (path / (rid + ".json")).write_text(json.dumps(data), encoding="utf-8")
            weights = path / (rid + ".pt")
            self.assertFalse(reusable_run(path, rid, 20))
            weights.write_bytes(b"")
            self.assertFalse(reusable_run(path, rid, 20))
            torch.save({"args": {"epochs": 20, "seed": 0, "run_id": rid},
                        "channels": "111", "state_dict": {"w": torch.ones(1)}}, weights)
            self.assertTrue(reusable_run(path, rid, 20))
            self.assertFalse(reusable_run(path, rid, 10))
            self.assertFalse(reusable_run(path, rid, 20, perturb=True))
            (path / (rid + ".json")).write_text("{", encoding="utf-8")
            self.assertFalse(reusable_run(path, rid, 20))

    def test_default_and_resume_with_metrics_but_no_weights(self):
        import shutil
        from unittest.mock import patch
        import run_experiments as cli

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "data").mkdir()
            (path / "data/subset.jsonl").touch()
            (path / "data/images_perturb.npz").touch()
            (path / "results").mkdir()
            for source in (Path(cli.HERE) / "results").glob("*.json"):
                shutil.copyfile(source, path / "results" / source.name)
            split = ("gpt35", "falcon180b", "gemma7b")
            for flags in ([], ["--skip-existing"]):
                with self.subTest(flags=flags), patch.object(cli, "HERE", folder), \
                        patch.object(cli, "summarize"), patch.object(cli, "run") as run, \
                        patch.object(cli, "pick_generalization_split", return_value=split), \
                        patch("sys.argv", ["run_experiments.py", *flags]):
                    cli.main()
                    commands = [call.args[0] for call in run.call_args_list]
                    self.assertEqual(sum(c[1] == "baseline_tfidf.py" for c in commands),
                                     0 if flags else 1)
                    training = [c for c in commands if c[1] == "train.py"]
                    expected = {f"cnn_{m}_s{i}" for m in ("100", "110", "101", "111")
                                for i in range(3)} | {"gen_holdout_gemma7b"}
                    self.assertEqual(len(training), 13)
                    self.assertEqual({c[c.index("--run-id") + 1] for c in training}, expected)
                    self.assertEqual(sum("--eval-images" in c for c in training), 6)

    def test_projection_schema_and_sample_order(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            rng = np.random.default_rng(0)
            y = np.arange(32) % 2
            ids = np.arange(len(y))
            for mask in ("100", "111"):
                F = rng.normal(size=(len(y), 8))
                np.savez(path / ("feat_" + mask + ".npz"), F=F, ids=ids, y=y)
            export_projections(path)
            output = path / "feature_projection.json"
            first = output.read_text(encoding="utf-8")
            panels = json.loads(first)["projections"]
            for key in ("feat_100", "feat_111"):
                self.assertEqual(panels[key]["y"], y.tolist())
                for method in ("pca_xy", "tsne_xy"):
                    self.assertEqual(np.shape(panels[key][method]), (len(y), 2))
                self.assertGreater(panels[key]["fdr"]["fdr_trace_Sb_over_Sw"], 0)
            np.savez(path / "feat_111.npz", F=F, ids=ids[::-1], y=y)
            with self.assertRaises(ValueError):
                export_projections(path)
            self.assertEqual(output.read_text(encoding="utf-8"), first)


if __name__ == "__main__":
    unittest.main()
