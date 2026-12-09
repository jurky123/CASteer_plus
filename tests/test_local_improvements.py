"""Regression and failure-mode checks; no weights or GPU required."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import torch
from reproduction.refine.gating import GateConfig, edit_gate
from reproduction.refine.quality import quality_weights, weighted_direction, protect_direction
from reproduction.local.runtime import Controller, conditional_update, retention_mask, RestoreConfig
from reproduction.local.experiment import validate_config, select_on_dev, init_run


class ImprovementsTest(unittest.TestCase):
    def test_archived_gate_defaults_and_per_image_independence(self):
        spec = importlib.util.spec_from_file_location("legacy", Path(__file__).parent / "fixtures/legacy_gate.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        gen = torch.Generator().manual_seed(711)
        x = torch.randn(3, 64, 12, generator=gen)
        u = torch.nn.functional.normalize(torch.randn(1, 12, generator=gen), dim=-1)
        g = torch.rand(3, 64, 1, generator=gen)
        stats = tuple(torch.tensor(v) for v in (0.1, 0.6, 0.9, 0.3))
        for mode in ("off", "gate", "early", "middle", "late", "floor", "fallback", "union", "selective", "fusion", "energy", "energy_shuffle"):
            for step in (0, 9, 20):
                args = (mode, x, u, g, stats, step, 21, "layer", 2)
                actual = edit_gate(*args)
                expected = module.edit_gate(*args)
                for a, e in zip(actual, expected):
                    torch.testing.assert_close(a, e, rtol=0, atol=0)
                single = edit_gate(mode, x[:1], u, g[:1], stats, step, 21, "layer", 2)
                for a, s in zip(actual, single):
                    torch.testing.assert_close(a[:1], s)

    def test_equal_weights_recover_mean(self):
        x = torch.tensor([[2., 1., 0.], [0., 1., 2.]])
        expected = torch.nn.functional.normalize(x.mean(0, keepdim=True), dim=-1)
        torch.testing.assert_close(weighted_direction(x, torch.ones(2)), expected)
        with self.assertRaises(ValueError):
            weighted_direction(x, [0., 0.])
        with self.assertRaises(ValueError):
            weighted_direction(torch.tensor([[1., 0.], [-1., 0.]]))

    def test_quality_penalizes_missing_positive_and_contaminated_negative(self):
        w, audit = quality_weights([.1, -.1, .1], [-.1, -.1, .1])
        self.assertGreater(w[0], w[1])
        self.assertGreater(w[0], w[2])
        self.assertGreaterEqual(w.min(), .15)
        self.assertLessEqual(audit["effective_samples"], 3)
        with self.assertRaises(ValueError):
            quality_weights([-.5, -.6], [.3, .2])

    def test_dependent_retain_vectors_do_not_remove_extra_dimensions(self):
        u = torch.nn.functional.normalize(torch.tensor([[1., 1., 0.]]), dim=-1)
        nuisance = torch.tensor([[0., 1., 0.], [0., 2., 0.]])
        torch.testing.assert_close(protect_direction(u, nuisance, 1), torch.tensor([[1., 0., 0.]]))
        torch.testing.assert_close(protect_direction(u, nuisance, 0), u, rtol=0, atol=0)

    def test_unconditional_branch_is_unchanged(self):
        x = torch.randn(2, 8, 4, dtype=torch.float16)
        y = conditional_update(x, x[1:].float() - 1)
        torch.testing.assert_close(y[0], x[0], rtol=0, atol=0)
        self.assertEqual(y.dtype, x.dtype)
        with self.assertRaises(ValueError):
            conditional_update(torch.randn(4, 8, 4), torch.randn(1, 8, 4))

    def test_restore_excludes_target_dominated_and_absent_keep_regions(self):
        cfg = RestoreConfig()
        a = torch.tensor([.9, .1, .1, .0])
        k = torch.tensor([.1, .9, .0, .0])
        mask = retention_mask(a, k, cfg)
        self.assertEqual(mask[0], 0)
        self.assertEqual(mask[2], 0)
        self.assertEqual(mask[3], 0)
        self.assertGreater(mask[1], 0)
        self.assertTrue(torch.isfinite(mask).all())

    def test_no_split_leakage_and_no_test_selection(self):
        path = Path(__file__).resolve().parents[1] / "reproduction/local/smoke.json"
        cfg = json.loads(path.read_text())
        validate_config(cfg)
        cfg["test"][0]["seed"] = cfg["dev"][0]["seed"]
        with self.assertRaises(ValueError):
            validate_config(cfg)
        with self.assertRaises(ValueError):
            select_on_dev([{"split": "test"}], cfg)

    def test_restore_stage_limits_and_threshold_sweeps(self):
        c = Controller.__new__(Controller)
        c.record, c.steps = False, 5
        a, k = torch.full((256,), .2), torch.full((256,), .8)
        c.reference = {"states": [torch.ones(1, 4, 64, 64)] * 5,
                       "masks": [torch.ones(1, 1, 64, 64)] * 5,
                       "attention": [[(a, k)]] * 5, "mask_thresholds": (.65, .25)}
        c.restore = RestoreConfig(weight=.25, start=.25, end=.75)
        blank = lambda: {"latents": torch.zeros(1, 4, 64, 64)}
        for i in (0, 4):
            self.assertEqual(c.callback(None, i, None, blank())["latents"].max(), 0)
        self.assertEqual(c.callback(None, 2, None, blank())["latents"].max(), .25)
        c.restore = RestoreConfig(ratio_threshold=.9)
        self.assertEqual(c.callback(None, 2, None, blank())["latents"].max(), 0)

    def test_invalid_gate_parameters_fail(self):
        with self.assertRaises(ValueError):
            GateConfig(max_gain=.5)
        with self.assertRaises(ValueError):
            GateConfig(presence_floor=2)

    def test_changed_schedule_cannot_reuse_cached_fit(self):
        path = Path(__file__).resolve().parents[1] / "reproduction/local/smoke.json"
        cfg = json.loads(path.read_text())
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "experiment"
            init_run(root, cfg)
            init_run(root, cfg)
            cfg["steps"] = 50
            with self.assertRaises(ValueError):
                init_run(root, cfg)


if __name__ == "__main__":
    unittest.main()
