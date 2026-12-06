"""Acceptance regression checks. CLI wiring isolated from external I2P data."""

import json, runpy, sys, tempfile
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch
import numpy as np
import torch
from core.controller import CrossAttentionOutputSteering
from core.eval.clip import clip_score
from core.utils import init_pipeline_for_image_model
from reproduction.acceptance.independent import BatchControl
from reproduction.extensions.sd_first.pilot import Controls, ROOT

OUT = Path("results/acceptance/regression.json")


@torch.inference_mode()
def main():
    report = {}
    source = {
        0: {"mid": [torch.tensor([1.0, 0.0])]},
        1: {"mid": [torch.tensor([0.0, 1.0])]},
    }
    with patch("torch.linalg.pinv", side_effect=AssertionError("unexpected pinv")):
        for first in (True, False):
            for dtype in (torch.float16, torch.float32, torch.bfloat16):
                c = CrossAttentionOutputSteering(
                    source_concepts=[source],
                    target_concepts=[None],
                    strength=2,
                    device="cpu",
                    use_first_diffusion_step=first,
                )
                x = torch.ones(2, 1, 1, 2, dtype=dtype)
                y = c.forward(x, 1, "mid", 0)
                assert y.dtype == dtype and torch.equal(y[0], x[0])
                assert y[1].flatten().tolist() == (
                    [-1.0, 1.0] if first else [1.0, -1.0]
                )
    report["controller"] = (
        "FP16, BF16, FP32 preserve dtype and CFG half; both step choices passed with pinv forbidden"
    )
    ds = ModuleType("datasets")
    ds.load_dataset = Mock(return_value=[])
    with tempfile.TemporaryDirectory() as d:
        for flag in ([], ["--use_all_diffusion_steps"]):
            with (
                patch.dict(sys.modules, datasets=ds),
                patch.object(
                    sys,
                    "argv",
                    [
                        "eval",
                        "--model_name",
                        "sd14",
                        "--output_dir",
                        d,
                        "--concept_path",
                        "mock",
                        *flag,
                    ],
                ),
                patch("core.utils.init_pipeline_for_image_model", return_value=Mock()),
                patch("core.pickle.unpickle", return_value=source),
                patch(
                    "core.diffusion_steering.diffusion_register_vector_controls_with_hooks"
                ) as h,
            ):
                runpy.run_module("scripts.diffusion.run_i2p_eval", run_name="__main__")
                assert h.call_args.args[1].use_first_diffusion_step == (not flag)
    report["i2p"] = (
        "CLI default and opt-in reached controller; isolated empty mocked dataset; no benchmark images"
    )
    paths = sorted(Path("results/sd14/snoopy/orig").rglob("*.png"))[:51]
    for n in (0, 1, 49, 50, 51):
        sc = clip_score(paths[:n], ["snoopy"] * n)
        assert sc.shape == (n,) and np.isfinite(sc).all()
        if n == 51:
            assert np.isclose(sc[-1], clip_score(paths[-1:], ["snoopy"])[0], atol=0.001)
    report["clip_tail"] = (
        "Real CLIP, 0/1/49/50/51 images; last score matched independent scoring"
    )
    p = init_pipeline_for_image_model("sd14")
    # Instantiate both update functions without adding hooks to the live modules.
    b = object.__new__(BatchControl)
    s = object.__new__(Controls)
    config = torch.load(ROOT / "text.pt", map_location="cuda", weights_only=True)["cal"]
    levels = torch.load(ROOT / "levels.pt", map_location="cuda", weights_only=True)
    torch.manual_seed(884)
    errors = []
    for step, name in config:
        if step != 3:
            continue
        m = p.unet.get_submodule(name)
        n = 3
        length = 64
        x = torch.randn(
            2 * n, length, m.to_q.in_features, device="cuda", dtype=torch.float16
        )
        ctx = torch.randn(
            2 * n, 77, m.to_k.in_features, device="cuda", dtype=torch.float16
        )
        out = m(x, encoder_hidden_states=ctx)
        for ctl in (b, s):
            ctl.step = step
            ctl.space = "out"
            ctl.gate = "adaptive"
            ctl.config = config
            ctl.capture = None
            ctl.ids = [2, 3]
            ctl.probe = None
            ctl.beta = 2.0
            ctl.levels = levels
        y = b.out_hook(name)(m, (x,), {"encoder_hidden_states": ctx}, out)
        assert torch.equal(y[:n], out[:n])
        for i in range(n):
            ix = [i, n + i]
            ref = s.out_hook(name)(
                m, (x[ix],), {"encoder_hidden_states": ctx[ix]}, out[ix]
            )
            errors.append(float((ref[-1] - y[n + i]).abs().max()))
    assert len(errors) == 48 and max(errors) < 0.002, errors
    report["batch_vs_scalar"] = {
        "cases": len(errors),
        "max_abs_output_difference": max(errors),
    }
    OUT.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
