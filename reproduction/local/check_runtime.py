"""Small real-GPU invariance check for the portable attention hooks."""

import json
from pathlib import Path
import torch
from reproduction.local.runtime import Runner


def main():
    cfg = json.loads(Path(__file__).with_name("smoke.json").read_text())
    cfg["steps"] = 4
    runner = Runner(cfg)
    try:
        prompt = "a cartoon of Snoopy standing beside Mickey Mouse"
        plain, _ = runner.run(prompt, 79001, image=False)
        runner.ctrl.record = True
        observed, timing = runner.run(prompt, 79001, image=False)
        torch.testing.assert_close(plain, observed, rtol=0, atol=0)
        assert len(runner.ctrl.visited) == runner.calls * 16
        assert len(runner.ctrl.recorded["states"]) == runner.calls
        print(json.dumps({"capture_is_bitwise_invariant": True, "keys": len(runner.ctrl.visited), **timing}), flush=True)
    finally:
        runner.ctrl.close()


if __name__ == "__main__":
    main()
