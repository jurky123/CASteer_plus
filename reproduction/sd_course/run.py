"""Take an existing shared CASteer GPU slot before loading CUDA libraries."""

import importlib
import os
import sys
import time
from contextlib import ExitStack

from reproduction.flux_ablation import queue

from .design import R, freeze


def acquire(stack, minimum):
    queue.L.mkdir(exist_ok=True, parents=True)
    while True:
        devices, eligible = queue.inventory()
        for i, uuid, util, free in sorted(
            devices, key=lambda r: (int(r[2]) // 20, -int(r[3]))
        ):
            if uuid not in eligible or int(free) < minimum:
                continue
            device = queue.lock("device_" + uuid)
            if not device:
                continue
            for n in range(3):
                slot = queue.lock("slot_" + str(n))
                if slot:
                    stack.enter_context(device)
                    stack.enter_context(slot)
                    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
                    os.environ["SD_DEVICE_INDEX"] = i
                    print(
                        time.ctime(), "CUDA", i, "free MiB", free, "slot", n, flush=True
                    )
                    return
            device.close()
        time.sleep(12)


if __name__ == "__main__":
    task = sys.argv[1]
    R.mkdir(exist_ok=True, parents=True)
    freeze()
    with ExitStack() as stack:
        acquire(
            stack,
            {
                "fit": 24000,
                "calibrate": 24000,
                "render": 20000,
                "judge": 32000,
                "measure": 15000,
                "replay": 20000,
                "equalize": 32000,
                "examples": 32000,
            }[task],
        )
        module = importlib.import_module("reproduction.sd_course." + task)
        module.main(*sys.argv[2:])
