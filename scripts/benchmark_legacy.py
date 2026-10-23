"""Compare the original workshop simulator (legacy/) with the new batched engine.

    python scripts/benchmark_legacy.py --out figures/benchmark_legacy.json

The legacy code is imported from legacy/src unchanged.  Its cost is dominated by
the wheel-ground search over 10^6 ground samples, so only a few steps are timed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def time_legacy(sizes, steps):
    sys.path.insert(0, str(ROOT / "legacy" / "src"))
    import numpy as np

    from bike.bike import Bike  # type: ignore
    from env.env import Environment  # type: ignore

    args = [0, 0, 1, 1, 1, 10, 0, 1, 1, 0, 0, 2, 1, 10, 2, 1] + [100] * 6 + [10] * 6
    env = Environment(-9.8)
    rows = []
    for n in sizes:
        env.set_bikes([Bike(*args) for _ in range(n)])
        env.V = np.zeros((env.n_bikes, 4, 2))
        env.step()  # warm-up
        t0 = time.perf_counter()
        for _ in range(steps):
            env.step()
        ms = 1000 * (time.perf_counter() - t0) / steps
        rows.append({"backend": "legacy (NumPy, workshop)", "population": n, "ms_per_step": ms,
                     "bike_steps_per_s": n / ms * 1000})  # fmt: skip
        print(f"legacy  P={n:4d}  {ms:9.1f} ms/step", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy-sizes", type=int, nargs="*", default=[1, 2, 5, 10])
    parser.add_argument("--legacy-steps", type=int, default=3)
    parser.add_argument("--sizes", type=int, nargs="*", default=[1, 16, 64, 256, 1024, 4096, 16384])
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--devices", nargs="*", default=["cpu"])
    parser.add_argument("--out", default="figures/benchmark.json")
    args = parser.parse_args()

    from genetic_bike.benchmark import run_benchmark
    from genetic_bike.plots import plot_benchmark

    rows = time_legacy(args.legacy_sizes, args.legacy_steps)
    rows += run_benchmark(args.devices, args.sizes, steps=args.steps)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    plot_benchmark(rows, out.with_suffix(".png"), title="Simulation throughput: legacy vs batched PyTorch")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
