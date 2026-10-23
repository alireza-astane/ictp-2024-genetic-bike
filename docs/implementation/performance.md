# Performance

Measured on a laptop CPU (Intel Core i5-10500H, 6 cores / 12 threads, PyTorch 2.7, float32) with
`python scripts/benchmark_legacy.py`. GPU numbers are not included because no GPU was available. Run
`genetic-bike benchmark --devices cpu cuda` on your own hardware.

![throughput](../assets/benchmark.png)

| engine | 1 bike | 16 bikes | 256 bikes | 1 024 bikes | 16 384 bikes |
|---|---|---|---|---|---|
| legacy (workshop, NumPy) | 0.33–1.0 s/step | 6.4–12.6 s/step (10 bikes) | — | — | — |
| batched PyTorch, eager | 0.67 ms | 0.71 ms | 0.96 ms | 1.49 ms | 6.7 ms |
| batched PyTorch, `torch.compile` | **0.081 ms** | **0.088 ms** | **0.142 ms** | **0.302 ms** | **0.79 ms** |

The legacy timings varied between runs on the same machine (the range is shown). All speedups below
use its *fastest* measurement.

- **Throughput.** The compiled engine reaches 2.1 × 10⁷ bike-steps per second at 16 384 bikes, while
  the legacy code manages about 1.6. The legacy cost grows linearly with the number of bikes, so batching
  gives it nothing.
- **Same task, similar batch size.** One simulated second for 10 bikes took the legacy code about
  640 s (100 steps of Δt = 10 ms). The new engine simulates 16 bikes for one second (250 steps of
  Δt = 4 ms) in 22 ms, about **3 × 10⁴ times faster**, with a smaller and stable time step.
- **Batching.** From 1 to 256 bikes the cost per step grows by less than 2×. Up to a few hundred bikes
  the step is dominated by fixed per-operation overhead, not arithmetic, which is why populations
  should be simulated together.
- **Compilation** gives a further 5–8× at every batch size, after a one-off compile of about 20 s.

## Where the legacy time went

`Environment.get_connection_info` compared every wheel with every one of the 10⁶ ground samples:

```python
tiled_ground = np.tile(self.ground, (self.n_bikes, 2, 1, 1)).transpose((2, 0, 1, 3))   # (10^6, P, 2, 2)
norm_distances = np.linalg.norm(tiled_ground - pos, axis=3)
```

This allocated and reduced a `(10⁶, P, 2, 2)` array four times per step (once per RK4 stage),
about 32·P MB of memory traffic per call. The new terrain is a height field, so the ground under a wheel
is found with one index computation and two gathers, independent of the track length.

## What a generation costs

A GA generation (256 genomes × 4 tracks = 1024 bikes, up to 15 000 steps) takes **about 7 s** on the
laptop CPU. A random-search generation takes about 5 s, because random bikes crash early and the rollout
exits when every bike has stopped. The 100-generation showcase run took 12 minutes.

Each run uses roughly one core: with ~1000 bikes the fused kernels are too small for multithreading to
pay off. Independent runs (trials, ablations) are therefore best executed in parallel, which
`scripts/run_experiments.sh` does (`JOBS=4`).

## GPUs

The same code runs on CUDA (`--device cuda`). The benchmark curve suggests what to expect. At ~1000
bikes per batch the step is still launch-overhead bound, and a GPU's benefit appears with batches of
tens of thousands of bikes (larger populations, more tracks per genome, or several runs in one batch).
`torch.compile` on CUDA generates fused Triton kernels, which reduces launch overhead the same way.
