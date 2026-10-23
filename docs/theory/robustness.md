# Chaos and robust fitness

## Bikes are chaotic

Whether a bike flips on a bump depends sensitively on its exact speed and
attitude when it hits it. Small differences grow at every impact, so the
system is **chaotic**: two simulations that differ only by floating-point
rounding eventually diverge completely.

This was observed directly. The same champion genomes replayed with the
compiled engine (`torch.compile` fuses operations, which changes rounding in the
last bit) and with the eager engine reached very different distances:

| champion of generation | compiled (as during evolution) | eager |
|---|---|---|
| 1 | 177.7 m | 101.9 m |
| 13 | 262.5 m | 162.1 m |
| 40 | 289.3 m | 142.5 m |

Each path is perfectly deterministic, so replaying with the *same* numerical path
reproduces the result to the last digit (this is tested). But the
distance reached on one exact track is partly a property of the design and
partly *luck*. With single-track fitness, evolution happily selects lucky
trajectories, and the resulting champions do not transfer to a GPU, to another
PyTorch version, or to a slightly different track.

## Fitness as an expectation over tracks

The fix is to treat the track as a random variable and to optimise the
*expected* distance:

\[
F(\mathbf{g}) = \mathbb{E}_{\tau \sim \mathcal{T}}\big[D(\mathbf{g}, \tau)\big]
\approx \frac{1}{T}\sum_{k=1}^{T} D(\mathbf{g}, \tau_k),
\]

where \(\mathcal{T}\) is the distribution of procedurally generated tracks
(same generator settings, different seeds). By default \(T = 4\) training tracks
are used. The estimator's variance falls like \(1/T\), and a design only scores
well if it is good on *all* tracks.

The batched engine makes this essentially free to implement: the \(P\) genomes are
repeated \(T\) times and each copy gets a track index, so a single batch of
\(P\cdot T\) bikes is simulated. Track lookups use a flat index
`track * N + i` into the stacked height fields. Alternative aggregates are
available (`ga.aggregate`): `median`, or `min` for a pessimistic,
worst-case design.

## Measuring over-fitting

Champions are re-evaluated on **held-out tracks** (seeds offset by 1000, never seen
during evolution) with `genetic-bike generalize`. Comparing runs trained on 1
track with runs trained on 4 tracks measures how much the single-track
champions over-fit (see [Results](../results.md)).

## Reproducibility contract

* For a fixed seed, device type, PyTorch version and `sim.compile` setting, a run
  is bit-for-bit reproducible.
* Replays (`genetic-bike replay`, `export-web`) use the run's saved
  configuration and the same numerical path, so the replayed distance on track 0
  equals the per-track distance evolution recorded.
* Across devices (CPU vs CUDA) individual trajectories differ. Multi-track
  fitness makes the *statistics* of a run comparable even though single
  trajectories are not.
