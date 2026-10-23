# Architecture

```
src/genetic_bike/
├── config.py      dataclasses for every setting, YAML load/save, key=value overrides
├── device.py      "auto" / cpu / cuda / mps selection and dtype handling
├── terrain.py     multi-track height fields, O(1) height and slope lookup
├── genome.py      28 normalised genes  <->  batched BikeParams tensors
├── physics.py     batched mass-spring-contact simulator (Simulator)
├── ga.py          GeneticAlgorithm and RandomSearch (ask/tell)
├── metrics.py     per-bike traits and per-generation population statistics
├── evolve.py      Evaluator (multi-track fitness), the evolution loop, run I/O
├── plots.py       static analysis figures (matplotlib)
├── viz.py         race animations and the champion-evolution animation
├── export.py      run -> JSON for the web player
├── benchmark.py   throughput measurements
└── cli.py         `genetic-bike` command line
```

## Data flow of one generation

```mermaid
flowchart TB
    subgraph opt [optimizer: ga.py]
      A["population (P, 28) in [0,1]"]
    end
    A -- ask --> B["repeat x T tracks<br/>(P·T, 28)"]
    B --> C["decode → BikeParams<br/>nodes (P·T,4,2), mass, radius,<br/>torque, k, c, rest length"]
    C --> D["Simulator.simulate<br/>15 000 × compiled step"]
    T["Terrain<br/>heights (T, N)"] --> D
    D --> E["distance (P·T,) → view (T, P)<br/>→ mean over tracks"]
    E -- tell --> A
    E --> F["metrics.summarize<br/>history.csv row"]
```

## Tensor layout

Everything about a population lives in a few tensors whose first dimension is the
bike index. No Python object represents an individual bike.

| tensor | shape | meaning |
|---|---|---|
| `genomes` | `(P, 28)` | normalised genes |
| `params.nodes` | `(P, 4, 2)` | node coordinates in the bike frame |
| `params.mass` | `(P, 4)` | node masses |
| `params.radius`, `params.torque` | `(P, 2)` | wheel radii and motor torques |
| `params.stiffness`, `damping`, `rest_length` | `(P, 6)` | per-spring constants |
| `state.pos`, `state.vel` | `(P, 4, 2)` | positions and velocities |
| `state.angle`, `state.omega` | `(P, 2)` | wheel angles and spins |
| `tracks` | `(P,)` | terrain track index of each bike |
| `terrain.heights`, `slopes` | `(T, N)` | stacked height fields |

The six springs are an edge list `EDGES = ((0,1),(0,2),(0,3),(1,2),(1,3),(2,3))`
gathered with two index tensors, so spring vectors for all bikes are
`pos[:, j] - pos[:, i]` with shape `(P, 6, 2)`. Spring forces are scattered back to
the nodes with the incidence matrix (`einsum("en,pec->pnc", A, f·u)`). The
original code instead built dense 4×4 matrices per bike in Python loops.

## One simulation step

`Simulator._advance(state, book, params, tracks, t)` is a *pure function of
tensors*:

1. `accelerations()` computes gravity, drag, spring and contact forces and the
   wheel torques for all bikes;
2. `_integrate()` applies semi-implicit Euler (or RK4);
3. termination tests run on the proposed state: non-finite values, body–ground
   contact, progress for stall detection, finish line;
4. `torch.where` merges the result. Running bikes take the new state, while
   stopped bikes keep their old position and get zero velocity, so they are
   *frozen*.

There is no Python branching on tensor values inside the step, no `.item()`, and
no in-place writes to tensors that could require gradients. As a result:

* `torch.compile` can trace the whole step into a few fused kernels (5–8× faster
  on a CPU);
* the step is **differentiable**: `tests/test_physics.py::test_simulation_is_differentiable`
  back-propagates through a rollout to the genome. This is the hook for
  gradient-based design optimisation in future work.

The only host synchronisation in the loop is the early-exit check, done every
`check_every = 50` steps: once every bike has stopped, the rollout ends.

## Ask/tell optimisers

```python
opt = GeneticAlgorithm(cfg.ga, n_genes=28, generator=gen)
for generation in range(cfg.ga.generations):
    genomes = opt.ask()                   # (P, 28)
    params, result = evaluator(genomes)   # batched physics on T tracks
    opt.tell(result.fitness)              # selection + variation
```

The optimiser never sees bikes or physics, and the evaluator never sees
selection or mutation. New optimisers (CMA-ES, novelty search, gradient ascent
through the differentiable simulator) can be added by implementing
`_next_generation`, or by bypassing `ask/tell` entirely.

## Devices

`device.resolve_device("auto")` picks CUDA, then Apple MPS, then CPU. An explicit
`"cuda"` fails early with a clear message if no GPU is usable. The terrain is
generated in float64 on the CPU from a seeded generator and then moved, so
tracks are identical on every device. The GA's random numbers come from a
`torch.Generator` on the evaluation device (for CUDA) or the CPU.

## Run directory

`evolve()` writes everything needed to analyse or re-render a run, without
re-running it:

| file | content |
|---|---|
| `config.yaml` | the full configuration (re-run with `--config`) |
| `history.csv` | one row per generation: `<metric>_{mean,std,q10,median,q90,champion}`, diversity, termination shares, timings |
| `champions.npy` | `(generations, 28)` best genome of every generation |
| `populations.npz` | every genome, its fitness, per-track fitness and status for every generation |
| `summary.json` | headline numbers, timings, device, the best champion's genes |

`evolve.Run.load(path)` reads it back.
