# Genetic Bike

**Evolving two-wheeled mass–spring vehicles with a genetic algorithm and a batched, GPU-ready PyTorch physics engine.**

[![CI/CD](https://github.com/alireza-astane/Genetic_Bike/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/alireza-astane/Genetic_Bike/actions/workflows/ci-cd.yml)
[![Docs](https://img.shields.io/badge/docs-online-0072B2)](https://alireza-astane.github.io/Genetic_Bike/)
[![Player](https://img.shields.io/badge/web%20player-try%20it-D55E00)](https://alireza-astane.github.io/Genetic_Bike/player/)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20%7C%20CUDA%20%7C%20MPS-EE4C2C)

<p align="center">
  <img src="docs/assets/hero.gif" alt="Champions of generations 1, 10, 30 and 97 racing on the same track" width="640">
</p>

Each bike has four point masses: two motorised wheels and two body nodes, joined by six damped springs. Its
28 genes set where the nodes sit, how heavy they are, the wheel sizes, the motor torques and the spring
constants. A genetic algorithm breeds bikes that travel as far as possible over procedurally generated,
increasingly rough terrain. The whole population is simulated **at once** as a handful of tensors, so a
generation of 256 bikes × 4 tracks × 60 s takes a few seconds on a laptop CPU.

The animation shows the champions of generations 1, 10, 30 and 97 of one run on the same track. In 100
generations the best bike goes from **132 m to 343 m**, and the population average from **12 m to 252 m**.

## Highlights

- **Batched physics in PyTorch.** Springs damped along their axis, rigid spinning wheels, penalty contact,
  regularised Coulomb friction and DC-motor torque curves. Each step is pure, `torch.compile`-able
  (5–8× faster on a CPU) and differentiable. It runs on CPU, CUDA or Apple MPS (`--device auto`).
- **Real-coded GA** (tournament selection, SBX crossover, Gaussian mutation, elitism) behind an ask/tell
  interface, plus a random-search baseline.
- **Robust fitness.** The dynamics are chaotic, so each genome is scored on several tracks at once, and
  champions are checked on held-out tracks.
- **Analysis and visualisation.** Population statistics of 14 traits per generation, comparisons across
  trials, race animations, and an **[interactive web player](https://alireza-astane.github.io/Genetic_Bike/player/)**.
- **Documented end to end.** [Docs site](https://alireza-astane.github.io/Genetic_Bike/) with theory and
  implementation, plus a detailed [PDF report](https://alireza-astane.github.io/Genetic_Bike/assets/report.pdf)
  covering derivations, stability analysis and experiments.
- **Engineering.** pytest suite with analytic physics checks, ruff, GitHub Actions and GitLab CI,
  CPU and CUDA Docker images.

## Quick start

```bash
git clone https://github.com/alireza-astane/Genetic_Bike.git && cd Genetic_Bike
pip install torch --index-url https://download.pytorch.org/whl/cpu      # or a CUDA build of torch
pip install -e ".[dev]"

genetic-bike evolve --config configs/quick.yaml          # 1-minute smoke run
genetic-bike evolve --config configs/default.yaml        # the showcase run (~12 min on a laptop CPU)
genetic-bike report runs/showcase --animations           # figures
genetic-bike replay runs/showcase --generations 1 10 30 -1 --layout lanes   # the GIF above
```

With Docker:

```bash
docker build -t genetic-bike .
docker run --rm -v "$PWD/runs:/app/runs" genetic-bike evolve --config configs/default.yaml
# NVIDIA GPU
docker build -f Dockerfile.cuda -t genetic-bike:cuda .
docker run --rm --gpus all -v "$PWD/runs:/app/runs" genetic-bike:cuda evolve --config configs/default.yaml --device cuda
```

| command | what it does |
|---|---|
| `genetic-bike evolve` | run evolution (`--seeds 1 2 3` for trials, `--algorithm random` for the baseline, `--set key=value` for any setting) |
| `genetic-bike report RUN...` | figures for one run, or comparisons between several |
| `genetic-bike replay RUN` | animate champions of chosen generations on the same track (`--layout ghosts` or `lanes`) |
| `genetic-bike generalize RUN...` | score champions on unseen tracks |
| `genetic-bike export-web RUN...` | export runs for the web player |
| `genetic-bike benchmark` | measure simulation throughput on your hardware |
| `genetic-bike info` | show available devices |

## Results at a glance

<p align="center">
  <img src="docs/assets/best_bike.gif" alt="The best evolved bike driving its complete 60 s run" width="640"><br>
  <em>The best bike of the showcase run (generation 97): its complete 60 s run on track 0, 332.6 m without a crash
  (mean over the four training tracks: 343 m). Also available as <a href="docs/assets/best_bike.mp4">MP4</a>.</em>
</p>

<p align="center">
  <img src="docs/assets/fitness.png" width="48%" alt="distance per generation">
  <img src="docs/assets/comparison.png" width="48%" alt="GA vs random search">
</p>

<p align="center">
  <img src="docs/assets/champion_gallery.png" width="90%" alt="champion body plans across generations">
</p>

In the showcase run, evolution converges on **two large wheels, strong motors, a frame cut down to almost
the minimum mass, soft suspension springs and a centre of mass hanging below the axles**. Across five
independent trials, the GA's best bike averages **288 ± 35 m** against **200 ± 24 m** for random search
with the same budget. The GA *population* averages 216 m, the random one 12 m. Different seeds find
different designs, and one gets stuck in a local optimum. See the
[Results](https://alireza-astane.github.io/Genetic_Bike/results/) for the metrics and their spread within
each generation, the generalisation study (1 vs 4 training tracks) and the ablations.

## How it works

```mermaid
flowchart LR
    A["population (P, 28)"] -- ask --> B["repeat for T tracks"]
    B --> C["decode → batched bike tensors"]
    C --> D["Simulator: 15 000 compiled steps"]
    D --> E["distance (T, P) → mean"]
    E -- tell --> F["GA: tournament, SBX, mutation, elitism"]
    F --> A
```

- [Evolutionary algorithms](https://alireza-astane.github.io/Genetic_Bike/theory/evolution/): representation, selection pressure, SBX, mutation, elitism
- [Physics of the bikes](https://alireza-astane.github.io/Genetic_Bike/theory/physics/): springs, contact, friction, motors, terrain
- [Numerical integration](https://alireza-astane.github.io/Genetic_Bike/theory/integration/): symplectic Euler, stability bounds, validation tests
- [Chaos and robust fitness](https://alireza-astane.github.io/Genetic_Bike/theory/robustness/): why one track is not enough
- [Architecture](https://alireza-astane.github.io/Genetic_Bike/implementation/architecture/) and [performance](https://alireza-astane.github.io/Genetic_Bike/implementation/performance/)

## Project history and team

This started as a group project at the end of an ICTP workshop (SMR 3696, 2024) by **Alireza Astane,
Milan Kočí, Aref Ghorbani and ikemmerer**, who built the first simulator, GA, visualisation, tests,
CI pipeline and Docker image. That version was object-oriented and too slow (and too buggy) to show
evolution. Version 2 keeps the idea and the infrastructure and rebuilds the core as a batched tensor
engine. The original code is preserved unchanged in [`legacy/`](legacy/).

## Repository layout

```
src/genetic_bike/   package: config, terrain, genome, physics, ga, evolve, metrics, plots, viz, export, cli
tests/              pytest suite (physics validated against analytic solutions)
configs/            default (showcase), trials, quick (CI)
scripts/            run_experiments.sh, benchmark_legacy.py
docs/               MkDocs site; docs/player/ is the web player
report/             LaTeX report
legacy/             the original workshop code
```
