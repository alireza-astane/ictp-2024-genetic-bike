# Development

## History

The project started as a group project at the end of an ICTP workshop
(activity SMR 3696, 2024), by **Alireza Astane, Milan Kočí, Aref Ghorbani and
ikemmerer**. The goal was a BoxCar2D-style experiment:
evolve two-wheeled vehicles made of springs with a genetic algorithm. The team
built the simulator, the GA, the visualisation, the tests, the CI pipeline and
the Docker image. The original code is preserved unchanged in
[`legacy/`](https://github.com/alireza-astane/ictp-2024-genetic-bike/tree/main/legacy).

The workshop version was too slow to show evolution, for three reasons:

1. **Contact detection cost.** Every wheel's distance to all 10⁶ ground samples
   was computed at every RK4 sub-step (0.33 s per step for a single bike,
   6.4 s for ten).
2. **Physics bugs.** Displacements were missing a factor of Δt, wheels sank
   into the ground, the second wheel's torque was ignored, and damping acted on
   absolute velocities.
3. **No connection between GA and simulator.** The GA's bit-string encoding was
   not wired to the simulator.

Version 2 keeps the idea and the team's infrastructure (tests, CI/CD, Docker)
and rebuilds the core as a batched PyTorch engine.

## Tests

```bash
pip install -e ".[dev]"
pytest                    # ~1 minute on a laptop CPU
pytest -m "not slow"      # (all current tests are fast)
```

| file | covers |
|---|---|
| `tests/test_physics.py` | analytic checks (free fall, spring period, energy), contact, friction, motor speed limit, crash detection, numerical stability, batch independence, differentiability, CPU/CUDA agreement (skipped without a GPU) |
| `tests/test_terrain_genome.py` | terrain determinism, slope limit, interpolation, multi-track lookup, genome encoding |
| `tests/test_ga.py` | bounds, SBX mean preservation, tournament pressure, elitism monotonicity, GA beats random search, reproducibility |
| `tests/test_evolve.py` | end-to-end runs, saved files, replay reproduces recorded fitness, the CLI |

## Code style

`ruff check src tests` and `ruff format src tests` (configured in
`pyproject.toml`, line length 120). CI fails on lint errors.

## CI/CD

Both pipelines from the workshop are kept and extended.

**GitHub Actions** (`.github/workflows/ci-cd.yml`):

| job | does |
|---|---|
| `lint` | ruff check + format check |
| `test` | pytest on Python 3.10 and 3.12 with CPU-only PyTorch, then a CLI smoke run (evolve → report → export) whose output is uploaded as an artifact |
| `docker` | builds the CPU image (with layer caching); on `main` it is pushed to `ghcr.io/<owner>/genetic-bike` |
| `report` | compiles the LaTeX report to PDF |
| `docs` / `deploy-pages` | builds this site with MkDocs (including the PDF and the web player) and deploys it to GitHub Pages from `main` |

**GitLab CI** (`.gitlab-ci.yml`) mirrors this: lint → test → docker build (Docker-in-Docker, pushes to
the GitLab registry on the default branch) → report → pages.

## Docker

| file | image |
|---|---|
| `Dockerfile` | `python:3.12-slim` + CPU-only PyTorch + `g++` for `torch.compile`; entry point `genetic-bike` |
| `Dockerfile.cuda` | `pytorch/pytorch` CUDA runtime + the package; run with `--gpus all` |
| `docker-compose.yml` | services `cpu`, `gpu` and `docs` (live documentation server on port 8000) |

## Documentation and report

```bash
pip install -e ".[docs]"
mkdocs serve                       # http://127.0.0.1:8000
cd report && latexmk -pdf report.tex
```

## README animations

```bash
genetic-bike replay runs/showcase --generations 1 10 30 -1 --layout lanes --speed 2 --out docs/assets/hero.gif
genetic-bike replay runs/showcase --generations 97 --duration 60 --speed 2 --out docs/assets/best_bike.gif
python scripts/record_player.py --theme light --out docs/assets/player_light   # records the web player
python scripts/record_player.py --theme dark  --out docs/assets/player_dark
```

The player accepts URL parameters (`?run=showcase.json&preset=spread&metric=total_mass&t=12&theme=dark`),
which is how `record_player.py` captures exact frames. They are also handy for sharing a particular view.

## Repository layout

```
configs/          YAML configurations (default, quick, trials)
docs/             this site; docs/player/ is the interactive web player
legacy/           the original workshop code, unchanged
report/           LaTeX report (report.tex) and its figures
scripts/          experiment and benchmark scripts
src/genetic_bike/ the package
tests/            pytest suite
```
