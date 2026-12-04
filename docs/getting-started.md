# Getting started

## Install

Python ≥ 3.10 is required.

=== "CPU"

    ```bash
    git clone https://github.com/alireza-astane/ictp-2024-genetic-bike.git
    cd ictp-2024-genetic-bike
    pip install torch --index-url https://download.pytorch.org/whl/cpu   # small CPU-only wheel
    pip install -e ".[dev]"
    ```

=== "NVIDIA GPU"

    ```bash
    git clone https://github.com/alireza-astane/ictp-2024-genetic-bike.git
    cd ictp-2024-genetic-bike
    pip install torch            # default wheels include CUDA
    pip install -e ".[dev]"
    genetic-bike info            # should report "auto device : cuda:0 (...)"
    ```

=== "Docker"

    ```bash
    docker build -t genetic-bike .
    docker run --rm -v "$PWD/runs:/app/runs" genetic-bike evolve --config configs/quick.yaml

    # GPU (requires the NVIDIA Container Toolkit)
    docker build -f Dockerfile.cuda -t genetic-bike:cuda .
    docker run --rm --gpus all -v "$PWD/runs:/app/runs" genetic-bike:cuda \
        evolve --config configs/default.yaml --device cuda
    ```

    Or with compose: `docker compose run --rm cpu evolve --config configs/default.yaml`.

`torch.compile` (on by default for `evolve`) needs a C++ compiler on the CPU
(`g++`) and Triton on CUDA. If it is unavailable the simulator falls back to
eager mode with a warning.

## Evolve your first bikes

```bash
genetic-bike evolve --config configs/quick.yaml          # ~1 minute smoke run
genetic-bike evolve --config configs/default.yaml        # the showcase run (100 generations)
```

Every run writes a folder `runs/<name>/` (see [Architecture](implementation/architecture.md#run-directory)).
Useful options:

```bash
genetic-bike evolve --population 512 --generations 200 --device cuda
genetic-bike evolve --config configs/trials.yaml --seeds 1 2 3 4 5         # five independent trials
genetic-bike evolve --algorithm random --name baseline                     # random-search baseline
genetic-bike evolve --set terrain.tracks=8 sim.integrator=rk4 ga.mutation_prob=0.1
```

Any configuration key can be overridden with `--set section.key=value`. All keys
are listed with comments in `src/genetic_bike/config.py`, and a full example is
`configs/default.yaml`.

## Look at the results

```bash
genetic-bike report runs/showcase --animations              # figures in runs/showcase/figures/
genetic-bike replay runs/showcase --generations 1 -1        # first vs last champion GIF
genetic-bike report runs/ga_seed* runs/random_seed* --out figures/trials   # compare trials
genetic-bike generalize runs/showcase                       # champions on unseen tracks
genetic-bike export-web runs/showcase --out docs/player/data   # data for the web player
```

## Use it from Python

```python
import torch
from genetic_bike import RunConfig, Terrain, Simulator, decode
from genetic_bike.genome import reference_genome, random_genomes

cfg = RunConfig()
terrain = Terrain.generate(cfg.terrain)            # 4 tracks
sim = Simulator(terrain, cfg.sim)

genomes = torch.cat([reference_genome()[None], random_genomes(1023)])
with torch.inference_mode():
    result = sim.simulate(decode(genomes))         # 1024 bikes on track 0
print(result.fitness.max(), result.status_counts())
```

## Reproduce everything in the report

```bash
scripts/run_experiments.sh                 # all trials and ablations (JOBS=4 in parallel)
python scripts/benchmark_legacy.py         # speed of the workshop code vs the new engine
```
