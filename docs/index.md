# Genetic Bike

**Evolving two-wheeled mass–spring vehicles with a genetic algorithm and a batched, GPU-ready PyTorch physics engine.**

[![The interactive web player](assets/player_light.gif#only-light){ width="820" }](player/index.html)
[![The interactive web player](assets/player_dark.gif#only-dark){ width="820" }](player/index.html)

*The [interactive web player](player/index.html): champions of four generations race on the same track while the
chart shows the evolution of the champion and the population.*

Each bike has four point masses: two motorised wheels and two body nodes, joined by six damped springs.
Its 28 genes encode the geometry, the masses, the wheel radii, the motor torques and the spring constants.
A genetic algorithm breeds bikes that travel as far as possible over procedurally generated terrain that
gets rougher with distance.

<div class="grid cards" markdown>

- :material-play-circle: **[Interactive player](player/index.html)**: watch evolved bikes race in your browser,
  choose generations, and plot any metric
- :material-file-document: **[PDF report](assets/report.pdf)**: the full write-up, from theory to results
- :material-rocket-launch: **[Getting started](getting-started.md)**: install, run, Docker, GPU
- :material-chart-line: **[Results](results.md)**: what evolution discovers, GA vs random search, generalisation

</div>

## What is inside

| | |
|---|---|
| [Evolutionary algorithms](theory/evolution.md) | real-coded GA: tournament selection, simulated binary crossover, Gaussian mutation, elitism, and the random-search baseline |
| [Physics of the bikes](theory/physics.md) | damped springs, rigid spinning wheels, penalty contact, regularised Coulomb friction, motors, procedural terrain |
| [Numerical integration](theory/integration.md) | symplectic Euler, stability bounds that fix the time step for every genome, validation against analytic solutions |
| [Chaos and robust fitness](theory/robustness.md) | why a single track rewards luck, and multi-track fitness |
| [Architecture](implementation/architecture.md) | batched tensor layout, the pure step function, ask/tell, run files |
| [Performance](implementation/performance.md) | from the workshop code to compiled batched kernels |
| [Visualisation](implementation/visualization.md) | analysis figures, race animations, the web player |
| [Development](development.md) | history, tests, CI/CD, Docker |

## In one minute

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
genetic-bike evolve --config configs/quick.yaml
genetic-bike report runs/quick
```

## Credits

Started as a group project at an ICTP workshop (SMR 3696, 2024) by Alireza Astane, Milan Kočí,
Aref Ghorbani and ikemmerer. Version 2 (batched PyTorch engine, documentation and report) by Alireza Astane.
