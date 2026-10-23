"""Configuration dataclasses and YAML (de)serialisation.

Every tunable number of the project lives here, grouped by subsystem.  A run is
fully described by a :class:`RunConfig`, which is saved next to its results so
that any experiment can be reproduced from its output folder alone.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class TerrainConfig:
    """Procedural height-field terrain ``y = h(x)``."""

    length: float = 400.0  # metres of track
    dx: float = 0.05  # grid spacing of the height field [m]
    flat_start: float = 8.0  # flat run-up before the bumps begin [m]
    roughness: float = 1.0  # global amplitude multiplier
    ramp: float = 0.12  # amplitude growth per metre (difficulty increases with x)
    max_amplitude: float = 14.0  # cap for the noise amplitude [m]
    max_slope: float = 1.2  # steepest allowed slope dh/dx (0 disables the limit)
    octaves: int = 5  # number of noise octaves
    base_wavelength: float = 16.0  # wavelength of the coarsest octave [m]
    seed: int = 0
    tracks: int = 4  # every genome is evaluated on this many tracks (seeds seed, seed+1, ...)


@dataclass
class SimConfig:
    """Physical constants and numerical settings of the simulator."""

    dt: float = 0.004  # integration step [s]
    duration: float = 60.0  # max simulated time per evaluation [s]
    gravity: float = 9.81  # [m/s^2], acts in -y
    integrator: str = "semi_implicit_euler"  # or "rk4"
    compile: bool = False  # torch.compile the step (5-8x faster after a one-off compile)
    # ground contact (penalty method, per unit mass so it is mass independent)
    contact_stiffness: float = 2.0e4  # [1/s^2]
    contact_damping: float = 120.0  # [1/s]
    friction: float = 1.0  # Coulomb friction coefficient
    slip_velocity: float = 0.05  # regularisation of Coulomb friction [m/s]
    rolling_resistance: float = 0.02  # angular damping of the wheels [1/s]
    max_wheel_speed: float = 12.0  # motor no-load angular speed [rad/s]
    air_drag: float = 0.01  # linear drag on every node [1/s]
    start_x: float = 3.0  # x of the bike's centre at t = 0 [m]
    drop_height: float = 0.3  # gap between lowest wheel and the ground at t = 0 [m]
    body_radius: float = 0.1  # body nodes "die" when they come this close to the ground
    stall_time: float = 4.0  # stop a bike that made no progress for this long [s]
    stall_progress: float = 0.25  # progress needed within ``stall_time`` [m]
    check_every: int = 50  # steps between (synchronising) early-exit checks


@dataclass
class GAConfig:
    """Genetic algorithm hyper-parameters (operators act on the [0, 1] genome)."""

    population: int = 256
    generations: int = 60
    elites: int = 4
    tournament_size: int = 3
    crossover_prob: float = 0.9
    sbx_eta: float = 10.0  # SBX distribution index (larger -> children closer to parents)
    mutation_prob: float = 0.08  # per-gene mutation probability
    mutation_sigma: float = 0.08  # std of the Gaussian mutation in normalised units
    algorithm: str = "ga"  # "ga" or "random" (random-search baseline)
    aggregate: str = "mean"  # how per-track distances become one fitness: "mean", "median" or "min"


@dataclass
class RunConfig:
    """Top-level configuration of an evolution run."""

    name: str = "default"
    seed: int = 42
    device: str = "auto"  # "auto", "cpu", "cuda", "cuda:1", "mps"
    dtype: str = "float32"
    output_dir: str = "runs"
    terrain: TerrainConfig = field(default_factory=TerrainConfig)
    sim: SimConfig = field(default_factory=SimConfig)
    ga: GAConfig = field(default_factory=GAConfig)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunConfig:
        data = dict(data)
        sub = {
            "terrain": TerrainConfig,
            "sim": SimConfig,
            "ga": GAConfig,
        }
        kwargs: dict[str, Any] = {}
        for key, value in data.items():
            if key in sub:
                kwargs[key] = _build(sub[key], value or {})
            else:
                _check_field(cls, key)
                kwargs[key] = value
        return cls(**kwargs)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))

    @classmethod
    def load(cls, path: str | Path) -> RunConfig:
        return cls.from_dict(yaml.safe_load(Path(path).read_text()) or {})

    def override(self, assignments: list[str]) -> RunConfig:
        """Return a copy with ``section.key=value`` overrides applied.

        Values are parsed with YAML, so ``ga.population=512`` gives an int and
        ``sim.integrator=rk4`` a string.
        """
        data = self.to_dict()
        for item in assignments:
            if "=" not in item:
                raise ValueError(f"override {item!r} is not of the form key=value")
            key, raw = item.split("=", 1)
            target = data
            *parents, leaf = key.strip().split(".")
            for parent in parents:
                if parent not in target or not isinstance(target[parent], dict):
                    raise KeyError(f"unknown config section {parent!r} in {key!r}")
                target = target[parent]
            if leaf not in target:
                raise KeyError(f"unknown config key {key!r}")
            target[leaf] = yaml.safe_load(raw)
        return RunConfig.from_dict(data)


def _check_field(cls: type, key: str) -> None:
    names = {f.name for f in dataclasses.fields(cls)}
    if key not in names:
        raise KeyError(f"unknown key {key!r} for {cls.__name__}")


def _build(cls: type, values: dict[str, Any]):
    for key in values:
        _check_field(cls, key)
    return cls(**values)
