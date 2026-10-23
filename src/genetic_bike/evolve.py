"""The evolution loop: evaluate, record, breed — and save everything to disk.

A run directory contains everything needed to analyse or re-render the run
without re-running evolution::

    runs/<name>/
        config.yaml       full configuration (re-run with --config)
        history.csv       one row of population statistics per generation
        champions.npy     (generations, 28) best normalised genome per generation
        populations.npz   genomes, fitness (aggregate and per track) and status of every individual
        summary.json      headline numbers, timings and the champion's genes
"""

from __future__ import annotations

import csv
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import genome as gn
from .config import RunConfig
from .device import describe, resolve_device, resolve_dtype
from .ga import make_optimizer
from .metrics import population_metrics, summarize
from .physics import SimResult, Simulator
from .terrain import Terrain


@dataclass
class Evaluator:
    """Bundles terrain + simulator and evaluates batches of genomes.

    Every genome is simulated once per terrain track, all in one batch of
    ``P * T`` bikes, and the per-track distances are aggregated into a single
    fitness (mean by default).
    """

    terrain: Terrain
    simulator: Simulator
    device: torch.device
    dtype: torch.dtype
    aggregate: str = "mean"

    @classmethod
    def from_config(cls, cfg: RunConfig) -> Evaluator:
        device = resolve_device(cfg.device)
        dtype = resolve_dtype(cfg.dtype, device)
        terrain = Terrain.generate(cfg.terrain, device=device, dtype=dtype)
        return cls(terrain, Simulator(terrain, cfg.sim), device, dtype, cfg.ga.aggregate)

    @torch.inference_mode()
    def __call__(self, genomes: torch.Tensor, **kwargs) -> tuple[gn.BikeParams, SimResult]:
        """Fitness of every genome aggregated over all tracks."""
        genomes = genomes.to(self.device, self.dtype)
        P, T = genomes.shape[0], self.terrain.n_tracks
        params = gn.decode(genomes)
        tracks = torch.arange(T, device=self.device).repeat_interleave(P)
        raw = self.simulator.simulate(gn.decode(genomes.repeat(T, 1)), tracks=tracks, **kwargs)
        per_track = raw.fitness.view(T, P)
        if self.aggregate == "mean":
            fitness = per_track.mean(0)
        elif self.aggregate == "median":
            fitness = per_track.median(0).values
        elif self.aggregate == "min":
            fitness = per_track.min(0).values
        else:
            raise ValueError(f"unknown fitness aggregate {self.aggregate!r}")
        result = SimResult(
            fitness=fitness,
            status=raw.status.view(T, P)[0],
            time_alive=raw.time_alive.view(T, P).mean(0),
            steps=raw.steps,
            track_fitness=per_track,
            track_status=raw.status.view(T, P),
        )
        return params, result

    @torch.inference_mode()
    def replay(self, genomes: torch.Tensor, track: int = 0, **kwargs) -> tuple[gn.BikeParams, SimResult]:
        """Simulate genomes on a single track (e.g. with ``record_every`` for animations).

        Uses the same simulator (and so the same numerics) as evaluation, so the
        distance reached on track ``track`` matches what evolution measured.
        """
        genomes = genomes.to(self.device, self.dtype)
        params = gn.decode(genomes)
        tracks = torch.full((genomes.shape[0],), track, device=self.device, dtype=torch.long)
        return params, self.simulator.simulate(params, tracks=tracks, **kwargs)


def make_generator(seed: int, device: torch.device) -> torch.Generator:
    # random numbers for evolution are drawn on the evaluation device; results
    # are reproducible per device type, but CPU and CUDA streams differ
    gen = torch.Generator(device=device if device.type == "cuda" else "cpu")
    gen.manual_seed(seed)
    return gen


def evolve(
    cfg: RunConfig,
    run_dir: str | Path | None = None,
    progress: bool = True,
    callback: Callable[[int, dict[str, float]], None] | None = None,
) -> Path:
    """Run one evolution and write its results; returns the run directory."""
    torch.manual_seed(cfg.seed)
    evaluator = Evaluator.from_config(cfg)
    device, dtype = evaluator.device, evaluator.dtype
    run_dir = Path(run_dir) if run_dir is not None else Path(cfg.output_dir) / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(run_dir / "config.yaml")

    gen = make_generator(cfg.seed, device)
    opt_device = gen.device if gen.device.type == "cuda" else torch.device("cpu")
    optimizer = make_optimizer(cfg.ga, gn.N_GENES, gen, device=opt_device, dtype=dtype)

    history: list[dict[str, float]] = []
    champions, pop_genomes, pop_fitness, pop_status, track_fitness = [], [], [], [], []
    best_so_far = float("-inf")
    t_start = time.perf_counter()
    if progress:
        print(f"[{cfg.name}] device={describe(device)} population={cfg.ga.population} "
              f"generations={cfg.ga.generations} algorithm={cfg.ga.algorithm}")  # fmt: skip

    for g in range(cfg.ga.generations):
        t0 = time.perf_counter()
        genomes = optimizer.ask()
        params, result = evaluator(genomes)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        row = {"generation": g + 1}
        row.update(summarize(population_metrics(params, result), genomes, result))
        best_so_far = max(best_so_far, row["fitness_best"])
        row["best_so_far"] = best_so_far
        row["eval_seconds"] = elapsed
        row["sim_steps"] = result.steps
        history.append(row)

        champions.append(genomes[torch.argmax(result.fitness)].detach().cpu().float().numpy())
        track_fitness.append(result.track_fitness.detach().cpu().float().numpy())
        pop_genomes.append(genomes.detach().cpu().float().numpy())
        pop_fitness.append(result.fitness.detach().cpu().float().numpy())
        pop_status.append(result.status.detach().cpu().numpy().astype(np.int8))

        optimizer.tell(result.fitness)
        if callback:
            callback(g, row)
        if progress:
            print(f"  gen {g + 1:4d}  best {row['fitness_best']:7.1f} m  mean {row['fitness_mean']:6.1f} m  "
                  f"crashed {100 * row['frac_crashed']:5.1f}%  diversity {row['diversity']:.3f}  "
                  f"({elapsed:.1f}s)", flush=True)  # fmt: skip

    total = time.perf_counter() - t_start
    _write_history(run_dir / "history.csv", history)
    np.save(run_dir / "champions.npy", np.stack(champions))
    np.savez_compressed(
        run_dir / "populations.npz",
        genomes=np.stack(pop_genomes),
        fitness=np.stack(pop_fitness),
        status=np.stack(pop_status),
        track_fitness=np.stack(track_fitness),
    )
    best_gen = int(np.argmax([r["fitness_best"] for r in history]))
    summary = {
        "name": cfg.name,
        "algorithm": cfg.ga.algorithm,
        "seed": cfg.seed,
        "device": describe(device),
        "torch": torch.__version__,
        "generations": cfg.ga.generations,
        "population": cfg.ga.population,
        "tracks": cfg.terrain.tracks,
        "evaluations": cfg.ga.generations * cfg.ga.population,
        "best_fitness": history[best_gen]["fitness_best"],
        "best_generation": best_gen + 1,
        "first_generation_best": history[0]["fitness_best"],
        "total_seconds": total,
        "seconds_per_generation": total / max(1, cfg.ga.generations),
        "champion": gn.describe(torch.from_numpy(champions[best_gen])),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    if progress:
        print(f"[{cfg.name}] best {summary['best_fitness']:.1f} m (generation {best_gen + 1}) "
              f"in {total:.0f}s -> {run_dir}")  # fmt: skip
    return run_dir


def _write_history(path: Path, rows: list[dict[str, float]]) -> None:
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_held_out(
    cfg: RunConfig, genomes: torch.Tensor, n_tracks: int = 16, seed_offset: int = 1000
) -> torch.Tensor:
    """Distances of ``genomes`` on ``n_tracks`` unseen tracks, shape ``(n_tracks, P)``.

    The held-out tracks use the same generator settings as training but seeds
    starting at ``cfg.terrain.seed + seed_offset``, so they never overlap.
    """
    held = RunConfig.from_dict(cfg.to_dict())
    held.terrain.seed = cfg.terrain.seed + seed_offset
    held.terrain.tracks = n_tracks
    _, result = Evaluator.from_config(held)(genomes)
    return result.track_fitness


# --------------------------------------------------------------------- loading
@dataclass
class Run:
    """A finished run loaded back from disk."""

    path: Path
    config: RunConfig
    history: dict[str, np.ndarray]
    champions: np.ndarray
    summary: dict
    _populations: dict | None = None

    @classmethod
    def load(cls, path: str | Path) -> Run:
        path = Path(path)
        with (path / "history.csv").open() as fh:
            rows = list(csv.DictReader(fh))
        history = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
        return cls(
            path=path,
            config=RunConfig.load(path / "config.yaml"),
            history=history,
            champions=np.load(path / "champions.npy"),
            summary=json.loads((path / "summary.json").read_text()),
        )

    @property
    def populations(self) -> dict[str, np.ndarray]:
        if self._populations is None:
            with np.load(self.path / "populations.npz") as data:
                self._populations = {k: data[k] for k in data.files}
        return self._populations

    def champion(self, generation: int | None = None) -> torch.Tensor:
        """Normalised champion genome of a 1-based generation (default: best overall)."""
        if generation is None:
            generation = int(self.summary["best_generation"])
        if generation < 0:
            generation = len(self.champions) + 1 + generation
        return torch.from_numpy(self.champions[generation - 1]).float()
