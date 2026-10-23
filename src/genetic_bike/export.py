"""Export runs to compact JSON for the interactive web player (``web/``).

The player is a dependency-free HTML5 canvas app; each run becomes one JSON
file containing the terrain, the per-generation statistics and replays of
selected champions, so it can be served statically (e.g. GitHub Pages).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from . import genome as gn
from .evolve import Evaluator, Run
from .metrics import METRICS
from .physics import STATUS_NAMES


def select_generations(n_generations: int, n: int, best: int | None = None) -> list[int]:
    """Evenly spaced 1-based generations, always including the first, the last and ``best``."""
    picks = set(np.unique(np.linspace(1, n_generations, n).round().astype(int)).tolist())
    if best is not None:
        picks.add(int(best))
    return sorted(picks)


def _r(a, digits=3):
    return np.round(np.asarray(a, dtype=np.float64), digits).tolist()


def export_run(
    run_dir: str | Path,
    out: str | Path,
    n_champions: int = 12,
    fps: int = 25,
    duration: float | None = None,
    terrain_step: float = 0.2,
    device: str = "cpu",
) -> Path:
    """Write ``out`` (a .json file) for the run stored in ``run_dir``."""
    run = Run.load(run_dir)
    cfg = run.config
    cfg.device = device
    evaluator = Evaluator.from_config(cfg)
    n_gen = len(run.champions)
    gens = select_generations(n_gen, n_champions, run.summary.get("best_generation"))
    genomes = torch.stack([run.champion(g) for g in gens])
    dt = cfg.sim.dt
    record_every = max(1, int(round(1.0 / (fps * dt))))
    params, result = evaluator.replay(
        genomes, track=0, duration=duration or cfg.sim.duration, record_every=record_every
    )

    terrain = evaluator.terrain
    stride = max(1, int(round(terrain_step / terrain.dx)))
    heights = terrain.profile(0).cpu().numpy()[::stride]

    champions = []
    for b, g in enumerate(gens):
        pos = result.positions[:, b].numpy()  # (T, 4, 2)
        ang = result.angles[:, b].numpy()  # (T, 2)
        alive = result.alive[:, b].numpy()
        # trim the frozen tail after the bike stopped (the player holds the last frame)
        last = int(np.nonzero(alive)[0].max()) + 2 if alive.any() else 1
        frames = np.concatenate([pos.reshape(len(pos), 8), ang], axis=1)[:last]
        champions.append(
            {
                "generation": g,
                "fitness": round(float(result.fitness[b]), 2),
                "mean_fitness": round(float(run.history["fitness_best"][g - 1]), 2),
                "status": STATUS_NAMES[int(result.status[b])],
                "radius": _r(params.radius[b].cpu()),
                "mass": _r(params.mass[b].cpu()),
                "stiffness": _r(params.stiffness[b].cpu(), 1),
                "genes": {k: round(v, 4) for k, v in gn.describe(genomes[b]).items()},
                "frames": _r(frames),
            }
        )

    hist = run.history
    keep = ["generation", "fitness_best", "best_so_far", "diversity"]
    keep += [f"{m}_{s}" for m in METRICS for s in ("mean", "q10", "q90", "champion")]
    keep += [f"frac_{s}" for s in STATUS_NAMES[1:]]
    data = {
        "format": 1,
        "meta": {
            "name": cfg.name,
            "algorithm": cfg.ga.algorithm,
            "seed": cfg.seed,
            "population": cfg.ga.population,
            "generations": n_gen,
            "best_fitness": round(float(run.summary["best_fitness"]), 2),
            "best_generation": run.summary["best_generation"],
            "frame_dt": record_every * dt,
            "tracks": cfg.terrain.tracks,
            "metrics": {m: {"label": lbl, "unit": unit} for m, (lbl, unit) in METRICS.items()},
        },
        "terrain": {"dx": terrain.dx * stride, "heights": _r(heights)},
        "history": {k: _r(hist[k], 4) for k in keep if k in hist},
        "champions": champions,
    }
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":")))
    return out


def write_index(directory: str | Path) -> Path:
    """List every run JSON in ``directory`` in an ``index.json`` the player reads."""
    directory = Path(directory)
    entries = []
    for f in sorted(directory.glob("*.json")):
        if f.name == "index.json":
            continue
        meta = json.loads(f.read_text())["meta"]
        entries.append({"file": f.name, "name": meta["name"], "algorithm": meta["algorithm"],
                        "best_fitness": meta["best_fitness"], "tracks": meta.get("tracks", 1)})  # fmt: skip
    # fitness is only comparable between runs with the same number of training tracks:
    # most tracks first, then best run first (the player opens the first entry)
    entries.sort(key=lambda e: (-e["tracks"], -e["best_fitness"]))
    path = directory / "index.json"
    path.write_text(json.dumps({"runs": entries}, indent=1))
    return path
