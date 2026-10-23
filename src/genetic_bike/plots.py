"""Static figures for analysing runs (used by the CLI, the docs and the report).

Single run
    * :func:`plot_fitness`        best / mean / spread of distance per generation
    * :func:`plot_metric_grid`    every metric: population mean, 10-90 % band, champion
    * :func:`plot_fitness_heatmap` distribution of fitness in every generation
    * :func:`plot_status`         why bikes stopped, per generation
    * :func:`plot_champion_gallery` the champion's body plan through the generations

Several runs (trials / seeds / algorithms)
    * :func:`plot_trials`         one metric, every trial overlaid + across-trial mean
    * :func:`plot_comparison`     mean +- std over seeds for groups of runs
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

from . import genome as gn  # noqa: E402
from .metrics import METRICS  # noqa: E402
from .physics import STATUS_NAMES  # noqa: E402
from .viz import GROUND_COLOR, GROUND_FILL, PALETTE  # noqa: E402

GEN_CMAP = LinearSegmentedColormap.from_list("gen", ["#9ecae1", "#3182bd", "#08306b"])
STATUS_COLORS = {
    "crashed": "#D55E00",
    "stalled": "#E69F00",
    "timeout": "#009E73",
    "numerical": "#999999",
    "finished": "#0072B2",
}

plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
        "axes.titlesize": 10,
        "legend.frameon": False,
    }
)


def _save(fig, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _label(metric: str) -> str:
    label, unit = METRICS.get(metric, (metric.replace("_", " "), ""))
    return f"{label} [{unit}]" if unit else label


# ----------------------------------------------------------------- single run
def plot_fitness(history: dict, path, title: str = "Distance travelled per generation") -> Path:
    gens = history["generation"]
    fig, ax = plt.subplots(figsize=(7, 4), dpi=130)
    ax.fill_between(gens, history["fitness_q10"], history["fitness_q90"], color=PALETTE[1], alpha=0.15,
                    label="population 10–90 %")  # fmt: skip
    ax.plot(gens, history["fitness_mean"], color=PALETTE[1], lw=1.8, label="population mean")
    ax.plot(gens, history["fitness_median"], color=PALETTE[1], lw=1, ls="--", label="population median")
    ax.plot(gens, history["fitness_best"], color=PALETTE[0], lw=2.2, label="champion")
    ax.set_xlabel("generation")
    ax.set_ylabel("distance travelled [m]")
    ax.set_title(title)
    ax.legend(loc="lower right")
    return _save(fig, path)


def plot_metric_grid(history: dict, path, metrics: Sequence[str] | None = None, title: str = "") -> Path:
    """Population mean, 10–90 % band and champion value for each metric."""
    metrics = list(metrics or [m for m in METRICS if f"{m}_mean" in history])
    n = len(metrics)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 2.8 * rows), dpi=110, squeeze=False)
    gens = history["generation"]
    for ax, m in zip(axes.flat, metrics):
        ax.fill_between(gens, history[f"{m}_q10"], history[f"{m}_q90"], color=PALETTE[0], alpha=0.15)
        ax.plot(gens, history[f"{m}_mean"], color=PALETTE[0], lw=1.6, label="mean")
        ax.plot(gens, history[f"{m}_champion"], color=PALETTE[1], lw=1.2, ls="--", label="champion")
        ax.set_title(_label(m))
        ax.set_xlabel("generation")
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    axes.flat[0].legend(loc="best", fontsize=8)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return _save(fig, path)


def plot_fitness_heatmap(fitness: np.ndarray, path, bins: int = 60, title: str = "Fitness distribution") -> Path:
    """``fitness`` is (generations, population); colour = share of the population."""
    gens, _ = fitness.shape
    top = max(1.0, float(np.nanmax(fitness)))
    edges = np.linspace(0, top * 1.02, bins + 1)
    hist = np.stack([np.histogram(np.clip(f, 0, None), bins=edges)[0] for f in fitness]).T.astype(float)
    hist /= fitness.shape[1]
    fig, ax = plt.subplots(figsize=(7, 4), dpi=130)
    mesh = ax.pcolormesh(np.arange(1, gens + 2) - 0.5, edges, np.log10(hist + 1e-3), cmap="magma_r",
                         shading="flat", vmin=-3, vmax=0)  # fmt: skip
    ax.plot(np.arange(1, gens + 1), fitness.max(1), color="white", lw=1.2, alpha=0.9)
    cbar = fig.colorbar(mesh, ax=ax, pad=0.01)
    cbar.set_label("share of population (log10)")
    ax.set_xlabel("generation")
    ax.set_ylabel("distance travelled [m]")
    ax.set_title(title)
    ax.grid(False)
    return _save(fig, path)


def plot_status(history: dict, path, title: str = "Why bikes stopped") -> Path:
    gens = history["generation"]
    fig, ax = plt.subplots(figsize=(7, 3.4), dpi=130)
    names = [s for s in STATUS_NAMES[1:] if f"frac_{s}" in history and history[f"frac_{s}"].any()]
    ax.stackplot(gens, *[100 * history[f"frac_{s}"] for s in names], labels=names,
                 colors=[STATUS_COLORS[s] for s in names], alpha=0.85)  # fmt: skip
    ax.set_xlim(gens[0], gens[-1])
    ax.set_ylim(0, 100)
    ax.set_xlabel("generation")
    ax.set_ylabel("population [%]")
    ax.set_title(title)
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    return _save(fig, path)


def draw_bike(ax, genome, color="#0072B2", offset=(0.0, 0.0), label: str | None = None) -> None:
    """Draw the body plan of one normalised genome (spring width ~ stiffness)."""
    p = gn.decode(genome.reshape(1, -1).float())
    nodes = p.nodes[0].numpy() + np.asarray(offset)
    radius = p.radius[0].numpy()
    k = p.stiffness[0].numpy()
    m = p.mass[0].numpy()
    for (a, b), kk in zip(gn.EDGES, k):
        ax.plot(*zip(nodes[a], nodes[b]), color=color, lw=0.5 + 2.5 * kk / 5000, alpha=0.9, solid_capstyle="round")
    for w in range(2):
        ax.add_patch(Circle(nodes[w], radius[w], fill=False, lw=1.8, ec=color))
        ax.plot(*nodes[w], "+", color=color, ms=4)
    ax.scatter(nodes[2:, 0], nodes[2:, 1], s=8 + 8 * m[2:], color=color, zorder=3)
    if label:
        ax.text(offset[0], offset[1] - 2.0, label, ha="center", va="top", fontsize=8)


def plot_champion_gallery(runs: Sequence, path, n_columns: int = 6, title: str = "Champion body plans") -> Path:
    """Rows = runs (trials), columns = evenly spaced generations."""
    rows = len(runs)
    fig, axes = plt.subplots(rows, 1, figsize=(1.9 * n_columns, 2.3 * rows), dpi=130, squeeze=False)
    for ax, run in zip(axes[:, 0], runs):
        gens = len(run.champions)
        chosen = np.unique(np.linspace(1, gens, n_columns).round().astype(int))
        fitness = run.history["fitness_best"]
        for c, g in enumerate(chosen):
            color = GEN_CMAP(c / max(1, len(chosen) - 1))
            draw_bike(ax, run.champion(int(g)), color=color, offset=(4.5 * c, 0.0),
                      label=f"gen {g}\n{fitness[g - 1]:.0f} m")  # fmt: skip
        ax.set_aspect("equal")
        ax.set_xlim(-2.5, 4.5 * (len(chosen) - 1) + 2.5)
        ax.set_ylim(-3.6, 2.8)
        ax.axis("off")
        ax.set_title(run.config.name, loc="left", fontsize=9)
    fig.suptitle(title)
    fig.tight_layout()
    return _save(fig, path)


def plot_terrain(terrain, path) -> Path:
    """Track 0 (the showcase track) filled, the other training tracks as thin lines."""
    xs = terrain.xs.cpu().numpy()
    all_h = terrain.heights.cpu().numpy()
    hs = all_h[0]
    fig, ax = plt.subplots(figsize=(10, 2.6), dpi=130)
    ax.fill_between(xs, hs, all_h.min() - 1, color=GROUND_FILL)
    for k, other in enumerate(all_h[1:], start=1):
        ax.plot(xs, other, color=PALETTE[k % len(PALETTE)], lw=0.8, alpha=0.6, label=f"track {k}")
    ax.plot(xs, hs, color=GROUND_COLOR, lw=1.4, label="track 0 (showcase)")
    if len(all_h) > 1:
        ax.legend(ncol=min(len(all_h), 5), fontsize=8, loc="lower left")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("h [m]")
    ax.set_xlim(xs[0], xs[-1])
    ax.grid(False)
    return _save(fig, path)


# -------------------------------------------------------------- several runs
def plot_trials(runs: Sequence, metric: str, path, stat: str = "champion", title: str | None = None) -> Path:
    """Each trial as a thin line plus the across-trial mean +- std."""
    fig, ax = plt.subplots(figsize=(7, 4), dpi=130)
    key = f"{metric}_{stat}" if f"{metric}_{stat}" in runs[0].history else metric
    length = min(len(r.history[key]) for r in runs)
    data = np.stack([r.history[key][:length] for r in runs])
    gens = np.arange(1, length + 1)
    for k, (run, row) in enumerate(zip(runs, data)):
        ax.plot(gens, row, color=PALETTE[k % len(PALETTE)], lw=1, alpha=0.6, label=run.config.name)
    ax.plot(gens, data.mean(0), color="black", lw=2.2, label="mean over trials")
    ax.fill_between(gens, data.mean(0) - data.std(0), data.mean(0) + data.std(0), color="black", alpha=0.1)
    ax.set_xlabel("generation")
    ax.set_ylabel(_label(metric))
    ax.set_title(title or f"{_label(metric)} ({stat}) across trials")
    if len(runs) <= 8:
        ax.legend(fontsize=8, ncol=2)
    return _save(fig, path)


def plot_comparison(groups: dict[str, Sequence], path, key: str = "best_so_far", title: str = "",
                    ylabel: str = "best distance so far [m]") -> Path:  # fmt: skip
    """Mean +- std over runs for each group (e.g. GA vs random search)."""
    fig, ax = plt.subplots(figsize=(7, 4), dpi=130)
    for k, (name, runs) in enumerate(groups.items()):
        length = min(len(r.history[key]) for r in runs)
        data = np.stack([r.history[key][:length] for r in runs])
        gens = np.arange(1, length + 1)
        mean, std = data.mean(0), data.std(0)
        color = PALETTE[k % len(PALETTE)]
        ax.plot(gens, mean, color=color, lw=2, label=f"{name} (n={len(runs)})")
        ax.fill_between(gens, mean - std, mean + std, color=color, alpha=0.15)
    ax.set_xlabel("generation")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    return _save(fig, path)


def plot_benchmark(rows: list[dict], path, title: str = "Simulation throughput") -> Path:
    """``rows`` of {backend, population, ms_per_step}; plots bike-steps per second."""
    fig, ax = plt.subplots(figsize=(7, 4), dpi=130)
    backends = list(dict.fromkeys(r["backend"] for r in rows))
    for k, b in enumerate(backends):
        sel = sorted((r for r in rows if r["backend"] == b), key=lambda r: r["population"])
        P = np.array([r["population"] for r in sel])
        thr = P / (np.array([r["ms_per_step"] for r in sel]) / 1000)
        ax.plot(P, thr, "o-", color=PALETTE[k % len(PALETTE)], lw=2, label=b)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("bikes simulated in parallel")
    ax.set_ylabel("bike-steps per second")
    ax.set_title(title)
    ax.legend()
    return _save(fig, path)


def plot_generalization(rows: list[dict], path, title: str = "Training vs held-out tracks") -> Path:
    """Champion distance on its training tracks vs on unseen tracks, grouped by number of training tracks.

    Thick lines: mean over the runs of a group (solid = held-out, dashed =
    training); thin lines: individual runs.
    """
    fig, ax = plt.subplots(figsize=(7, 4), dpi=130)
    groups = sorted({r["train_tracks"] for r in rows}, reverse=True)
    for k, tracks in enumerate(groups):
        color = PALETTE[k % len(PALETTE)]
        names = list(dict.fromkeys(r["run"] for r in rows if r["train_tracks"] == tracks))
        held, train = [], []
        for name in names:
            sel = [r for r in rows if r["run"] == name]
            g = np.array([r["generation"] for r in sel])
            held.append([r["held_out_mean"] for r in sel])
            train.append([r["train_fitness"] for r in sel])
            ax.plot(g, held[-1], color=color, lw=0.8, alpha=0.35)
        held, train = np.array(held), np.array(train)
        tag = f"{tracks} training track{'s' if tracks > 1 else ''} (n={len(names)})"
        ax.plot(g, train.mean(0), color=color, lw=1.6, ls="--", label=f"{tag}: on training tracks")
        ax.plot(g, held.mean(0), color=color, lw=2.4, marker="o", ms=4, label=f"{tag}: on held-out tracks")
        ax.fill_between(g, held.mean(0) - held.std(0), held.mean(0) + held.std(0), color=color, alpha=0.12)
    ax.set_xlabel("generation of the champion")
    ax.set_ylabel("distance [m]")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="upper left")
    return _save(fig, path)


def plot_group_metrics(
    groups: dict[str, Sequence], path, metrics: Sequence[str] | None = None, title: str = ""
) -> Path:
    """Metrics over generations for groups of trials, showing two kinds of spread.

    For each group (e.g. GA, random search) and metric: the line is the
    across-trial mean of the *population mean*; the dark band is +- one standard
    deviation across trials; the light band is the across-trial average of the
    *within-generation* 10-90 % range of the population.
    """
    first = next(iter(groups.values()))[0]
    metrics = list(metrics or [m for m in METRICS if f"{m}_mean" in first.history])
    cols = 3
    rows = int(np.ceil(len(metrics) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 2.8 * rows), dpi=110, squeeze=False)
    for ax, m in zip(axes.flat, metrics):
        for k, (name, runs) in enumerate(groups.items()):
            n = min(len(r.history[f"{m}_mean"]) for r in runs)
            mean = np.stack([r.history[f"{m}_mean"][:n] for r in runs])
            lo = np.stack([r.history[f"{m}_q10"][:n] for r in runs]).mean(0)
            hi = np.stack([r.history[f"{m}_q90"][:n] for r in runs]).mean(0)
            g = np.arange(1, n + 1)
            color = PALETTE[k % len(PALETTE)]
            ax.fill_between(g, lo, hi, color=color, alpha=0.08)
            ax.fill_between(g, mean.mean(0) - mean.std(0), mean.mean(0) + mean.std(0), color=color, alpha=0.25)
            ax.plot(g, mean.mean(0), color=color, lw=1.8, label=f"{name} (n={len(runs)})")
        ax.set_title(_label(m))
        ax.set_xlabel("generation")
    for ax in axes.flat[len(metrics) :]:
        ax.set_visible(False)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle(
        title or "Population mean per generation: ±1 std across trials (dark), mean 10–90 % within generation (light)"
    )
    fig.tight_layout()
    return _save(fig, path)


def plot_ablations(runs: dict[str, object], path, title: str = "GA ablations (seed 1)") -> Path:
    """Best distance so far, population mean and genetic diversity for named single runs."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), dpi=120)
    panels = [("best_so_far", "best distance so far [m]"), ("fitness_mean", "population mean distance [m]"),
              ("diversity", "genetic diversity")]  # fmt: skip
    for ax, (key, label) in zip(axes, panels):
        for k, (name, run) in enumerate(runs.items()):
            g = run.history["generation"]
            ax.plot(g, run.history[key], color=PALETTE[k % len(PALETTE)], lw=2.2 if k == 0 else 1.5, label=name)
        ax.set_xlabel("generation")
        ax.set_ylabel(label)
    axes[0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    return _save(fig, path)
