"""Rendering: race animations (GIF/MP4) and evolution plots.

Animations reuse their matplotlib artists and only update coordinates every
frame, which is an order of magnitude faster than clearing and redrawing the
axes (what the original ``Vis`` class did).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import animation  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

from . import genome as gn  # noqa: E402
from .genome import EDGES  # noqa: E402
from .terrain import Terrain  # noqa: E402

# colour-blind-friendly palette (Okabe-Ito), ordered for good contrast on white
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]
GROUND_COLOR = "#5b4636"
GROUND_FILL = "#e9dfd3"


@dataclass
class Track:
    """Recorded motion of one bike, ready to be drawn."""

    label: str
    positions: np.ndarray  # (T, 4, 2)
    angles: np.ndarray  # (T, 2)
    radius: np.ndarray  # (2,)
    alive: np.ndarray  # (T,)
    color: str = PALETTE[0]


def tracks_from_result(result, params, labels, colors=None) -> list[Track]:
    """Build :class:`Track` objects from a recorded :class:`~genetic_bike.physics.SimResult`."""
    colors = colors or [PALETTE[i % len(PALETTE)] for i in range(len(labels))]
    radius = params.radius.detach().cpu().numpy()
    tracks = []
    for b, (label, color) in enumerate(zip(labels, colors)):
        tracks.append(
            Track(
                label=label,
                positions=result.positions[:, b].numpy(),
                angles=result.angles[:, b].numpy(),
                radius=radius[b],
                alive=result.alive[:, b].numpy(),
                color=color,
            )
        )
    return tracks


def render_race(
    terrain: Terrain,
    tracks: list[Track],
    times: np.ndarray,
    path: str | Path,
    fps: int = 20,
    view_width: float = 18.0,
    title: str | None = None,
    size: tuple[float, float] = (8.0, 4.5),
    dpi: int = 100,
    minimap: bool = True,
    track: int = 0,
) -> Path:
    """Animate several bikes on the same terrain with a camera following the leader.

    The format is chosen from the file extension (``.gif`` or ``.mp4``).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    xs = terrain.xs.cpu().numpy()
    hs = terrain.profile(track).detach().cpu().numpy()
    times = np.asarray(times)
    n_frames = len(times)

    fig = plt.figure(figsize=size, dpi=dpi)
    if minimap:
        ax = fig.add_axes((0.02, 0.2, 0.96, 0.72))
        mini = fig.add_axes((0.02, 0.03, 0.96, 0.12))
    else:
        ax = fig.add_axes((0.02, 0.03, 0.96, 0.89))
        mini = None
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    # pad the track on the left so the camera never shows empty space
    pad_x = np.linspace(-view_width, 0, 50)[:-1]
    gx = np.concatenate([pad_x, xs])
    gh = np.concatenate([np.full_like(pad_x, hs[0]), hs])
    ax.fill_between(gx, gh, hs.min() - 50, color=GROUND_FILL, zorder=0)
    ax.plot(gx, gh, color=GROUND_COLOR, lw=2, zorder=1)
    # distance markers every 10 m
    for mark in range(0, int(xs[-1]) + 1, 10):
        h = np.interp(mark, xs, hs)
        ax.plot([mark, mark], [h - 0.6, h], color=GROUND_COLOR, lw=1, alpha=0.5, zorder=1)
        ax.text(mark, h - 1.0, f"{mark} m", ha="center", va="top", fontsize=7, color=GROUND_COLOR, alpha=0.8)
    if title:
        fig.suptitle(title, fontsize=11, y=0.985)
    clock = ax.text(0.01, 0.97, "", transform=ax.transAxes, va="top", fontsize=9, family="monospace")

    artists = []
    for k, tr in enumerate(tracks):
        z = 10 + k
        springs = [ax.plot([], [], color=tr.color, lw=1.6, zorder=z, solid_capstyle="round")[0] for _ in EDGES]
        wheels = [Circle((0, 0), r, fill=False, lw=2.2, ec=tr.color, zorder=z + 0.5) for r in tr.radius]
        for w in wheels:
            ax.add_patch(w)
        spokes = [ax.plot([], [], color=tr.color, lw=1.2, zorder=z + 0.5)[0] for _ in range(2)]
        body = ax.plot([], [], "o", ms=5, color=tr.color, zorder=z + 0.6)[0]
        artists.append((springs, wheels, spokes, body))

    if mini is not None:
        mini.plot(xs, hs, color=GROUND_COLOR, lw=1)
        mini.set_xlim(xs[0], xs[-1])
        pad = 0.5 + 0.1 * (hs.max() - hs.min())
        mini.set_ylim(hs.min() - pad, hs.max() + pad)
        mini.set_xticks([])
        mini.set_yticks([])
        for spine in mini.spines.values():
            spine.set_alpha(0.3)
        dots = [mini.plot([], [], "o", ms=5, color=tr.color)[0] for tr in tracks]
        window = mini.axvspan(0, view_width, color="#888888", alpha=0.15)
    handles = [plt.Line2D([], [], color=tr.color, lw=2.5, label=tr.label) for tr in tracks]
    ax.legend(handles=handles, loc="upper right", fontsize=8, frameon=False, ncol=min(len(tracks), 4))

    def centre(tr, i):
        return tr.positions[i].mean(axis=0)

    def leader(i):
        return max(tracks, key=lambda tr: centre(tr, i)[0])

    cam = {"x": centre(leader(0), 0)[0], "y": centre(leader(0), 0)[1]}
    half_h = 0.5 * view_width * (ax.bbox.height / ax.bbox.width)

    def update(i):
        lead_c = centre(leader(i), i)
        lead = lead_c[0]
        cam["x"] += 0.25 * (lead - cam["x"])  # smooth camera
        x0 = cam["x"] - 0.6 * view_width
        x1 = x0 + view_width
        visible = (xs >= x0) & (xs <= x1)
        ground = hs[visible] if visible.any() else hs[:2]
        # frame the ground in view, but never lose the leader vertically
        target_y = 0.5 * (0.5 * (ground.min() + ground.max()) + 2.0) + 0.5 * lead_c[1]
        target_y = float(np.clip(target_y, lead_c[1] - 0.3 * half_h, lead_c[1] + 0.3 * half_h))
        cam["y"] += 0.25 * (target_y - cam["y"])
        y_mid = cam["y"]
        ax.set_xlim(x0, x1)
        ax.set_ylim(y_mid - half_h, y_mid + half_h)
        for tr, (springs, wheels, spokes, body) in zip(tracks, artists):
            p = tr.positions[i]
            alpha = 1.0 if tr.alive[i] else 0.35
            for line, (a, b) in zip(springs, EDGES):
                line.set_data([p[a, 0], p[b, 0]], [p[a, 1], p[b, 1]])
                line.set_alpha(alpha)
            for w, (wheel, spoke) in enumerate(zip(wheels, spokes)):
                wheel.center = (p[w, 0], p[w, 1])
                wheel.set_alpha(alpha)
                r, th = tr.radius[w], tr.angles[i, w]
                spoke.set_data(
                    [p[w, 0] - r * np.cos(th), p[w, 0] + r * np.cos(th)],
                    [p[w, 1] - r * np.sin(th), p[w, 1] + r * np.sin(th)],
                )
                spoke.set_alpha(alpha)
            body.set_data(p[2:, 0], p[2:, 1])
            body.set_alpha(alpha)
        if mini is not None:
            for tr, dot in zip(tracks, dots):
                c = centre(tr, i)
                dot.set_data([c[0]], [c[1]])
            window.set_x(x0)
        clock.set_text(f"t = {times[i]:5.1f} s   lead = {lead - centre(tracks[0], 0)[0]:6.1f} m")
        return []

    anim = animation.FuncAnimation(fig, update, frames=n_frames, blit=False)
    if path.suffix.lower() == ".gif":
        writer = animation.PillowWriter(fps=fps)
    else:
        writer = animation.FFMpegWriter(fps=fps, bitrate=2400)
    anim.save(path, writer=writer)
    plt.close(fig)
    return path


def generation_colors(n: int) -> list[str]:
    """Orange (early) -> magenta -> blue (late) colours for generations, as hex strings."""
    from matplotlib.colors import LinearSegmentedColormap, to_hex

    cmap = LinearSegmentedColormap.from_list("gen", ["#E69F00", "#D55E00", "#CC79A7", "#7B3294", "#0072B2"])
    return [to_hex(cmap(i / max(1, n - 1))) for i in range(n)]


def race(
    evaluator,
    genomes,
    labels: list[str],
    path: str | Path,
    duration: float = 30.0,
    fps: int = 20,
    colors: list[str] | None = None,
    title: str | None = None,
    track: int = 0,
    **kwargs,
) -> Path:
    """Simulate ``genomes`` side by side on one track (as ghosts, they do not collide) and animate them."""
    import torch

    genomes = torch.stack([g.float() for g in genomes]) if isinstance(genomes, (list, tuple)) else genomes
    record_every = max(1, int(round(1.0 / (fps * evaluator.simulator.cfg.dt))))
    params, result = evaluator.replay(genomes, track=track, duration=duration, record_every=record_every)
    tracks = tracks_from_result(result, params, labels, colors)
    return render_race(
        evaluator.terrain, tracks, result.times.numpy(), path, fps=fps, title=title, track=track, **kwargs
    )


def render_champion_evolution(run, path: str | Path, fps: int = 6, size=(8.0, 3.6), dpi: int = 100) -> Path:
    """One frame per generation: the champion's body plan next to the fitness curve."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    hist = run.history
    gens = hist["generation"]
    colors = generation_colors(len(gens))
    fig = plt.figure(figsize=size, dpi=dpi)
    ax_bike = fig.add_axes((0.02, 0.08, 0.38, 0.8))
    ax_fit = fig.add_axes((0.5, 0.17, 0.47, 0.7))
    ax_fit.fill_between(gens, hist["fitness_q10"], hist["fitness_q90"], color="#D55E00", alpha=0.12)
    ax_fit.plot(gens, hist["fitness_mean"], color="#D55E00", lw=1.2, label="population mean")
    ax_fit.plot(gens, hist["fitness_best"], color="#0072B2", lw=1.8, label="champion")
    marker = ax_fit.plot([], [], "o", color="black", ms=6)[0]
    ax_fit.set_xlabel("generation")
    ax_fit.set_ylabel("distance [m]")
    ax_fit.spines[["top", "right"]].set_visible(False)
    ax_fit.legend(frameon=False, fontsize=8, loc="lower right")
    ax_fit.grid(alpha=0.25)

    def update(i):
        ax_bike.clear()
        ax_bike.set_aspect("equal")
        ax_bike.set_xlim(-2.6, 2.6)
        ax_bike.set_ylim(-2.2, 2.6)
        ax_bike.axis("off")
        p = gn.decode(run.champion(i + 1).reshape(1, -1))
        nodes = p.nodes[0].numpy()
        radius = p.radius[0].numpy()
        k = p.stiffness[0].numpy()
        for (a, b), kk in zip(EDGES, k):
            ax_bike.plot(*zip(nodes[a], nodes[b]), color=colors[i], lw=0.8 + 3 * kk / 5000, solid_capstyle="round")
        for w in range(2):
            ax_bike.add_patch(Circle(nodes[w], radius[w], fill=False, lw=2.2, ec=colors[i]))
        ax_bike.scatter(nodes[2:, 0], nodes[2:, 1], s=40, color=colors[i], zorder=3)
        ax_bike.set_title(f"generation {gens[i]:.0f}  —  {hist['fitness_best'][i]:.0f} m", fontsize=10)
        marker.set_data([gens[i]], [hist["fitness_best"][i]])
        return []

    anim = animation.FuncAnimation(fig, update, frames=len(gens))
    writer = animation.PillowWriter(fps=fps) if path.suffix.lower() == ".gif" else animation.FFMpegWriter(fps=fps)
    anim.save(path, writer=writer)
    plt.close(fig)
    return path
