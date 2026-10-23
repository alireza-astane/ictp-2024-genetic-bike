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
GROUND_FILL = "#e3d3bf"
N_SPOKES = 3
SKY_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("sky", ["#f8f5ee", "#dceefb"])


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


def _ground_axes(ax, xs, hs, view_width):
    """Draw the (left-padded) ground with distance markers on ``ax``."""
    ax.set_aspect("equal")
    ax.patch.set_alpha(0.0)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    # pad the track on the left so the camera never shows empty space
    pad_x = np.linspace(-view_width, 0, 50)[:-1]
    gx = np.concatenate([pad_x, xs])
    gh = np.concatenate([np.full_like(pad_x, hs[0]), hs])
    ax.fill_between(gx, gh, hs.min() - 50, color=GROUND_FILL, zorder=0)
    ax.plot(gx, gh, color=GROUND_COLOR, lw=2.4, zorder=1, solid_capstyle="round")
    for mark in range(0, int(xs[-1]) + 1, 10):
        h = np.interp(mark, xs, hs)
        ax.plot([mark, mark], [h - 0.6, h], color=GROUND_COLOR, lw=1, alpha=0.5, zorder=1)
        ax.text(mark, h - 1.0, f"{mark} m", ha="center", va="top", fontsize=7, color=GROUND_COLOR, alpha=0.8)


def _bike_artists(ax, tr: Track, z: float):
    springs = [ax.plot([], [], color=tr.color, lw=1.8, zorder=z, solid_capstyle="round")[0] for _ in EDGES]
    wheels = [Circle((0, 0), r, fc=(1, 1, 1, 0.25), lw=2.6, ec=tr.color, zorder=z + 0.5) for r in tr.radius]
    for w in wheels:
        ax.add_patch(w)
    spokes = [ax.plot([], [], color=tr.color, lw=1.1, zorder=z + 0.5)[0] for _ in range(2 * N_SPOKES)]
    body = ax.plot([], [], "o", ms=6, color=tr.color, mec="white", mew=0.8, zorder=z + 0.6)[0]
    return springs, wheels, spokes, body


def _update_bike(artists, tr: Track, i: int) -> None:
    springs, wheels, spokes, body = artists
    p = tr.positions[i]
    alpha = 1.0 if tr.alive[i] else 0.35
    for line, (a, b) in zip(springs, EDGES):
        line.set_data([p[a, 0], p[b, 0]], [p[a, 1], p[b, 1]])
        line.set_alpha(alpha)
    for w, wheel in enumerate(wheels):
        wheel.center = (p[w, 0], p[w, 1])
        wheel.set_alpha(alpha)
        r = tr.radius[w]
        for s_i in range(N_SPOKES):
            th = tr.angles[i, w] + s_i * np.pi / N_SPOKES
            spoke = spokes[w * N_SPOKES + s_i]
            spoke.set_data(
                [p[w, 0] - r * np.cos(th), p[w, 0] + r * np.cos(th)],
                [p[w, 1] - r * np.sin(th), p[w, 1] + r * np.sin(th)],
            )
            spoke.set_alpha(alpha)
    body.set_data(p[2:, 0], p[2:, 1])
    body.set_alpha(alpha)


class _Camera:
    """Smoothly follows a target, framing the ground in view without losing the target."""

    def __init__(self, xs, hs, view_width, aspect, start):
        self.xs, self.hs, self.w = xs, hs, view_width
        self.half_h = 0.5 * view_width * aspect
        self.x, self.y = float(start[0]), float(start[1])

    def update(self, target, ax, lead_frac=0.6):
        self.x += 0.25 * (target[0] - self.x)
        x0 = self.x - lead_frac * self.w
        visible = (self.xs >= x0) & (self.xs <= x0 + self.w)
        ground = self.hs[visible] if visible.any() else self.hs[:2]
        want = 0.5 * (0.5 * (ground.min() + ground.max()) + 2.0) + 0.5 * target[1]
        want = float(np.clip(want, target[1] - 0.3 * self.half_h, target[1] + 0.3 * self.half_h))
        self.y += 0.25 * (want - self.y)
        ax.set_xlim(x0, x0 + self.w)
        ax.set_ylim(self.y - self.half_h, self.y + self.half_h)
        return x0


def _minimap(mini, xs, hs, tracks, view_width):
    mini.plot(xs, hs, color=GROUND_COLOR, lw=1)
    mini.set_xlim(xs[0], xs[-1])
    pad = 0.5 + 0.1 * (hs.max() - hs.min())
    mini.set_ylim(hs.min() - pad, hs.max() + pad)
    mini.set_xticks([])
    mini.set_yticks([])
    mini.set_facecolor((1, 1, 1, 0.7))
    for spine in mini.spines.values():
        spine.set_alpha(0.3)
    dots = [mini.plot([], [], "o", ms=5, color=tr.color, mec="white", mew=0.6)[0] for tr in tracks]
    return dots


def _sky(fig):
    sky = fig.add_axes((0, 0, 1, 1), zorder=-10)
    sky.imshow(np.linspace(0, 1, 256)[:, None], aspect="auto", cmap=SKY_CMAP, extent=(0, 1, 0, 1), origin="lower")
    sky.axis("off")


def _save_animation(fig, update, n_frames, path: Path, fps: int) -> Path:
    anim = animation.FuncAnimation(fig, update, frames=n_frames, blit=False)
    if path.suffix.lower() == ".gif":
        writer = animation.PillowWriter(fps=fps)
    else:
        writer = animation.FFMpegWriter(fps=fps, bitrate=2400)
    anim.save(path, writer=writer)
    plt.close(fig)
    return path


def _centre(tr: Track, i: int) -> np.ndarray:
    return tr.positions[i].mean(axis=0)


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
    """All bikes as ghosts in one view, with a camera following the leader.

    The format is chosen from the file extension (``.gif`` or ``.mp4``).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    xs = terrain.xs.cpu().numpy()
    hs = terrain.profile(track).detach().cpu().numpy()
    times = np.asarray(times)

    fig = plt.figure(figsize=size, dpi=dpi)
    _sky(fig)
    if minimap:
        ax = fig.add_axes((0.0, 0.16, 1.0, 0.76))
        mini = fig.add_axes((0.02, 0.025, 0.96, 0.11))
    else:
        ax = fig.add_axes((0.0, 0.0, 1.0, 0.92))
        mini = None
    _ground_axes(ax, xs, hs, view_width)
    if title:
        fig.suptitle(title, fontsize=11, y=0.985)
    clock = ax.text(
        0.01, 0.97, "", transform=ax.transAxes, va="top", fontsize=9, family="monospace",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.75),
    )  # fmt: skip
    artists = [_bike_artists(ax, tr, 10 + k) for k, tr in enumerate(tracks)]
    if mini is not None:
        dots = _minimap(mini, xs, hs, tracks, view_width)
        window = mini.axvspan(0, view_width, color="#888888", alpha=0.15)
    handles = [plt.Line2D([], [], color=tr.color, lw=2.5, label=tr.label) for tr in tracks]
    ax.legend(handles=handles, loc="upper right", fontsize=8, frameon=False, ncol=min(len(tracks), 4))

    def leader(i):
        return max(tracks, key=lambda tr: _centre(tr, i)[0])

    cam = _Camera(xs, hs, view_width, ax.bbox.height / ax.bbox.width, _centre(leader(0), 0))
    start = _centre(tracks[0], 0)[0]

    def update(i):
        lead_c = _centre(leader(i), i)
        x0 = cam.update(lead_c, ax)
        for tr, art in zip(tracks, artists):
            _update_bike(art, tr, i)
        if mini is not None:
            for tr, dot in zip(tracks, dots):
                c = _centre(tr, i)
                dot.set_data([c[0]], [c[1]])
            window.set_x(x0)
        clock.set_text(f"t = {times[i]:5.1f} s   lead = {lead_c[0] - start:6.1f} m")
        return []

    return _save_animation(fig, update, len(times), path, fps)


def render_lanes(
    terrain: Terrain,
    tracks: list[Track],
    times: np.ndarray,
    path: str | Path,
    fps: int = 20,
    view_width: float = 22.0,
    title: str | None = None,
    width: float = 8.0,
    lane_height: float = 1.75,
    dpi: int = 100,
    track: int = 0,
) -> Path:
    """One lane per bike, stacked vertically, each with its own camera, plus a shared mini-map.

    Good for comparing body plans and progress side by side (e.g. the
    champions of several generations on the same track).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    xs = terrain.xs.cpu().numpy()
    hs = terrain.profile(track).detach().cpu().numpy()
    times = np.asarray(times)
    n = len(tracks)
    top = 0.42 if title else 0.08
    mini_h = 0.62
    height = n * lane_height + mini_h + top
    fig = plt.figure(figsize=(width, height), dpi=dpi)
    _sky(fig)
    if title:
        fig.text(0.5, 1 - 0.21 / height, title, ha="center", va="center", fontsize=11)
    axes, cams, labels, artists = [], [], [], []
    for k, tr in enumerate(tracks):
        bottom = (mini_h + (n - 1 - k) * lane_height) / height
        ax = fig.add_axes((0.0, bottom, 1.0, lane_height / height))
        _ground_axes(ax, xs, hs, view_width)
        artists.append(_bike_artists(ax, tr, 10))
        cams.append(_Camera(xs, hs, view_width, lane_height / width, _centre(tr, 0)))
        box = dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.8)
        text = dict(transform=ax.transAxes, va="top", fontsize=9, color=tr.color, fontweight="bold", bbox=box)
        ax.text(0.012, 0.92, tr.label, **text)
        labels.append(ax.text(0.988, 0.92, "", ha="right", family="monospace", **text))
        if k > 0:
            y_sep = bottom + lane_height / height
            fig.add_artist(plt.Line2D([0, 1], [y_sep, y_sep], color="white", lw=2.5))
        axes.append(ax)
    clock = fig.text(0.985, 1 - 0.21 / height if title else 0.99, "", ha="right", va="center", fontsize=9,
                     family="monospace")  # fmt: skip
    mini = fig.add_axes((0.02, 0.1 / height, 0.96, (mini_h - 0.16) / height))
    dots = _minimap(mini, xs, hs, tracks, view_width)
    start = [_centre(tr, 0)[0] for tr in tracks]

    def update(i):
        for k, (tr, ax, cam) in enumerate(zip(tracks, axes, cams)):
            c = _centre(tr, i)
            cam.update(c, ax, lead_frac=0.5)
            _update_bike(artists[k], tr, i)
            state = "" if tr.alive[i] else " (stopped)"
            labels[k].set_text(f"{c[0] - start[k]:5.1f} m{state}")
            dots[k].set_data([c[0]], [c[1]])
        clock.set_text(f"t = {times[i]:4.1f} s")
        return []

    return _save_animation(fig, update, len(times), path, fps)


def generation_colors(n: int) -> list[str]:
    """Orange (early) -> magenta -> blue (late) colours for generations, as hex strings."""
    from matplotlib.colors import LinearSegmentedColormap, to_hex

    cmap = LinearSegmentedColormap.from_list("gen", ["#E69F00", "#D55E00", "#CC79A7", "#7B3294", "#0072B2"])
    if n == 1:
        return [to_hex(cmap(1.0))]  # a lone bike is shown as "late" (blue)
    return [to_hex(cmap(i / (n - 1))) for i in range(n)]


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
    speed: float = 1.0,
    layout: str = "ghosts",
    **kwargs,
) -> Path:
    """Simulate ``genomes`` on one track and animate them.

    ``layout="ghosts"`` draws all bikes in one view (they do not collide);
    ``layout="lanes"`` gives every bike its own lane and camera.
    """
    import torch

    genomes = torch.stack([g.float() for g in genomes]) if isinstance(genomes, (list, tuple)) else genomes
    # ``speed`` > 1 plays the race faster than real time (fewer frames, smaller files)
    record_every = max(1, int(round(speed / (fps * evaluator.simulator.cfg.dt))))
    params, result = evaluator.replay(genomes, track=track, duration=duration, record_every=record_every)
    tracks = tracks_from_result(result, params, labels, colors)
    render = render_lanes if layout == "lanes" else render_race
    return render(evaluator.terrain, tracks, result.times.numpy(), path, fps=fps, title=title, track=track, **kwargs)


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
