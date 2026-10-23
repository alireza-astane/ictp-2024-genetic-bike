"""Height-field terrain.

The ground is the graph of a function ``y = h(x)`` sampled on a uniform grid.
Looking up the height and slope under a wheel is therefore an O(1) gather plus
a linear interpolation, independent of the track length.  (The original
implementation searched the minimum distance to one million ground points for
every wheel at every sub-step, which dominated the run time.)
"""

from __future__ import annotations

import math

import torch

from .config import TerrainConfig


class Terrain:
    """One or several piecewise-linear height fields with precomputed slopes.

    Several *tracks* of equal length can be stored side by side; every bike is
    then assigned a track index and all of them are simulated in the same
    batch.  Evaluating each genome on several tracks makes its fitness a
    property of the design rather than of one particular (chaotic) trajectory.

    Parameters
    ----------
    heights:
        ``(N,)`` or ``(T, N)`` tensor of ground heights ``h(x_i)`` at
        ``x_i = i * dx`` for ``T`` tracks.
    dx:
        Grid spacing in metres.
    """

    def __init__(self, heights: torch.Tensor, dx: float):
        if heights.ndim == 1:
            heights = heights.unsqueeze(0)
        if heights.ndim != 2 or heights.shape[1] < 3:
            raise ValueError("heights must have shape (N,) or (T, N) with N >= 3")
        self.heights = heights
        self.dx = float(dx)
        self.slopes = torch.stack([_central_difference(h, self.dx) for h in heights])
        self.n_tracks, self.n = heights.shape
        self._flat_h = heights.reshape(-1)
        self._flat_s = self.slopes.reshape(-1)

    # ------------------------------------------------------------------ build
    @classmethod
    def generate(
        cls,
        cfg: TerrainConfig,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        tracks: int | None = None,
    ) -> Terrain:
        """``tracks`` procedural tracks with seeds ``cfg.seed, cfg.seed + 1, ...``.

        Track 0 is the "showcase" track used for replays and figures.
        """
        n_tracks = cfg.tracks if tracks is None else tracks
        heights = torch.stack([generate_profile(cfg, cfg.seed + k) for k in range(n_tracks)])
        return cls(heights.to(device=device, dtype=dtype), cfg.dx)

    @classmethod
    def flat(
        cls,
        length: float = 200.0,
        dx: float = 0.05,
        slope: float = 0.0,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Terrain:
        """A straight line ``h(x) = slope * x`` (useful for tests)."""
        n = int(round(length / dx)) + 1
        x = torch.arange(n, dtype=torch.float64) * dx
        return cls((slope * x).to(device=device, dtype=dtype), dx)

    # ---------------------------------------------------------------- queries
    @property
    def length(self) -> float:
        return (self.n - 1) * self.dx

    @property
    def device(self) -> torch.device:
        return self.heights.device

    @property
    def dtype(self) -> torch.dtype:
        return self.heights.dtype

    @property
    def xs(self) -> torch.Tensor:
        return torch.arange(self.n, device=self.device, dtype=self.dtype) * self.dx

    def profile(self, track: int = 0) -> torch.Tensor:
        """Heights of one track, shape ``(N,)``."""
        return self.heights[track]

    def subset(self, tracks) -> Terrain:
        """A terrain containing only the given track indices."""
        if isinstance(tracks, int):
            tracks = [tracks]
        return Terrain(self.heights[list(tracks)], self.dx)

    def to(self, device: torch.device | str, dtype: torch.dtype | None = None) -> Terrain:
        return Terrain(self.heights.to(device=device, dtype=dtype or self.dtype), self.dx)

    def height_and_slope(self, x: torch.Tensor, track: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Interpolated ``h(x)`` and ``h'(x)``.

        ``x`` has shape ``(P, ...)``; ``track`` is an optional ``(P,)`` tensor of
        track indices (default: track 0 for everyone).  Positions outside the
        track are clamped to its ends.  The result is differentiable with
        respect to ``x`` (piecewise linear in ``x``).
        """
        u = (x / self.dx).clamp(0.0, self.n - 1.000001)
        i = u.floor()
        frac = u - i
        i = i.long()
        if track is not None:
            i = i + (track * self.n).view(-1, *([1] * (x.ndim - 1)))
        h = torch.lerp(self._flat_h[i], self._flat_h[i + 1], frac)
        s = torch.lerp(self._flat_s[i], self._flat_s[i + 1], frac)
        return h, s

    def height(self, x: torch.Tensor, track: torch.Tensor | None = None) -> torch.Tensor:
        return self.height_and_slope(x, track)[0]


def generate_profile(cfg: TerrainConfig, seed: int) -> torch.Tensor:
    """One track: multi-octave value noise whose amplitude grows along the track.

    Generated on the CPU in float64 with a seeded generator, so a given seed
    produces exactly the same track on every device.
    """
    gen = torch.Generator().manual_seed(seed)
    n = int(round(cfg.length / cfg.dx)) + 1
    x = torch.arange(n, dtype=torch.float64) * cfg.dx

    noise = torch.zeros(n, dtype=torch.float64)
    total_amplitude = 0.0
    amplitude = 1.0
    wavelength = cfg.base_wavelength
    for _ in range(cfg.octaves):
        noise += amplitude * _value_noise(x, wavelength, gen)
        total_amplitude += amplitude
        amplitude *= 0.45
        wavelength *= 0.5
    noise /= total_amplitude

    # amplitude envelope: zero on the run-up, then a smooth linear ramp
    ramp_x = (x - cfg.flat_start).clamp(min=0.0)
    onset = _smoothstep((ramp_x / 4.0).clamp(max=1.0))
    envelope = onset * (cfg.ramp * ramp_x).clamp(max=cfg.max_amplitude)
    heights = cfg.roughness * envelope * noise
    if cfg.max_slope > 0:
        heights = limit_slope(heights, cfg.dx, cfg.max_slope)
    # shift so the run-up sits exactly at y = 0
    return heights - heights[0]


def limit_slope(heights: torch.Tensor, dx: float, max_slope: float) -> torch.Tensor:
    """Re-integrate the profile with every segment slope clipped to ``max_slope``.

    Keeps the character of the terrain while guaranteeing that no hill is
    steeper than what friction can (in principle) climb.
    """
    steps = torch.diff(heights).clamp(-max_slope * dx, max_slope * dx)
    return torch.cat([heights[:1], heights[0] + torch.cumsum(steps, 0)])


def _central_difference(h: torch.Tensor, dx: float) -> torch.Tensor:
    s = torch.empty_like(h)
    s[1:-1] = (h[2:] - h[:-2]) / (2 * dx)
    s[0] = (h[1] - h[0]) / dx
    s[-1] = (h[-1] - h[-2]) / dx
    return s


def _smoothstep(t: torch.Tensor) -> torch.Tensor:
    return t * t * (3 - 2 * t)


def _value_noise(x: torch.Tensor, wavelength: float, gen: torch.Generator) -> torch.Tensor:
    """1-D value noise in [-1, 1]: random lattice values, smoothly interpolated."""
    n_knots = int(math.ceil(float(x[-1]) / wavelength)) + 2
    knots = torch.rand(n_knots, generator=gen, dtype=torch.float64) * 2 - 1
    u = x / wavelength
    i = u.floor().long()
    t = _smoothstep(u - i)
    return torch.lerp(knots[i], knots[i + 1], t)
