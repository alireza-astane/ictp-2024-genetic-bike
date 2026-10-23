"""Throughput benchmark of the physics step across devices and batch sizes."""

from __future__ import annotations

import time

import torch

from . import genome as gn
from .config import SimConfig, TerrainConfig
from .device import describe, resolve_device
from .physics import Simulator
from .terrain import Terrain


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def time_steps(sim: Simulator, population: int, steps: int, warmup: int = 20) -> float:
    """Milliseconds per integration step for ``population`` random bikes."""
    gen = torch.Generator().manual_seed(0)
    params = gn.decode(gn.random_genomes(population, gen)).to(sim.device, sim.dtype)
    state = sim.initial_state(params)
    step = sim._step_fn()
    from .physics import RUNNING, Tracker

    zeros = torch.zeros(population, device=sim.device, dtype=sim.dtype)
    track = Tracker(zeros, zeros, zeros, torch.full((population,), RUNNING, device=sim.device), zeros)
    t = torch.zeros((), device=sim.device, dtype=sim.dtype)
    lanes = torch.zeros(population, device=sim.device, dtype=torch.long)
    for _ in range(warmup):
        state, _ = step(state, track, params, lanes, t)
    _sync(sim.device)
    t0 = time.perf_counter()
    for _ in range(steps):
        state, _ = step(state, track, params, lanes, t)
    _sync(sim.device)
    return 1000 * (time.perf_counter() - t0) / steps


def run_benchmark(devices, sizes, steps: int = 300, compile_modes=("eager", "compiled"), verbose: bool = True):
    rows = []
    for name in devices:
        device = resolve_device(name)
        terrain = Terrain.generate(TerrainConfig(), device=device, tracks=1)
        for mode in compile_modes:
            sim = Simulator(terrain, SimConfig(compile=(mode == "compiled")))
            backend = f"{describe(device)} {mode}"
            for P in sizes:
                if mode == "compiled":
                    sim._compiled = None  # one compiled graph per batch size
                ms = time_steps(sim, P, steps, warmup=20 if mode == "eager" else 5)
                rows.append({"backend": backend, "device": str(device), "mode": mode, "population": P,
                             "ms_per_step": ms, "bike_steps_per_s": P / ms * 1000})  # fmt: skip
                if verbose:
                    print(f"{backend:32s} P={P:6d}  {ms:8.3f} ms/step  {P / ms * 1000:12.0f} bike-steps/s")
    return rows
