"""Genetic Bike: evolving 2-D mass-spring vehicles with a batched PyTorch physics engine."""

from .config import GAConfig, RunConfig, SimConfig, TerrainConfig
from .genome import GENES, N_GENES, BikeParams, decode
from .physics import SimResult, Simulator
from .terrain import Terrain

__version__ = "2.0.0"

__all__ = [
    "GAConfig",
    "RunConfig",
    "SimConfig",
    "TerrainConfig",
    "GENES",
    "N_GENES",
    "BikeParams",
    "decode",
    "SimResult",
    "Simulator",
    "Terrain",
]
