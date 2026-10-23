"""Per-bike traits and per-generation population statistics.

Every generation is summarised by the distribution of a set of *metrics* over
the whole population: behavioural ones (distance, speed, survival time) and
morphological ones derived from the genome (mass, wheel size, frame
geometry...).  For each metric we keep the mean, standard deviation, 10/50/90 %
quantiles and the champion's value, which is what the evolution plots show.
"""

from __future__ import annotations

import torch

from .genome import BikeParams
from .physics import STATUS_NAMES, SimResult

#: metric name -> (label, unit) used by plots and docs
METRICS: dict[str, tuple[str, str]] = {
    "fitness": ("distance travelled", "m"),
    "speed": ("mean speed", "m/s"),
    "time_alive": ("survival time", "s"),
    "total_mass": ("total mass", "kg"),
    "body_mass_fraction": ("body mass fraction", ""),
    "radius_max": ("larger wheel radius", "m"),
    "radius_min": ("smaller wheel radius", "m"),
    "torque_total": ("total motor torque", "N m"),
    "torque_per_mass": ("torque per unit mass", "N m/kg"),
    "wheelbase": ("wheelbase", "m"),
    "com_height": ("centre of mass above wheel axles", "m"),
    "frame_size": ("frame size", "m"),
    "stiffness_mean": ("mean spring stiffness", "N/m"),
    "damping_mean": ("mean spring damping", "N s/m"),
}

STATS = ("mean", "std", "q10", "median", "q90", "champion")


def bike_traits(params: BikeParams) -> dict[str, torch.Tensor]:
    """Morphological traits of every bike, each a ``(P,)`` tensor."""
    nodes, mass, radius = params.nodes, params.mass, params.radius
    total = mass.sum(1)
    com = (nodes * mass.unsqueeze(-1)).sum(1) / total.unsqueeze(-1)
    axle_y = nodes[:, :2, 1].mean(1)
    extent = nodes.amax(1) - nodes.amin(1)
    return {
        "total_mass": total,
        "body_mass_fraction": mass[:, 2:].sum(1) / total,
        "radius_max": radius.amax(1),
        "radius_min": radius.amin(1),
        "torque_total": params.torque.sum(1),
        "torque_per_mass": params.torque.sum(1) / total,
        "wheelbase": (nodes[:, 0, 0] - nodes[:, 1, 0]).abs(),
        "com_height": com[:, 1] - axle_y,
        "frame_size": extent.norm(dim=1),
        "stiffness_mean": params.stiffness.mean(1),
        "damping_mean": params.damping.mean(1),
    }


def population_metrics(params: BikeParams, result: SimResult) -> dict[str, torch.Tensor]:
    """All per-bike metrics (behaviour + traits) for one evaluated generation."""
    time_alive = result.time_alive.clamp_min(1e-6)
    metrics = {
        "fitness": result.fitness,
        "speed": result.fitness / time_alive,
        "time_alive": result.time_alive,
    }
    metrics.update(bike_traits(params))
    return metrics


def summarize(metrics: dict[str, torch.Tensor], genomes: torch.Tensor, result: SimResult) -> dict[str, float]:
    """Flatten one generation into a row of scalars (``<metric>_<stat>`` columns)."""
    champion = int(torch.argmax(result.fitness))
    row: dict[str, float] = {}
    for name, values in metrics.items():
        v = values.detach().double().cpu()
        q = torch.quantile(v, torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64))
        row[f"{name}_mean"] = float(v.mean())
        row[f"{name}_std"] = float(v.std(unbiased=False))
        row[f"{name}_q10"] = float(q[0])
        row[f"{name}_median"] = float(q[1])
        row[f"{name}_q90"] = float(q[2])
        row[f"{name}_champion"] = float(v[champion])
    row["fitness_best"] = row["fitness_champion"]
    # genetic diversity: mean per-gene standard deviation of the normalised genome
    row["diversity"] = float(genomes.detach().double().std(dim=0, unbiased=False).mean().cpu())
    counts = result.status_counts()
    n = max(1, sum(counts.values()))
    for status in STATUS_NAMES[1:]:
        row[f"frac_{status}"] = counts[status] / n
    return row
