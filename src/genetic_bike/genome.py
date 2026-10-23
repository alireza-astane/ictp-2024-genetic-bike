"""Genome definition: how a vector of numbers becomes a bike.

A bike has four point masses — two wheels (nodes 0, 1) and two body nodes
(nodes 2, 3) — connected pairwise by six damped springs.  Each of the 28 genes
is stored *normalised* to ``[0, 1]`` and mapped linearly to its physical range,
so the genetic operators never need to know about units or bounds.

The whole population is a single ``(P, 28)`` tensor and decoding it is one
vectorised operation, producing a :class:`BikeParams` of batched tensors.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch

#: The six springs as (node_i, node_j) pairs: every node is linked to every other.
EDGES: tuple[tuple[int, int], ...] = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
NODE_NAMES = ("wheel_1", "wheel_2", "body_1", "body_2")


@dataclass(frozen=True)
class Gene:
    name: str
    low: float
    high: float
    unit: str = ""


def _genes() -> tuple[Gene, ...]:
    genes = []
    for node in NODE_NAMES:
        genes.append(Gene(f"{node}_x", -1.5, 1.5, "m"))
        genes.append(Gene(f"{node}_y", -1.0, 1.5, "m"))
    for node in NODE_NAMES:
        genes.append(Gene(f"{node}_mass", 0.5, 5.0, "kg"))
    for wheel in NODE_NAMES[:2]:
        genes.append(Gene(f"{wheel}_radius", 0.2, 1.0, "m"))
    for wheel in NODE_NAMES[:2]:
        genes.append(Gene(f"{wheel}_torque", 0.0, 40.0, "N m"))
    for i, j in EDGES:
        genes.append(Gene(f"k_{NODE_NAMES[i]}_{NODE_NAMES[j]}", 200.0, 5000.0, "N/m"))
    for i, j in EDGES:
        genes.append(Gene(f"c_{NODE_NAMES[i]}_{NODE_NAMES[j]}", 0.5, 30.0, "N s/m"))
    return tuple(genes)


GENES: tuple[Gene, ...] = _genes()
N_GENES = len(GENES)
GENE_INDEX = {g.name: i for i, g in enumerate(GENES)}

# slices into the genome vector
_POS = slice(0, 8)
_MASS = slice(8, 12)
_RADIUS = slice(12, 14)
_TORQUE = slice(14, 16)
_STIFF = slice(16, 22)
_DAMP = slice(22, 28)


@dataclass
class BikeParams:
    """Physical parameters of a batch of ``P`` bikes (all tensors share a device).

    Attributes
    ----------
    nodes:       (P, 4, 2) node positions in the bike's own frame [m]
    mass:        (P, 4) node masses [kg]
    radius:      (P, 2) wheel radii [m]
    torque:      (P, 2) maximal motor torque of each wheel [N m]
    stiffness:   (P, 6) spring constants [N/m]
    damping:     (P, 6) spring damping coefficients [N s/m]
    rest_length: (P, 6) spring rest lengths, taken from the initial geometry [m]
    """

    nodes: torch.Tensor
    mass: torch.Tensor
    radius: torch.Tensor
    torque: torch.Tensor
    stiffness: torch.Tensor
    damping: torch.Tensor
    rest_length: torch.Tensor

    @property
    def batch_size(self) -> int:
        return self.nodes.shape[0]

    def to(self, device=None, dtype=None) -> BikeParams:
        return BikeParams(**{f.name: getattr(self, f.name).to(device=device, dtype=dtype) for f in fields(self)})

    def __getitem__(self, index) -> BikeParams:
        """Select a sub-batch (``index`` may be an int, slice, list or tensor)."""
        if isinstance(index, int):
            index = [index]
        return BikeParams(**{f.name: getattr(self, f.name)[index] for f in fields(self)})


def bounds(device=None, dtype=torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
    low = torch.tensor([g.low for g in GENES], device=device, dtype=dtype)
    high = torch.tensor([g.high for g in GENES], device=device, dtype=dtype)
    return low, high


def denormalize(genome: torch.Tensor) -> torch.Tensor:
    """Map normalised genes in [0, 1] to physical values."""
    low, high = bounds(genome.device, genome.dtype)
    return low + genome.clamp(0.0, 1.0) * (high - low)


def normalize(values: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`denormalize`."""
    low, high = bounds(values.device, values.dtype)
    return (values - low) / (high - low)


def edge_lengths(nodes: torch.Tensor) -> torch.Tensor:
    i = torch.tensor([e[0] for e in EDGES], device=nodes.device)
    j = torch.tensor([e[1] for e in EDGES], device=nodes.device)
    return (nodes[..., j, :] - nodes[..., i, :]).norm(dim=-1)


def decode(genome: torch.Tensor) -> BikeParams:
    """Decode a ``(P, 28)`` (or ``(28,)``) normalised genome into bike parameters.

    Differentiable with respect to ``genome``.
    """
    if genome.ndim == 1:
        genome = genome.unsqueeze(0)
    if genome.shape[-1] != N_GENES:
        raise ValueError(f"expected genomes with {N_GENES} genes, got {genome.shape[-1]}")
    v = denormalize(genome)
    nodes = v[:, _POS].reshape(-1, 4, 2)
    return BikeParams(
        nodes=nodes,
        mass=v[:, _MASS],
        radius=v[:, _RADIUS],
        torque=v[:, _TORQUE],
        stiffness=v[:, _STIFF],
        damping=v[:, _DAMP],
        rest_length=edge_lengths(nodes),
    )


def random_genomes(
    n: int,
    generator: torch.Generator | None = None,
    device=None,
    dtype=torch.float32,
) -> torch.Tensor:
    return torch.rand(n, N_GENES, generator=generator, device=device, dtype=dtype)


def genome_from_values(**values: float) -> torch.Tensor:
    """Build a single normalised genome from named physical values.

    Genes that are not given are set to the middle of their range.
    """
    raw = torch.tensor([(g.low + g.high) / 2 for g in GENES], dtype=torch.float64)
    for name, value in values.items():
        if name not in GENE_INDEX:
            raise KeyError(f"unknown gene {name!r}")
        raw[GENE_INDEX[name]] = value
    return normalize(raw).float()


def reference_genome() -> torch.Tensor:
    """A hand-designed, reasonable bike: two wheels under a triangular frame."""
    return genome_from_values(
        wheel_1_x=-1.0, wheel_1_y=0.0, wheel_2_x=1.0, wheel_2_y=0.0,
        body_1_x=-0.4, body_1_y=0.9, body_2_x=0.5, body_2_y=0.9,
        wheel_1_mass=1.5, wheel_2_mass=1.5, body_1_mass=2.0, body_2_mass=2.0,
        wheel_1_radius=0.45, wheel_2_radius=0.45,
        wheel_1_torque=15.0, wheel_2_torque=15.0,
    )  # fmt: skip


def describe(genome: torch.Tensor) -> dict[str, float]:
    """Human-readable ``{gene_name: physical_value}`` for one genome."""
    v = denormalize(genome.detach().reshape(-1, N_GENES)[0].double().cpu())
    return {g.name: float(x) for g, x in zip(GENES, v)}
