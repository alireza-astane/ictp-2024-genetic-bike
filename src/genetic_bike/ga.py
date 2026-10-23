"""Tensorised evolutionary optimisers with an ask/tell interface.

Optimisers only ever see normalised genomes in ``[0, 1]^G`` and their fitness;
they know nothing about bikes.  The ask/tell split keeps them independent of
how fitness is computed (batched physics here; possibly a differentiable
objective or another simulator later)::

    opt = GeneticAlgorithm(cfg, n_genes=28, generator=gen)
    for _ in range(generations):
        genomes = opt.ask()
        opt.tell(evaluate(genomes))
"""

from __future__ import annotations

import torch

from .config import GAConfig


class Optimizer:
    """Base class: holds the current population and the best genome seen."""

    def __init__(self, cfg: GAConfig, n_genes: int, generator: torch.Generator, device=None, dtype=torch.float32):
        self.cfg = cfg
        self.n_genes = n_genes
        self.gen = generator
        self.device = torch.device(device) if device is not None else generator.device
        self.dtype = dtype
        self.population = self._uniform(cfg.population)
        self.fitness: torch.Tensor | None = None
        self.best_genome: torch.Tensor | None = None
        self.best_fitness = float("-inf")
        self.generation = 0

    def _uniform(self, n: int) -> torch.Tensor:
        return torch.rand(n, self.n_genes, generator=self.gen, device=self.device, dtype=self.dtype)

    def ask(self) -> torch.Tensor:
        """The genomes to evaluate in this generation, shape ``(P, G)``."""
        return self.population

    def tell(self, fitness: torch.Tensor) -> None:
        """Receive the fitness of :meth:`ask`'s genomes and build the next generation."""
        fitness = fitness.to(self.device, self.dtype)
        if fitness.shape != (self.population.shape[0],):
            raise ValueError(f"expected fitness of shape ({self.population.shape[0]},), got {tuple(fitness.shape)}")
        self.fitness = fitness
        best = int(torch.argmax(fitness))
        if float(fitness[best]) > self.best_fitness:
            self.best_fitness = float(fitness[best])
            self.best_genome = self.population[best].clone()
        self.population = self._next_generation(self.population, fitness)
        self.generation += 1

    def _next_generation(self, population: torch.Tensor, fitness: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class RandomSearch(Optimizer):
    """Baseline: every generation is a fresh uniform sample of the genome space."""

    def _next_generation(self, population, fitness):
        return self._uniform(population.shape[0])


class GeneticAlgorithm(Optimizer):
    """Real-coded generational GA.

    * **selection** — tournament of size ``k``: the fittest of ``k`` random
      individuals becomes a parent (selection pressure grows with ``k``);
    * **crossover** — simulated binary crossover (SBX, Deb & Agrawal 1995),
      the real-valued analogue of one-point crossover on bit strings;
    * **mutation** — per-gene Gaussian perturbation, clipped to ``[0, 1]``;
    * **elitism** — the ``elites`` best individuals survive unchanged, so the
      best fitness never decreases on a deterministic objective.
    """

    def _next_generation(self, population, fitness):
        cfg = self.cfg
        n = population.shape[0]
        n_elite = min(cfg.elites, n)
        elite_idx = torch.topk(fitness, n_elite).indices
        n_children = n - n_elite
        n_pairs = (n_children + 1) // 2
        p1 = population[self.tournament(fitness, n_pairs)]
        p2 = population[self.tournament(fitness, n_pairs)]
        c1, c2 = self.sbx(p1, p2)
        children = torch.cat([c1, c2])[:n_children]
        children = self.mutate(children)
        return torch.cat([population[elite_idx], children])

    # -- operators (public so they can be tested and reused) -------------------
    def tournament(self, fitness: torch.Tensor, n: int) -> torch.Tensor:
        """Indices of ``n`` tournament winners."""
        k = max(1, self.cfg.tournament_size)
        contenders = torch.randint(0, fitness.shape[0], (n, k), generator=self.gen, device=self.device)
        winner = torch.argmax(fitness[contenders], dim=1)
        return contenders.gather(1, winner.unsqueeze(1)).squeeze(1)

    def sbx(self, p1: torch.Tensor, p2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Simulated binary crossover, applied to each pair with ``crossover_prob``
        and to each gene of a crossing pair with probability 1/2."""
        eta = self.cfg.sbx_eta
        u = torch.rand(p1.shape, generator=self.gen, device=self.device, dtype=self.dtype)
        beta = torch.where(
            u <= 0.5,
            (2 * u) ** (1 / (eta + 1)),
            (1 / (2 * (1 - u)).clamp_min(1e-12)) ** (1 / (eta + 1)),
        )
        pair_mask = torch.rand(p1.shape[0], 1, generator=self.gen, device=self.device) < self.cfg.crossover_prob
        gene_mask = torch.rand(p1.shape, generator=self.gen, device=self.device) < 0.5
        beta = torch.where(pair_mask & gene_mask, beta, torch.ones_like(beta))
        c1 = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2)
        c2 = 0.5 * ((1 - beta) * p1 + (1 + beta) * p2)
        return c1.clamp(0, 1), c2.clamp(0, 1)

    def mutate(self, genomes: torch.Tensor) -> torch.Tensor:
        mask = torch.rand(genomes.shape, generator=self.gen, device=self.device) < self.cfg.mutation_prob
        noise = torch.randn(genomes.shape, generator=self.gen, device=self.device, dtype=self.dtype)
        return (genomes + mask * self.cfg.mutation_sigma * noise).clamp(0, 1)


def make_optimizer(
    cfg: GAConfig, n_genes: int, generator: torch.Generator, device=None, dtype=torch.float32
) -> Optimizer:
    algorithms = {"ga": GeneticAlgorithm, "random": RandomSearch}
    try:
        cls = algorithms[cfg.algorithm]
    except KeyError as exc:
        raise ValueError(f"unknown algorithm {cfg.algorithm!r}; choose from {sorted(algorithms)}") from exc
    return cls(cfg, n_genes, generator, device=device, dtype=dtype)
