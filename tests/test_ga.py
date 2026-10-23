import torch

from genetic_bike.config import GAConfig
from genetic_bike.ga import GeneticAlgorithm, RandomSearch, make_optimizer


def make_ga(**kw):
    cfg = GAConfig(**{"population": 64, **kw})
    return GeneticAlgorithm(cfg, n_genes=6, generator=torch.Generator().manual_seed(0))


def sphere(genomes):
    """Maximum at the centre of the box."""
    return -((genomes - 0.5) ** 2).sum(dim=1)


def test_operators_stay_in_bounds():
    ga = make_ga(mutation_prob=1.0, mutation_sigma=1.0)
    p = ga.population
    c1, c2 = ga.sbx(p, p.flip(0))
    assert c1.min() >= 0 and c1.max() <= 1 and c2.min() >= 0 and c2.max() <= 1
    m = ga.mutate(p)
    assert m.min() >= 0 and m.max() <= 1


def test_sbx_preserves_the_mean_of_parents():
    ga = make_ga(crossover_prob=1.0, sbx_eta=2.0)
    p1 = torch.full((1000, 6), 0.3)
    p2 = torch.full((1000, 6), 0.6)
    c1, c2 = ga.sbx(p1, p2)
    # SBX children are symmetric around the parents' mean (where nothing was clipped)
    inside = (c1 > 0) & (c1 < 1) & (c2 > 0) & (c2 < 1)
    assert inside.float().mean() > 0.9
    assert torch.allclose(((c1 + c2) / 2)[inside], torch.tensor(0.45), atol=1e-5)
    assert (c1 != p1).any()


def test_tournament_prefers_fitter_individuals():
    ga = make_ga(tournament_size=4)
    fitness = torch.arange(64, dtype=torch.float32)
    winners = ga.tournament(fitness, 10000)
    # expected winner rank for k=4 is well above the median
    assert winners.float().mean() > 45


def test_elitism_keeps_best_fitness_monotone():
    ga = make_ga(elites=2)
    best = []
    for _ in range(30):
        f = sphere(ga.ask())
        best.append(float(f.max()))
        ga.tell(f)
    assert all(b2 >= b1 - 1e-7 for b1, b2 in zip(best, best[1:]))
    assert best[-1] > -0.01


def test_ga_beats_random_search_on_sphere():
    def run(cls):
        opt = cls(GAConfig(population=32), 10, torch.Generator().manual_seed(1))
        for _ in range(40):
            opt.tell(sphere(opt.ask()))
        return opt.best_fitness

    assert run(GeneticAlgorithm) > run(RandomSearch)


def test_seeded_runs_are_reproducible():
    def run():
        opt = make_optimizer(GAConfig(population=16), 4, torch.Generator().manual_seed(5))
        for _ in range(5):
            opt.tell(sphere(opt.ask()))
        return opt.population

    assert torch.equal(run(), run())
