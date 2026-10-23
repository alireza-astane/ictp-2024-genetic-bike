import pytest
import torch

from genetic_bike import genome as gn
from genetic_bike.config import TerrainConfig
from genetic_bike.terrain import Terrain


def test_terrain_is_deterministic_and_starts_flat():
    cfg = TerrainConfig(seed=7)
    a, b = Terrain.generate(cfg), Terrain.generate(cfg)
    assert torch.equal(a.heights, b.heights)
    assert not torch.equal(a.heights, Terrain.generate(TerrainConfig(seed=8)).heights)
    assert a.n_tracks == cfg.tracks
    assert not torch.equal(a.profile(0), a.profile(1))
    flat = a.heights[:, : int(cfg.flat_start / cfg.dx)]
    assert flat.abs().max() < 1e-6


def test_terrain_respects_max_slope():
    cfg = TerrainConfig(max_slope=0.5, ramp=0.5, max_amplitude=30)
    t = Terrain.generate(cfg)
    segment_slopes = torch.diff(t.heights, dim=-1) / t.dx
    assert segment_slopes.abs().max() <= 0.5 + 1e-4


def test_height_lookup_interpolates_and_clamps():
    t = Terrain.flat(length=10.0, dx=0.5, slope=0.25, dtype=torch.float64)
    x = torch.tensor([0.0, 1.3, 7.77, -3.0, 50.0], dtype=torch.float64)
    h, s = t.height_and_slope(x)
    assert torch.allclose(h[:3], 0.25 * x[:3])
    assert torch.allclose(s, torch.full_like(s, 0.25))
    assert h[3] == pytest.approx(0.0)
    assert h[4] == pytest.approx(2.5, abs=1e-5)


def test_multi_track_lookup_uses_each_bikes_track():
    heights = torch.stack([torch.zeros(101), torch.ones(101) * 2.0, torch.linspace(0, 10, 101)])
    t = Terrain(heights, dx=0.1)
    x = torch.full((3, 2), 5.0)
    h, _ = t.height_and_slope(x, torch.tensor([0, 1, 2]))
    assert torch.allclose(h, torch.tensor([[0.0, 0.0], [2.0, 2.0], [5.0, 5.0]]))
    assert t.subset(2).n_tracks == 1


def test_genome_roundtrip_and_bounds():
    g = gn.random_genomes(32, torch.Generator().manual_seed(0), dtype=torch.float64)
    assert torch.allclose(gn.normalize(gn.denormalize(g)), g)
    v = gn.denormalize(g)
    low, high = gn.bounds(dtype=torch.float64)
    assert (v >= low).all() and (v <= high).all()


def test_decode_shapes_and_rest_lengths():
    params = gn.decode(gn.random_genomes(5))
    assert params.nodes.shape == (5, 4, 2)
    assert params.mass.shape == (5, 4)
    assert params.radius.shape == (5, 2)
    assert params.stiffness.shape == params.damping.shape == params.rest_length.shape == (5, 6)
    i, j = gn.EDGES[3]
    expected = (params.nodes[:, j] - params.nodes[:, i]).norm(dim=-1)
    assert torch.allclose(params.rest_length[:, 3], expected)
    sub = params[[0, 2]]
    assert sub.batch_size == 2


def test_named_genes():
    g = gn.genome_from_values(wheel_1_radius=0.5, wheel_2_torque=10.0)
    d = gn.describe(g)
    assert d["wheel_1_radius"] == pytest.approx(0.5, abs=1e-5)
    assert d["wheel_2_torque"] == pytest.approx(10.0, abs=1e-4)
    with pytest.raises(KeyError):
        gn.genome_from_values(not_a_gene=1.0)
    assert gn.N_GENES == 28
