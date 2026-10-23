"""Physics sanity checks against analytic results."""

import math

import pytest
import torch

from genetic_bike import genome as gn
from genetic_bike.config import SimConfig
from genetic_bike.genome import BikeParams
from genetic_bike.physics import CRASHED, Simulator, State
from genetic_bike.terrain import Terrain


def make_params(nodes, mass, radius=(0.3, 0.3), torque=(0.0, 0.0), k=1000.0, c=0.0, dtype=torch.float64):
    nodes = torch.tensor(nodes, dtype=dtype).reshape(1, 4, 2)
    return BikeParams(
        nodes=nodes,
        mass=torch.tensor([mass], dtype=dtype),
        radius=torch.tensor([radius], dtype=dtype),
        torque=torch.tensor([torque], dtype=dtype),
        stiffness=torch.full((1, 6), k, dtype=dtype),
        damping=torch.full((1, 6), c, dtype=dtype),
        rest_length=gn.edge_lengths(nodes),
    )


TRIANGLE = [[-1.0, 0.0], [1.0, 0.0], [-0.3, 1.0], [0.3, 1.0]]


def sim_on_flat(dtype=torch.float64, **overrides):
    cfg = SimConfig(**{"air_drag": 0.0, "rolling_resistance": 0.0, **overrides})
    return Simulator(Terrain.flat(length=100.0, dtype=dtype), cfg)


def test_free_fall_matches_analytic():
    sim = sim_on_flat(drop_height=50.0, dt=1e-3)
    params = make_params(TRIANGLE, [1.0, 1.0, 1.0, 1.0])
    state = sim.initial_state(params)
    y0 = state.pos[..., 1].clone()
    t = 1.0
    for _ in range(int(t / sim.cfg.dt)):
        state = sim._integrate(state, params)
    expected = y0 - 0.5 * sim.cfg.gravity * t**2
    # rigid free fall: shape is kept, every node follows the parabola
    assert torch.allclose(state.pos[..., 1], expected, atol=1e-2)
    assert torch.allclose(state.vel[..., 1], torch.full_like(y0, -sim.cfg.gravity * t), atol=1e-2)


@pytest.mark.parametrize("integrator", ["semi_implicit_euler", "rk4"])
def test_spring_oscillation_period(integrator):
    """Two masses on one spring, in zero gravity: omega^2 = k / mu."""
    sim = sim_on_flat(gravity=0.0, dt=5e-4, integrator=integrator, drop_height=100.0)
    k, m = 400.0, 2.0
    params = make_params(TRIANGLE, [m, m, m, m], k=k)
    params.stiffness.zero_()
    params.stiffness[0, 0] = k  # only the wheel_1 - wheel_2 spring
    state = sim.initial_state(params)
    # stretch the spring symmetrically by 2 x 0.05 m
    state.pos[0, 0, 0] -= 0.05
    state.pos[0, 1, 0] += 0.05
    period = 2 * math.pi / math.sqrt(k / (m / 2))
    lengths = []
    for _ in range(int(3.2 * period / sim.cfg.dt)):
        state = sim._integrate(state, params)
        lengths.append(float(state.pos[0, 1, 0] - state.pos[0, 0, 0]))
    lengths = torch.tensor(lengths)
    # times of maxima of the spring length
    is_max = (lengths[1:-1] > lengths[:-2]) & (lengths[1:-1] >= lengths[2:])
    peaks = torch.nonzero(is_max).flatten().double() * sim.cfg.dt
    measured = float(peaks[1] - peaks[0])
    assert measured == pytest.approx(period, rel=2e-2)


def test_energy_conserved_without_damping():
    sim = sim_on_flat(gravity=0.0, dt=2e-4, integrator="rk4", drop_height=100.0)
    params = make_params(TRIANGLE, [1.0, 2.0, 1.5, 0.7], k=800.0)
    state = sim.initial_state(params)
    state.vel[0, 2] = torch.tensor([1.0, -0.5], dtype=torch.float64)
    state.vel[0, 0] = torch.tensor([-0.3, 0.2], dtype=torch.float64)

    def energy(s: State):
        kin = 0.5 * (params.mass * (s.vel**2).sum(-1)).sum()
        i = torch.tensor([e[0] for e in gn.EDGES])
        j = torch.tensor([e[1] for e in gn.EDGES])
        length = (s.pos[:, j] - s.pos[:, i]).norm(dim=-1)
        pot = 0.5 * (params.stiffness * (length - params.rest_length) ** 2).sum()
        return float(kin + pot)

    e0 = energy(state)
    for _ in range(5000):
        state = sim._integrate(state, params)
    assert energy(state) == pytest.approx(e0, rel=1e-3)


def test_bike_comes_to_rest_on_flat_ground():
    sim = sim_on_flat(drop_height=0.2)
    params = make_params(TRIANGLE, [1.0, 1.0, 1.0, 1.0], radius=(0.4, 0.4), k=2000.0, c=10.0)
    result = sim.simulate(params, duration=3.0, record_every=50)
    final = result.positions[-1, 0]
    # wheels rest on the ground (small penetration allowed by the penalty method)
    assert final[:2, 1].sub(0.4).abs().max() < 0.02
    assert result.status[0] != CRASHED
    # no drift without torque
    assert abs(float(final[:, 0].mean() - result.positions[0, 0, :, 0].mean())) < 0.05


def test_motor_drives_bike_forward_and_respects_speed_limit():
    sim = sim_on_flat(drop_height=0.05)
    params = make_params(TRIANGLE, [1.0, 1.0, 1.0, 1.0], radius=(0.4, 0.4), torque=(10.0, 10.0), k=3000.0, c=10.0)
    result = sim.simulate(params, duration=8.0, record_every=25)
    assert result.fitness[0] > 5.0
    x = result.positions[:, 0, :, 0].mean(-1)
    speed = (x[-1] - x[-5]) / (result.times[-1] - result.times[-5])
    assert float(speed) <= sim.cfg.max_wheel_speed * 0.4 * 1.05


def test_friction_limits_climbing():
    """With mu = 0.3, a 0.6 slope cannot be climbed however strong the motor."""
    sim = Simulator(
        Terrain.flat(length=100.0, slope=0.6, dtype=torch.float64), SimConfig(friction=0.3, drop_height=0.05)
    )
    params = make_params(TRIANGLE, [1.0, 1.0, 1.0, 1.0], radius=(0.4, 0.4), torque=(40.0, 40.0), k=3000.0, c=10.0)
    result = sim.simulate(params, duration=5.0)
    assert result.fitness[0] < 0.5


def test_body_contact_crashes():
    sim = sim_on_flat(drop_height=0.3)
    upside_down = [[-1.0, 1.0], [1.0, 1.0], [-0.3, 0.0], [0.3, 0.0]]
    params = make_params(upside_down, [1.0, 1.0, 1.0, 1.0], radius=(0.2, 0.2))
    result = sim.simulate(params, duration=3.0)
    assert int(result.status[0]) == CRASHED


def test_random_population_is_numerically_stable():
    sim = Simulator(Terrain.flat(length=100.0), SimConfig(duration=4.0))
    genomes = gn.random_genomes(512, torch.Generator().manual_seed(1))
    # also include the extreme corners of the genome box
    genomes = torch.cat([genomes, torch.zeros(1, gn.N_GENES), torch.ones(1, gn.N_GENES)])
    with torch.no_grad():
        result = sim.simulate(gn.decode(genomes))
    assert result.status_counts()["numerical"] == 0
    assert torch.isfinite(result.fitness).all()


def test_batched_equals_individual():
    sim = Simulator(Terrain.flat(length=100.0, dtype=torch.float64), SimConfig(duration=2.0))
    genomes = gn.random_genomes(4, torch.Generator().manual_seed(3), dtype=torch.float64)
    with torch.no_grad():
        batched = sim.simulate(gn.decode(genomes)).fitness
        single = torch.cat([sim.simulate(gn.decode(g)).fitness for g in genomes])
    assert torch.allclose(batched, single, atol=1e-9)


def test_simulation_is_differentiable():
    """The rollout must stay differentiable for future gradient-based design."""
    sim = Simulator(Terrain.flat(length=50.0, dtype=torch.float64), SimConfig(duration=0.5, check_every=10**9))
    genome = gn.reference_genome().double().requires_grad_(True)
    result = sim.simulate(gn.decode(genome))
    result.fitness.sum().backward()
    assert genome.grad is not None
    assert torch.isfinite(genome.grad).all()
    assert genome.grad.abs().sum() > 0


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cpu_and_cuda_agree():
    cfg = SimConfig(duration=3.0)
    genomes = gn.random_genomes(16, torch.Generator().manual_seed(0), dtype=torch.float64)
    cpu = Simulator(Terrain.flat(dtype=torch.float64), cfg).simulate(gn.decode(genomes)).fitness
    gpu = Simulator(Terrain.flat(device="cuda", dtype=torch.float64), cfg).simulate(gn.decode(genomes.cuda())).fitness
    assert torch.allclose(cpu, gpu.cpu(), atol=1e-6)
