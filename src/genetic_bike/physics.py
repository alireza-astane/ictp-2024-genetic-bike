"""Batched 2-D mass-spring physics for a population of bikes.

All bikes of a population are simulated *simultaneously*: the state of ``P``
bikes is a handful of tensors of shape ``(P, 4, 2)`` / ``(P, 2)``, and one time
step is a fixed sequence of tensor operations whose cost barely depends on
``P`` until the hardware is saturated.  This is what makes the GPU useful and
is the main difference to the original object-per-bike design.

Model (see ``docs/theory/physics.md`` for the derivation):

* four point masses; nodes 0 and 1 are wheels (rigid discs with radius, spin
  and moment of inertia ``I = m r^2 / 2``), nodes 2 and 3 are body nodes;
* six Hookean springs with linear damping along the spring axis;
* wheel-ground contact with a penalty spring-damper along the ground normal and
  regularised Coulomb friction along the tangent, which is what turns the
  motor torque into forward motion;
* a DC-motor-like torque curve ``tau = tau_max * (1 - omega / omega_max)``;
* a bike "crashes" when a body node touches the ground and "stalls" when it
  makes no progress for a while; finished bikes are frozen in place.

Everything is written with differentiable tensor operations (no ``.item()``
inside the step, ``torch.where`` instead of in-place masking), so the same code
can later be used for gradient-based design optimisation by running it outside
``torch.no_grad``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import torch

from .config import SimConfig
from .genome import EDGES, BikeParams
from .terrain import Terrain

# termination codes stored in ``SimResult.status``
RUNNING, CRASHED, STALLED, TIMEOUT, NUMERICAL, FINISHED = range(6)
STATUS_NAMES = ("running", "crashed", "stalled", "timeout", "numerical", "finished")


@dataclass
class State:
    pos: torch.Tensor  # (P, 4, 2) node positions
    vel: torch.Tensor  # (P, 4, 2) node velocities
    angle: torch.Tensor  # (P, 2) wheel angles (only used for drawing)
    omega: torch.Tensor  # (P, 2) wheel angular velocities (positive = counter-clockwise)


@dataclass
class Tracker:
    """Per-bike bookkeeping carried through the rollout."""

    best: torch.Tensor  # (P,) furthest centre-of-mass x reached so far
    last_progress_x: torch.Tensor  # (P,) x at the last time real progress was made
    last_progress_t: torch.Tensor  # (P,) time of that progress
    status: torch.Tensor  # (P,) termination code
    time_alive: torch.Tensor  # (P,)


@dataclass
class SimResult:
    fitness: torch.Tensor  # (P,) distance travelled by the centre of mass [m]
    status: torch.Tensor  # (P,) termination code, see STATUS_NAMES
    time_alive: torch.Tensor  # (P,) simulated time before termination [s]
    steps: int  # number of steps actually integrated
    # optional recordings (on CPU), present when ``record_every > 0``
    times: torch.Tensor | None = None  # (T,)
    positions: torch.Tensor | None = None  # (T, P, 4, 2)
    angles: torch.Tensor | None = None  # (T, P, 2)
    alive: torch.Tensor | None = None  # (T, P)

    # set by multi-track evaluation (see ``evolve.Evaluator``)
    track_fitness: torch.Tensor | None = None  # (T, P) distance on every track
    track_status: torch.Tensor | None = None  # (T, P) termination code on every track

    def status_counts(self) -> dict[str, int]:
        """Termination causes, counted over every (bike, track) evaluation."""
        status = self.track_status if self.track_status is not None else self.status
        counts = torch.bincount(status.flatten().cpu(), minlength=len(STATUS_NAMES))
        return {name: int(c) for name, c in zip(STATUS_NAMES, counts)}


class Simulator:
    """Integrates a batch of bikes on a terrain.

    Parameters
    ----------
    terrain:
        The ground; its device and dtype define where the simulation runs.
    cfg:
        Physical and numerical settings.
    """

    def __init__(self, terrain: Terrain, cfg: SimConfig | None = None):
        self.terrain = terrain
        self.cfg = cfg or SimConfig()
        if self.cfg.integrator not in ("semi_implicit_euler", "rk4"):
            raise ValueError(f"unknown integrator {self.cfg.integrator!r}")
        device = terrain.device
        dtype = terrain.dtype
        self.device, self.dtype = device, dtype
        self._i = torch.tensor([e[0] for e in EDGES], device=device)
        self._j = torch.tensor([e[1] for e in EDGES], device=device)
        # incidence matrix: force of spring e acts +1 on node i, -1 on node j
        inc = torch.zeros(len(EDGES), 4, device=device, dtype=dtype)
        inc[torch.arange(len(EDGES)), self._i] = 1.0
        inc[torch.arange(len(EDGES)), self._j] = -1.0
        self._incidence = inc
        self._compiled = None

    # ------------------------------------------------------------ set-up
    def initial_state(self, params: BikeParams, tracks: torch.Tensor | None = None) -> State:
        """Place every bike at ``start_x`` with its lowest wheel just above ground."""
        nodes = params.nodes
        centre_x = nodes[..., 0].mean(dim=1, keepdim=True)
        x = nodes[..., 0] - centre_x + self.cfg.start_x
        wheel_x = x[:, :2]
        ground = self.terrain.height(wheel_x, tracks)
        # lift so that every wheel clears the ground by at least ``drop_height``
        lift = (ground + params.radius + self.cfg.drop_height - nodes[:, :2, 1]).amax(dim=1, keepdim=True)
        y = nodes[..., 1] + lift
        pos = torch.stack([x, y], dim=-1)
        zeros = torch.zeros_like(params.radius)
        return State(pos=pos, vel=torch.zeros_like(pos), angle=zeros, omega=zeros.clone())

    # ------------------------------------------------------------ dynamics
    def accelerations(
        self, state: State, params: BikeParams, tracks: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Linear accelerations ``(P, 4, 2)`` and wheel angular accelerations ``(P, 2)``.

        ``tracks`` gives the terrain track of every bike (default: track 0).
        """
        cfg = self.cfg
        pos, vel, omega = state.pos, state.vel, state.omega
        mass = params.mass

        # --- springs (Hooke + damping along the spring axis) ----------------
        d = pos[:, self._j] - pos[:, self._i]  # (P, 6, 2) vector from node i to node j
        length = d.norm(dim=-1).clamp_min(1e-6)
        u = d / length.unsqueeze(-1)
        rel_speed = ((vel[:, self._j] - vel[:, self._i]) * u).sum(-1)
        tension = params.stiffness * (length - params.rest_length) + params.damping * rel_speed
        spring_force = torch.einsum("en,pec->pnc", self._incidence, tension.unsqueeze(-1) * u)

        # --- per-unit-mass forces: gravity and air drag --------------------
        acc = spring_force / mass.unsqueeze(-1) - cfg.air_drag * vel
        acc = acc + torch.tensor([0.0, -cfg.gravity], device=self.device, dtype=self.dtype)

        # --- wheel / ground contact -----------------------------------------
        wheel_pos, wheel_vel = pos[:, :2], vel[:, :2]
        radius = params.radius
        h, slope = self.terrain.height_and_slope(wheel_pos[..., 0], tracks)
        inv = torch.rsqrt(1.0 + slope * slope)
        normal = torch.stack([-slope * inv, inv], dim=-1)  # (P, 2, 2) unit normal
        tangent = torch.stack([inv, slope * inv], dim=-1)  # (P, 2, 2) unit tangent
        gap = (wheel_pos[..., 1] - h) * inv  # distance centre -> ground line
        penetration = (radius - gap).clamp_min(0.0)
        in_contact = penetration > 0
        normal_speed = (wheel_vel * normal).sum(-1)
        # normal force per unit wheel mass; the ground can push but never pull
        normal_acc = torch.where(
            in_contact,
            (cfg.contact_stiffness * penetration - cfg.contact_damping * normal_speed).clamp_min(0.0),
            torch.zeros_like(penetration),
        )
        # slip velocity of the contact point: v.t + omega * r
        slip = (wheel_vel * tangent).sum(-1) + omega * radius
        # regularised Coulomb friction; the regularisation velocity is widened
        # when needed so that friction can never reverse the slip in one step
        # (3/m bounds the combined linear + rotational compliance of a disc)
        slip_scale = torch.maximum(
            torch.full_like(normal_acc, cfg.slip_velocity),
            3.0 * cfg.friction * normal_acc * cfg.dt,
        )
        friction_acc = -cfg.friction * normal_acc * torch.tanh(slip / slip_scale)
        contact_acc = normal_acc.unsqueeze(-1) * normal + friction_acc.unsqueeze(-1) * tangent
        acc = torch.cat([acc[:, :2] + contact_acc, acc[:, 2:]], dim=1)

        # --- wheel spin --------------------------------------------------------
        wheel_mass = mass[:, :2]
        inertia = 0.5 * wheel_mass * radius * radius
        # driving forward (+x) means spinning clockwise, i.e. omega < 0
        forward_speed = -omega
        motor = -params.torque * (1.0 - forward_speed / cfg.max_wheel_speed).clamp(0.0, 1.0)
        friction_torque = friction_acc * wheel_mass * radius
        rolling = -cfg.rolling_resistance * inertia * omega
        alpha = (motor + friction_torque + rolling) / inertia
        return acc, alpha

    def _integrate(self, state: State, params: BikeParams, tracks: torch.Tensor | None = None) -> State:
        dt = self.cfg.dt
        if self.cfg.integrator == "semi_implicit_euler":
            acc, alpha = self.accelerations(state, params, tracks)
            vel = state.vel + dt * acc
            omega = state.omega + dt * alpha
            return State(state.pos + dt * vel, vel, state.angle + dt * omega, omega)

        # classical RK4 on (pos, vel, angle, omega)
        def deriv(s: State):
            a, al = self.accelerations(s, params, tracks)
            return s.vel, a, s.omega, al

        def shifted(s: State, k, h):
            return State(s.pos + h * k[0], s.vel + h * k[1], s.angle + h * k[2], s.omega + h * k[3])

        k1 = deriv(state)
        k2 = deriv(shifted(state, k1, dt / 2))
        k3 = deriv(shifted(state, k2, dt / 2))
        k4 = deriv(shifted(state, k3, dt))
        combo = [(a + 2 * b + 2 * c + d) / 6 for a, b, c, d in zip(k1, k2, k3, k4)]
        return shifted(state, combo, dt)

    # ------------------------------------------------------------ rollout
    def _advance(
        self, state: State, book: Tracker, params: BikeParams, tracks: torch.Tensor, t: torch.Tensor
    ) -> tuple[State, Tracker]:
        """One step for all bikes: integrate, test termination, freeze finished bikes.

        A pure function of tensors (``t`` is a 0-d tensor), so it can be
        compiled with ``torch.compile`` and stays differentiable.
        """
        cfg = self.cfg
        P = params.batch_size
        alive = book.status == RUNNING
        new = self._integrate(state, params, tracks)

        finite = torch.isfinite(new.pos).flatten(1).all(dim=1) & torch.isfinite(new.omega).all(dim=1)
        body = new.pos[:, 2:]
        crashed = (body[..., 1] - self.terrain.height(body[..., 0], tracks) < cfg.body_radius).any(dim=1)
        cx = (new.pos[..., 0] * params.mass).sum(dim=1) / params.mass.sum(dim=1)
        best = torch.where(alive & finite, torch.maximum(book.best, cx), book.best)
        progressed = best > book.last_progress_x + cfg.stall_progress
        last_x = torch.where(progressed, best, book.last_progress_x)
        last_t = torch.where(progressed, t.expand_as(book.last_progress_t), book.last_progress_t)
        stalled = (t - last_t) > cfg.stall_time
        finished = cx > self.terrain.length - 5.0

        new_status = torch.where(~finite, NUMERICAL, book.status)
        new_status = torch.where(finite & crashed, CRASHED, new_status)
        new_status = torch.where(finite & ~crashed & finished, FINISHED, new_status)
        new_status = torch.where(finite & ~crashed & ~finished & stalled, STALLED, new_status)
        status = torch.where(alive, new_status, book.status)
        time_alive = torch.where(alive, t.expand_as(book.time_alive), book.time_alive)

        # bikes that are still running take the new state, the rest freeze
        keep = (alive & finite).view(P, 1, 1)
        keep_w = keep.view(P, 1)
        state = State(
            pos=torch.where(keep, new.pos, state.pos),
            vel=torch.where(keep, new.vel, torch.zeros_like(state.vel)),
            angle=torch.where(keep_w, new.angle, state.angle),
            omega=torch.where(keep_w, new.omega, torch.zeros_like(state.omega)),
        )
        return state, Tracker(best, last_x, last_t, status, time_alive)

    def _step_fn(self):
        if not self.cfg.compile:
            return self._advance
        if self._compiled is None:
            try:
                self._compiled = torch.compile(self._advance, dynamic=False)
            except Exception as exc:  # pragma: no cover - platform dependent
                warnings.warn(f"torch.compile unavailable ({exc}); falling back to eager mode", stacklevel=2)
                self.cfg.compile = False
                return self._advance
        return self._compiled

    def simulate(
        self,
        params: BikeParams,
        duration: float | None = None,
        record_every: int = 0,
        tracks: torch.Tensor | None = None,
    ) -> SimResult:
        """Run all bikes until they crash, stall, finish or time runs out.

        Parameters
        ----------
        params:
            Batched bike parameters (moved to the simulator's device).
        duration:
            Overrides ``cfg.duration``.
        record_every:
            If > 0, store node positions every ``record_every`` steps (on CPU),
            e.g. for animations.  Recording disables the early exit, so replays
            are uniform in time.
        tracks:
            ``(P,)`` terrain track index of every bike (default: all on track 0).
        """
        cfg = self.cfg
        params = params.to(self.device, self.dtype)
        P = params.batch_size
        if tracks is None:
            tracks = torch.zeros(P, device=self.device, dtype=torch.long)
        tracks = tracks.to(self.device)
        if int(tracks.max()) >= self.terrain.n_tracks:
            raise ValueError(f"track index {int(tracks.max())} but the terrain has {self.terrain.n_tracks} track(s)")
        state = self.initial_state(params, tracks)
        n_steps = int(round((duration or cfg.duration) / cfg.dt))
        start = (state.pos[..., 0] * params.mass).sum(dim=1) / params.mass.sum(dim=1)
        zeros = torch.zeros(P, device=self.device, dtype=self.dtype)
        book = Tracker(
            best=start.clone(),
            last_progress_x=start.clone(),
            last_progress_t=zeros,
            status=torch.full((P,), RUNNING, device=self.device, dtype=torch.long),
            time_alive=zeros.clone(),
        )
        advance = self._step_fn()
        times = torch.arange(n_steps + 1, device=self.device, dtype=self.dtype) * cfg.dt

        rec_t, rec_pos, rec_ang, rec_alive = [], [], [], []

        def record(i):
            rec_t.append(i * cfg.dt)
            rec_pos.append(state.pos.detach().cpu())
            rec_ang.append(state.angle.detach().cpu())
            rec_alive.append((book.status == RUNNING).cpu())

        if record_every:
            record(0)

        step = 0
        for step in range(1, n_steps + 1):
            state, book = advance(state, book, params, tracks, times[step])
            if record_every:
                if step % record_every == 0:
                    record(step)
            elif step % cfg.check_every == 0 and not bool((book.status == RUNNING).any()):
                break

        status = torch.where(book.status == RUNNING, TIMEOUT, book.status)
        result = SimResult(fitness=book.best - start, status=status, time_alive=book.time_alive, steps=step)
        if record_every:
            result.times = torch.tensor(rec_t)
            result.positions = torch.stack(rec_pos)
            result.angles = torch.stack(rec_ang)
            result.alive = torch.stack(rec_alive)
        return result
