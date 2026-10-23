# Numerical integration

The equations of motion form a first-order system
\(\dot{\mathbf{s}} = \mathbf{f}(\mathbf{s})\) for the state
\(\mathbf{s} = (\mathbf{x}, \mathbf{v}, \theta, \omega)\). Two integrators are
implemented (`sim.integrator`).

## Semi-implicit (symplectic) Euler — the default

\[
\mathbf{v}_{t+1} = \mathbf{v}_t + \Delta t\, \mathbf{a}(\mathbf{x}_t, \mathbf{v}_t), \qquad
\mathbf{x}_{t+1} = \mathbf{x}_t + \Delta t\, \mathbf{v}_{t+1}.
\]

The only difference from explicit Euler is that the position update uses the
*new* velocity. For Hamiltonian systems this makes the scheme *symplectic*: it
conserves a slightly perturbed energy exactly, so energy oscillates instead
of drifting. It needs one force evaluation per step, a quarter of RK4's cost.

### Stability of a spring

For a harmonic oscillator \(\ddot x = -\Omega^2 x\), one step of semi-implicit
Euler is the linear map

\[
\begin{pmatrix} x \\ v \end{pmatrix}_{t+1}
=
\begin{pmatrix} 1 - \Omega^2\Delta t^2 & \Delta t \\ -\Omega^2\Delta t & 1 \end{pmatrix}
\begin{pmatrix} x \\ v \end{pmatrix}_{t},
\]

whose determinant is 1 and whose trace is \(2 - \Omega^2\Delta t^2\). The eigenvalues
lie on the unit circle (bounded, oscillating motion) exactly when
\(|2 - \Omega^2\Delta t^2| \le 2\), i.e.

\[
\Delta t \le \frac{2}{\Omega}.
\]

### Stability of a damper

For pure damping \(\dot v = -\gamma v\) the update is \(v_{t+1} = (1 - \gamma\Delta t)v_t\),
which is stable for \(\gamma \Delta t \le 2\).

### Choosing \(\Delta t\) for every possible bike

The time step must be stable for *every* genome in the box, so the worst case
is the lightest node attached to the stiffest, most damped springs:

| mode | worst case | rate | limit on \(\Delta t\) |
|---|---|---|---|
| spring | \(m = 0.5\) kg, three springs of \(k = 5000\) N/m, relative motion (\(\times 2\)) | \(\Omega = \sqrt{3\cdot 5000\cdot 2/0.5} \approx 245\) rad/s | 8.2 ms |
| spring damping | three dampers of \(c = 30\) N s/m | \(\gamma = 3\cdot 30\cdot 2/0.5 = 360\ \mathrm{s^{-1}}\) | 5.6 ms |
| ground contact | \(k_c = 2\cdot 10^4\ \mathrm{s^{-2}}\) | \(\Omega = 141\) rad/s | 14 ms |
| contact damping | \(c_c = 120\ \mathrm{s^{-1}}\) | \(\gamma = 120\ \mathrm{s^{-1}}\) | 16.7 ms |
| friction | adaptive \(v_\varepsilon\) (see physics) | — | always satisfied |

The default \(\Delta t = 4\) ms leaves a safety margin over the tightest bound
(spring damping). This is why the damping gene's upper limit is 30 N s/m: at 60
N s/m the bound would drop to 2.8 ms. A unit test simulates 512 random genomes
plus the two extreme corners of the genome box and checks that no value becomes
non-finite.

A 60 s evaluation is 15 000 steps.

## Classical Runge–Kutta (RK4)

\[
\begin{aligned}
k_1 &= f(s_t), &
k_2 &= f(s_t + \tfrac{\Delta t}{2}k_1), \\
k_3 &= f(s_t + \tfrac{\Delta t}{2}k_2), &
k_4 &= f(s_t + \Delta t\, k_3), \\
s_{t+1} &= s_t + \tfrac{\Delta t}{6}(k_1 + 2k_2 + 2k_3 + k_4).
\end{aligned}
\]

Fourth-order accurate but four force evaluations per step. With penalty contacts
the dynamics are only piecewise smooth (the force switches on at impact), so the
higher order buys little accuracy during collisions. RK4 is kept for
validation: the energy-conservation test uses it with \(\Delta t = 0.2\) ms
and checks that energy is conserved to 0.1 %.

!!! note "A bug in the original integrator"
    The workshop version used RK4 but updated positions with the *average
    velocity* instead of *average velocity × Δt* (`R += (θ1+2θ2+2θ3+θ4)/6`),
    which made every displacement 100 times too large at Δt = 0.01 s. Its
    contact model also only removed the normal velocity without pushing
    wheels back out, so wheels sank into the ground.

## Validation tests

`tests/test_physics.py` compares the engine against analytic results:

| test | checks |
|---|---|
| free fall | \(y(t) = y_0 - \tfrac12 g t^2\) and \(v(t) = -gt\) |
| spring period | \(T = 2\pi\sqrt{\mu/k}\) with reduced mass \(\mu = m/2\), both integrators, 2 % |
| energy | kinetic + elastic energy conserved without damping (RK4, 0.1 %) |
| rest | a bike dropped on flat ground settles on its wheels without drifting |
| motor | a driven bike moves forward and never exceeds \(\omega_{\max} r\) |
| friction | with \(\mu = 0.3\) a 0.6 slope cannot be climbed |
| crash | an upside-down bike is flagged as crashed |
| stability | 514 random/extreme genomes give no non-finite values |
| batching | simulating bikes together equals simulating them one by one |
| gradients | the rollout is differentiable with finite, non-zero gradients |
