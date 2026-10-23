# Physics of the bikes

Every bike is a planar **mass–spring system** with four nodes: two *wheels*
(nodes 0 and 1) and two *body nodes* (nodes 2 and 3), connected pairwise by six
damped springs. The wheels are rigid discs that touch the ground, spin and are
driven by motors. The body nodes are point masses: if one of them touches the
ground, the bike has crashed.

## Degrees of freedom

For a single bike the state is

\[
\mathbf{x}_n \in \mathbb{R}^2,\quad \dot{\mathbf{x}}_n \in \mathbb{R}^2 \quad (n = 0,\dots,3),
\qquad
\theta_w,\ \omega_w = \dot\theta_w \quad (w = 0, 1),
\]

that is 8 translational plus 2 rotational degrees of freedom (the wheel angles only
matter for drawing). In the code a population of \(P\) bikes is stored as
tensors `pos` and `vel` of shape `(P, 4, 2)` and `omega` of shape `(P, 2)`.

Newton's second law for each node and Euler's law for each wheel:

\[
m_n \ddot{\mathbf{x}}_n = \mathbf{F}^{\text{grav}}_n + \mathbf{F}^{\text{spring}}_n + \mathbf{F}^{\text{drag}}_n + \mathbf{F}^{\text{contact}}_n,
\qquad
I_w \dot\omega_w = \tau^{\text{motor}}_w + \tau^{\text{friction}}_w + \tau^{\text{roll}}_w,
\]

with \(I_w = \tfrac12 m_w r_w^2\) for a uniform disc. The terms are derived below.

## Gravity and air drag

\[
\mathbf{F}^{\text{grav}}_n = -m_n g\,\hat{\mathbf{y}}, \qquad
\mathbf{F}^{\text{drag}}_n = -c_{\text{air}}\, m_n \dot{\mathbf{x}}_n,
\]

with \(g = 9.81\ \mathrm{m/s^2}\) and a small linear drag \(c_{\text{air}} = 0.01\ \mathrm{s^{-1}}\)
that removes energy at high speed.

## Damped springs

Spring \(e\) connects nodes \(i\) and \(j\), with stiffness \(k_e\), damping
\(c_e\) and rest length \(L_e\) (the initial distance between the nodes). With

\[
\mathbf{d}_e = \mathbf{x}_j - \mathbf{x}_i, \qquad \ell_e = \|\mathbf{d}_e\|, \qquad
\hat{\mathbf{u}}_e = \mathbf{d}_e / \ell_e,
\]

the scalar *tension* combines Hooke's law with a damper that acts on the rate
of change of the spring length:

\[
f_e = k_e\,(\ell_e - L_e) + c_e\,(\dot{\mathbf{x}}_j - \dot{\mathbf{x}}_i)\cdot \hat{\mathbf{u}}_e .
\]

A positive tension pulls node \(i\) towards \(j\) and node \(j\) towards \(i\):

\[
\mathbf{F}^{\text{spring}}_i \mathrel{+}= f_e \hat{\mathbf{u}}_e, \qquad
\mathbf{F}^{\text{spring}}_j \mathrel{-}= f_e \hat{\mathbf{u}}_e.
\]

Projecting the damping onto the spring axis matters: a damper that acted on
absolute velocities (as in the original code, \(\mathbf{F} = B\,\mathbf{V}\))
would also brake rigid translations and rotations of the whole bike, which is
unphysical. Along the axis, the damper only dissipates *deformation* energy.

In matrix form, with the incidence matrix \(A \in \{-1,0,1\}^{6\times4}\)
(\(A_{ei} = +1\), \(A_{ej} = -1\)), all spring forces of all bikes are one
`einsum`:

\[
\mathbf{F}^{\text{spring}} = A^{\top} \big(f \odot \hat{\mathbf{U}}\big).
\]

## The terrain

The ground of track \(k\) is the graph of a function \(y = h_k(x)\), sampled on a
uniform grid (\(\Delta x = 5\) cm) and interpolated linearly. The slope
\(h'_k(x)\) is precomputed by central differences and interpolated in the same way.
A lookup is therefore \(O(1)\): one index computation and two gathers. The original
code instead searched for the nearest of 10⁶ ground points.

Profiles are **multi-octave value noise**: random values at lattice points of
spacing \(\lambda_o\), interpolated with the smoothstep \(t^2(3-2t)\), and summed
over octaves with halving wavelengths and amplitudes multiplied by 0.45:

\[
n(x) = \frac{\sum_{o=0}^{4} 0.45^{o}\, v_o\!\left(x / \lambda_o\right)}{\sum_o 0.45^{o}},
\qquad \lambda_o = 16\,\mathrm{m} \cdot 2^{-o}.
\]

An envelope makes the track harder with distance: zero on an 8 m run-up, then
an amplitude that grows by 0.12 m per metre up to 14 m. Finally every segment's
slope is clipped to \(|h'| \le 1.2\) by re-integrating the clipped
differences. Slopes steeper than the friction coefficient (\(\mu = 1\)) cannot
be climbed from rest and need momentum. That is a hard but possible obstacle,
whereas unbounded slopes produce impossible walls.

## Wheel–ground contact

### Geometry

Near the wheel, the ground is approximated by its tangent line at the wheel's
abscissa \(x_w\). With \(s = h'(x_w)\), the unit normal and tangent are

\[
\hat{\mathbf{n}} = \frac{(-s,\ 1)}{\sqrt{1+s^2}}, \qquad
\hat{\mathbf{t}} = \frac{(1,\ s)}{\sqrt{1+s^2}},
\]

and the distance from the wheel centre to the tangent line is

\[
\delta_{\text{gap}} = \frac{y_w - h(x_w)}{\sqrt{1+s^2}}.
\]

The wheel penetrates the ground by \(\delta = \max(0,\ r_w - \delta_{\text{gap}})\).

### Normal force: penalty method

Instead of solving for exact non-penetration constraints, the ground behaves
like a very stiff, damped spring that is active only during contact (the
*penalty method*). The normal force is written **per unit wheel mass**:

\[
\frac{F_n}{m_w} = a_n = \max\!\big(0,\ k_c\,\delta - c_c\,\dot{\mathbf{x}}_w\cdot\hat{\mathbf{n}}\big)\ \ \text{if } \delta > 0,
\qquad k_c = 2\times10^4\ \mathrm{s^{-2}},\ c_c = 120\ \mathrm{s^{-1}}.
\]

Scaling by mass makes the contact's natural frequency \(\sqrt{k_c} \approx 141\ \mathrm{rad/s}\)
independent of the mass genes, so a single time step is stable for every
possible bike. The \(\max(0,\cdot)\) means the ground can push but never pull. The
damping ratio \(\zeta = c_c / (2\sqrt{k_c}) \approx 0.42\) gives a short,
slightly bouncy impact. A resting wheel carrying load \(W\) sinks by
\(W/(m_w k_c)\), a few millimetres.

### Friction: regularised Coulomb

The velocity of the material point of the wheel that touches the ground is the
centre velocity plus the rotational contribution. The contact point sits at
\(\mathbf{r}_c = -r_w\hat{\mathbf{n}}\) from the centre, and with the 2-D cross
product \(\omega \times \mathbf{r} = \omega(-r_y, r_x)\) its tangential (*slip*)
velocity simplifies to

\[
v_s = \dot{\mathbf{x}}_w \cdot \hat{\mathbf{t}} + \omega_w r_w .
\]

(Rolling without slipping is \(v_s = 0\), i.e. \(v = -\omega r\). Driving to
\(+x\) means spinning clockwise, \(\omega < 0\).)

Coulomb's law says the friction force opposes slip with magnitude
\(\mu F_n\). Its sign function is discontinuous at zero slip, so the
simulation uses the smooth approximation

\[
a_t = -\mu\, a_n \tanh\!\left(\frac{v_s}{v_\varepsilon}\right).
\]

For \(|v_s| \gg v_\varepsilon\) this is exact Coulomb friction. For small slip it
behaves like a viscous damper with coefficient \(\mu a_n / v_\varepsilon\).

**Adaptive regularisation.** A stiff viscous friction can destabilise the
explicit integrator: within one step it could reverse the slip and overshoot.
The friction impulse acts both on the wheel's translation (inverse inertia
\(1/m_w\)) and its rotation (inverse inertia \(r_w^2/I_w = 2/m_w\)), so the slip
of a disc responds to a friction force \(F\) with rate \(3F/m_w\). Requiring
that the linearised friction cannot more than cancel the slip within one step
\(\Delta t\) gives

\[
\frac{\mu a_n}{v_\varepsilon}\cdot 3\,\Delta t \le 1
\quad\Longrightarrow\quad
v_\varepsilon = \max\!\big(v_\varepsilon^{0},\ 3\mu a_n \Delta t\big),
\]

with \(v_\varepsilon^0 = 5\) cm/s. The regularisation therefore widens only
when the contact is heavily loaded.

The contact force on the wheel node and the friction torque on the wheel are

\[
\mathbf{F}^{\text{contact}}_w = m_w\big(a_n\hat{\mathbf{n}} + a_t\hat{\mathbf{t}}\big),
\qquad
\tau^{\text{friction}}_w = \mathbf{r}_c \times (m_w a_t \hat{\mathbf{t}}) = m_w a_t r_w .
\]

The same friction that brakes the wheel's spin pushes the bike forward. This is
how motor torque becomes motion, and why bikes cannot climb slopes steeper than
\(\mu\) from rest (this is verified by a unit test).

## Motors

Each wheel has a motor with maximal (stall) torque \(\tau_{\max,w}\) given by its
gene. Real electric motors lose torque as they spin up, which is modelled by the
linear torque–speed curve of a DC motor:

\[
\tau^{\text{motor}}_w = -\tau_{\max,w}\ \operatorname{clip}\!\left(1 - \frac{-\omega_w}{\omega_{\max}},\ 0,\ 1\right),
\qquad \omega_{\max} = 12\ \mathrm{rad/s}.
\]

The torque is largest at rest and vanishes at the no-load speed \(\omega_{\max}\).
The top speed of a bike is therefore \(\omega_{\max} r_w\): a 1 m wheel is
twice as fast as a 0.5 m one, which is one of the pressures that evolution
discovers. A small rolling resistance
\(\tau^{\text{roll}}_w = -c_{\text{roll}} I_w \omega_w\) (\(c_{\text{roll}} = 0.02\ \mathrm{s^{-1}}\))
stops free-spinning wheels.

**Simplification.** The motor's reaction torque on the frame is neglected: the
wheel nodes are point masses on the frame, so there is no rigid body for the
reaction to act on. In a real vehicle this reaction tends to lift the front
wheel ("wheelies").

## Start, termination and fitness

Each bike is centred at \(x = 3\) m and lifted so that its lowest wheel is 0.3 m
above the ground. It is dropped at \(t=0\) with zero velocity. A bike stops
being simulated (it is *frozen*) when

| status | condition |
|---|---|
| **crashed** | a body node comes within 0.1 m of the ground |
| **stalled** | no forward progress of 0.25 m during the last 4 s |
| **finished** | its centre of mass passes the end of the track |
| **numerical** | a non-finite value appears (does not happen in practice; tested) |
| **timeout** | still running after 60 s |

The **distance** \(D\) is the maximal forward displacement of the mass-weighted
centre of mass while the bike was running,

\[
D = \max_{t \le t_{\text{stop}}} \frac{\sum_n m_n x_n(t)}{\sum_n m_n} - \frac{\sum_n m_n x_n(0)}{\sum_n m_n},
\]

and the fitness is the mean of \(D\) over the training tracks. Using the maximum
rather than the final position means that a bike which rolls backwards
before crashing keeps its best distance.
