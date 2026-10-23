# Evolutionary algorithms

The design of a bike, meaning where its four nodes sit, how heavy they are, how big
the wheels are, how strong the motors and springs are, is a point in a
28-dimensional box. The quality of a design is only available through a
*simulation*: there is no formula for "distance travelled", the function is
non-smooth (a bike either flips on a bump or it does not), and it is noisy in
the sense discussed in [Chaos and robust fitness](robustness.md). This is the
setting evolutionary algorithms were made for: they only need to *evaluate*
candidates, never to differentiate the objective.

## The optimisation problem

Let \(\mathbf{g} \in [0,1]^{G}\) be a normalised genome with \(G = 28\) genes and
\(\phi : [0,1]^G \to \mathbb{R}^{G}\) the affine map to physical units,

\[
\phi_i(g_i) = \ell_i + g_i\,(u_i - \ell_i),
\]

where \([\ell_i, u_i]\) is the admissible range of gene \(i\) (see the gene table
below). The fitness of a genome is the distance its bike travels, averaged
over a set of \(T\) training tracks \(\{\tau_1,\dots,\tau_T\}\):

\[
F(\mathbf{g}) = \frac{1}{T}\sum_{k=1}^{T} D\big(\phi(\mathbf{g}), \tau_k\big),
\qquad
\mathbf{g}^\star = \arg\max_{\mathbf{g}\in[0,1]^G} F(\mathbf{g}).
\]

\(D\) is computed by the physics engine: the maximal forward displacement of
the bike's centre of mass before it crashes, stalls or runs out of time.

Working in the normalised box has two advantages: the genetic operators are
unit-free (a mutation of 0.08 means "8 % of the range" for every gene), and the
bounds are enforced by simple clipping.

## Anatomy of a genetic algorithm

A genetic algorithm (GA) maintains a *population* \(\mathcal{P}_t = \{\mathbf{g}^{(1)},\dots,\mathbf{g}^{(P)}\}\)
and iterates

1. **evaluation** — compute \(F\) for every individual (here: one batched
   simulation of \(P \times T\) bikes);
2. **selection** — choose parents, preferring fitter individuals;
3. **variation** — create children by *crossover* (recombining two parents)
   and *mutation* (small random perturbations);
4. **replacement** — the children form the next generation, possibly together
   with the best individuals of the current one (*elitism*).

Selection drives the population towards good regions (*exploitation*);
variation keeps generating new candidates (*exploration*). Every
hyper-parameter of the GA tunes the balance between the two.

```mermaid
flowchart LR
    A[random population] --> B[evaluate all genomes<br/>batched physics]
    B --> C[tournament selection]
    C --> D[SBX crossover]
    D --> E[Gaussian mutation]
    E --> F[elites + children]
    F --> B
```

### Representation: real-coded instead of binary

The original workshop code encoded every parameter as a bit string, as in
Holland's classic GA. For continuous parameters this has known drawbacks: a
one-bit change can move a value by half its range (Hamming cliffs), and the
precision is fixed by the number of bits. The new implementation uses a
**real-coded GA**, where genes are floating-point numbers, together with operators
designed for them.

### Tournament selection

To pick one parent, draw \(k\) individuals uniformly at random (with
replacement) and keep the fittest. Tournament selection only depends on the
*ranking* of fitness values, so it is invariant to any monotone
transformation of \(F\) and robust to outliers.

If individuals are ranked so that rank \(r=1\) is the worst and \(r=P\) the
best, the probability that the individual of rank \(r\) wins a tournament is

\[
\Pr[\text{winner has rank } r] = \left(\frac{r}{P}\right)^{k} - \left(\frac{r-1}{P}\right)^{k},
\]

so the expected rank of the winner is approximately \(\frac{k}{k+1}P\). With
\(k = 3\) (the default) a winner is on average at the 75th percentile, and the
selection pressure grows with \(k\) (\(k=1\) is no selection at all). The
best individual is expected to receive about \(k\) copies per generation, so
the *takeover time* is roughly \(\ln P / \ln k\) generations.

### Simulated binary crossover (SBX)

SBX (Deb & Agrawal, 1995) produces two children \(c_1, c_2\) from parents
\(p_1, p_2\) gene by gene:

\[
c_{1} = \tfrac12\big[(1+\beta)\,p_1 + (1-\beta)\,p_2\big], \qquad
c_{2} = \tfrac12\big[(1-\beta)\,p_1 + (1+\beta)\,p_2\big],
\]

with the *spread factor* \(\beta\) drawn from

\[
\beta =
\begin{cases}
(2u)^{\frac{1}{\eta+1}} & u \le \tfrac12,\\[4pt]
\left(\dfrac{1}{2(1-u)}\right)^{\frac{1}{\eta+1}} & u > \tfrac12,
\end{cases}
\qquad u \sim \mathcal{U}(0,1).
\]

Properties that make SBX the real-valued analogue of one-point crossover:

* the children's mean equals the parents' mean, \(\tfrac12(c_1+c_2) = \tfrac12(p_1+p_2)\)
  (this is checked by a unit test);
* the spread \(|c_1 - c_2| = \beta\,|p_1-p_2|\) is proportional to the parents'
  distance, so the search contracts automatically as the population converges;
* the distribution index \(\eta\) controls how far children land: large \(\eta\)
  produces children close to their parents (\(\eta = 10\) by default).

Each pair crosses with probability \(p_c = 0.9\), and inside a crossing pair each
gene is exchanged with probability ½. Children are clipped to \([0,1]\).

### Gaussian mutation

Each gene of each child is perturbed with probability \(p_m\) by
\(\mathcal{N}(0, \sigma^2)\) and clipped:

\[
g_i \leftarrow \operatorname{clip}\big(g_i + \sigma\,\xi_i,\;0,\;1\big), \quad \xi_i\sim\mathcal{N}(0,1).
\]

With \(p_m = 0.08\) and \(G = 28\), a child receives on average 2.2 mutations,
each of typical size 8 % of the gene's range. Mutation reintroduces diversity
that selection and crossover destroy, and it is the only operator that can
reach values outside the convex hull of the current population.

### Elitism

The \(e\) best individuals (\(e = 4\)) are copied unchanged into the next
generation. On a deterministic objective this makes the best fitness
monotonically non-decreasing. The simulator is deterministic for a fixed
device and numerical path, so the "best so far" curve never drops.

### Random search: the baseline

To show that evolution is doing real work, every experiment is compared
with **random search**: each generation is a fresh uniform sample of the box,
with the same evaluation budget. Random search has no memory, so its best
fitness only improves when it gets lucky. The gap between the two curves is
the value added by selection and variation.

## Population statistics recorded every generation

For every metric \(m\) (distance, speed, survival time, mass, wheel radii,
torque, frame geometry, spring constants, see `metrics.py`) the population is
summarised by its mean, standard deviation, 10 %, 50 % and 90 % quantiles and
the champion's value. Two quantities track the *state of the search* itself:

* **genetic diversity** — the mean over genes of the population standard
  deviation in normalised units, \( \bar\sigma = \frac{1}{G}\sum_i \operatorname{std}(g_i) \).
  A uniform population has \(\bar\sigma = 1/\sqrt{12} \approx 0.289\); a
  converged one tends to 0.
* **termination causes** — the share of bikes that crashed, stalled, timed out
  or finished, which shows *why* the population fails at each stage.

## Gene table

| genes | range | unit | meaning |
|---|---|---|---|
| `wheel_1_x`, `wheel_1_y`, …, `body_2_y` (8) | x ∈ [−1.5, 1.5], y ∈ [−1.0, 1.5] | m | node positions in the bike frame |
| `wheel_1_mass` … `body_2_mass` (4) | [0.5, 5] | kg | node masses |
| `wheel_1_radius`, `wheel_2_radius` (2) | [0.2, 1.0] | m | wheel radii |
| `wheel_1_torque`, `wheel_2_torque` (2) | [0, 40] | N m | maximal motor torques |
| `k_*` (6) | [200, 5000] | N/m | spring stiffness of each of the 6 springs |
| `c_*` (6) | [0.5, 30] | N s/m | spring damping of each of the 6 springs |

Spring rest lengths are not genes: they are the distances between the nodes in
the genome's geometry, so every bike starts in mechanical equilibrium apart from
gravity.

## Further reading

* J. H. Holland, *Adaptation in Natural and Artificial Systems*, 1975.
* D. E. Goldberg, *Genetic Algorithms in Search, Optimization and Machine Learning*, 1989.
* K. Deb, R. B. Agrawal, "Simulated binary crossover for continuous search space", *Complex Systems* 9, 1995.
* D. E. Goldberg, K. Deb, "A comparative analysis of selection schemes used in genetic algorithms", *FOGA*, 1991.
* A. E. Eiben, J. E. Smith, *Introduction to Evolutionary Computing*, 2nd ed., 2015.
