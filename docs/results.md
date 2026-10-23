# Results

All experiments use populations of 256 genomes, each evaluated on 4 training tracks of 400 m for up to
60 s (1024 bikes and up to 15 000 steps per generation). They were run on a laptop CPU, with a GA
generation taking about 7 s. Everything on this page is reproduced by `scripts/run_experiments.sh`.

![training tracks](assets/terrain.png)

## The showcase run

`configs/default.yaml`: seed 42, 100 generations, 12 minutes.

![Best bike](assets/best_bike.gif){ width="640" }

*The best bike (champion of generation 97) on its complete 60 s run on track 0: 332.6 m without a crash.
Its four training-track distances are 332.6, 313.9, 361.2 and 365.0 m (mean 343 m).*

![First vs last](assets/first_vs_last.gif){ width="640" }

![fitness](assets/fitness.png){ width="640" }

- The best random bike of generation 1 travels **132 m** (mean over the four tracks). The *typical*
  random bike barely moves: population mean **12 m**, and 96 % crash.
- The population mean reaches 155 m after 10 generations, 232 m after 50, and plateaus near 250 m.
  The champion reaches **343 m** in generation 97.
- The champion curve rises in **steps**. Each step is a design that clears one more obstacle.

<div class="grid" markdown>

![distribution](assets/fitness_heatmap.png)

![termination](assets/status.png)

</div>

The heat map (left) shows the full distribution of distances in every generation. Horizontal bands
are hard obstacles where many bikes stop. The right panel shows *why* bikes stop: crashes dominate at
first (96 %) and fall to about 12 %. Later the population is limited by hills that are too steep
(stalls, about 40 %) and by the 60 s time limit (about 45 %).

### What evolves

![metrics](assets/metrics.png)

Each panel shows the population mean, its **10–90 % band within the generation**, and the champion
(dashed). Three phases stand out:

1. **Survival (generations 1–10).** Motor torque jumps to near the maximum. The centre of mass drops
   *below* the wheel axles, a pendulum-like stabiliser that keeps the body nodes off the ground. The
   springs soften from about 2600 to 1300 N/m: evolution discovers **suspension**.
2. **Lightening (10–45).** Total mass falls from 11 kg to about 4 kg, torque per mass climbs, and the
   larger wheel grows to about 0.9 m (top speed is ω<sub>max</sub>·r).
3. **Two large wheels (45–70).** The smaller wheel suddenly grows from 0.65 to 0.9 m, then the
   population plateaus. Final champion: wheels 0.99 / 0.89 m, mass 2.5 kg (the minimum is 2 kg),
   63 N m of torque, centre of mass 0.16 m below the axles.

Genetic diversity falls from 0.288 (uniform) to about 0.07 by generation 20 and stays there, the
balance between selection and mutation.

![gallery](assets/champion_gallery.png)

![champion evolution](assets/champion_evolution.gif){ width="640" }

## GA vs random search (5 trials)

Five seeds × 60 generations for the GA and for random search with the same budget. For each seed, both
start from the same initial population.

![comparison](assets/comparison.png){ width="640" }

| best distance [m] | seed 1 | seed 2 | seed 3 | seed 4 | seed 5 | mean ± std |
|---|---|---|---|---|---|---|
| GA | 328.0 | 302.8 | 223.3 | 284.7 | 298.4 | **287.5 ± 35.0** |
| random search | 200.6 | 162.1 | 236.9 | 192.1 | 206.4 | 199.6 ± 24.1 |

| final population mean [m] | |
|---|---|
| GA | **216.1 ± 14.7** |
| random search | 12.1 ± 2.4 |

- Random search improves quickly at first (256 fresh lucky draws per generation), then saturates
  near 200 m. The GA overtakes it after about 10 generations and is still improving at 60.
- The GA's best beats random search's best in 24 of 25 run pairs (exact one-sided Mann–Whitney
  p ≈ 0.008). For the *population* the gap is enormous: 216 m vs 12 m.
- **Seed 3 is a local optimum.** It converged early on a long, thin frame with two small wheels.
  Growing one wheel alone destabilises the bike, so mutation cannot escape. Its best (223 m) is below
  the luckiest random bike of the same seed. This is premature convergence, the classic GA failure mode.

![trial gallery](assets/trials_gallery.png)

Different seeds find **different designs**: two large wheels (seeds 1 and 5), a large rear and a small
front wheel (seed 2), a long frame (seed 4), and the small-wheeled optimum of seed 3.

### Metrics across trials, with two kinds of spread

![group metrics](assets/group_metrics.png)

Each panel shows the across-trial mean of the population mean (line), **± 1 std across trials** (dark
band) and the **average within-generation 10–90 % range** (light band). Reproducible GA trends: mass
falls from 11 to about 5 kg, torque per mass roughly quadruples, springs soften while damping grows,
and the wheelbase and both wheel radii grow. Random search stays at the prior.

## Generalisation to unseen tracks

Champions of runs trained on **4 tracks** and on **1 track** (seeds 1–3), evaluated on 16 held-out
tracks:

![generalisation](assets/generalization.png){ width="640" }

| final champions | training distance | held-out distance (mean of 3) | held-out / training |
|---|---|---|---|
| 4 training tracks | 328 / 303 / 223 m | **201 m** | 0.71 |
| 1 training track | 370 / 299 / 201 m | 177 m | 0.63 |

Single-track champions look better on their own track but generalise worse, and their held-out score
jumps between generations (seed 1: 239 → 147 → 254 m). That is the signature of selecting lucky
trajectories (see [Chaos and robust fitness](theory/robustness.md)). With three runs per group, this is
indicative rather than conclusive.

## Ablations

Starting from the seed-1 baseline (tournament size k = 3, mutation probability 0.08, 4 elites), one
setting at a time. These are single runs, and the seed-to-seed spread is about ±35 m, so read trends,
not decimals.

![ablations](assets/ablations.png)

| variant | best so far [m] | first gen ≥ 250 m | final pop. mean [m] | final diversity |
|---|---|---|---|---|
| baseline | 328.0 | 16 | 235.6 | 0.073 |
| weaker selection, k = 2 | 301.2 | 19 | 219.4 | 0.103 |
| stronger selection, k = 6 | 318.3 | 9 | 229.3 | 0.066 |
| less mutation, p = 0.02 | 295.9 | 18 | 229.0 | **0.039** |
| more mutation, p = 0.25 | **341.5** | 9 | 227.6 | 0.088 |
| no elitism | 326.3 (best ever; final champion only 304.9) | 14 | 233.3 | 0.076 |

- **Selection pressure** trades speed against diversity: k = 6 reaches 250 m in 9 generations, while
  k = 2 keeps more diversity but is slower.
- **Too little mutation** collapses diversity and the search stalls. More mutation finds the best bike
  of all runs, so the default rate is on the low side for 28 genes.
- **Without elitism** the champion is lost to variation: the final generation's best is 21 m below the
  best ever seen.
- The population mean barely changes: these settings mostly affect how fast the *best* bikes advance.
