# Visualisation

Three layers, each for a different audience:

| layer | tool | used for |
|---|---|---|
| analysis figures | matplotlib (`plots.py`) | the report, the docs, quick inspection of a run |
| animations | matplotlib + Pillow/FFmpeg (`viz.py`) | the README GIF, slides |
| interactive player | HTML5 canvas, no dependencies (`docs/player/`) | the web page: explore any run in the browser |

## Analysis figures — `genetic-bike report`

For **one run** (`genetic-bike report runs/showcase --animations`):

* `fitness.png` — champion, population mean and median, and the 10–90 % band
  of distance per generation.
* `metrics.png` — a grid with one panel per metric (distance, speed, survival
  time, mass, body-mass fraction, wheel radii, torque, torque per mass,
  wheelbase, centre-of-mass height, frame size, stiffness, damping). Each shows
  the population mean, its 10–90 % band (the *within-generation spread*) and the
  champion's value, so you can see which traits evolution fixes and which
  stay diverse.
* `fitness_heatmap.png` — the full fitness distribution of every generation on a
  log colour scale. Horizontal bands are *obstacles*: many bikes fail at the
  same place.
* `status.png` — stacked shares of crashed / stalled / timed-out bikes.
* `champion_gallery.png` — the champion's body plan at evenly spaced generations
  (spring width ∝ stiffness, node size ∝ mass).
* `champion_evolution.gif` — one frame per generation: the champion's body plan
  next to the fitness curve.

For **several runs** (`genetic-bike report runs/ga_seed* runs/random_seed* --out figures/trials`):

* `trials_<metric>.png` — every trial as a thin line plus the across-trial mean
  ± standard deviation, for distance, speed, mass, wheel radius and torque
  (choose with `--metrics`);
* `comparison_best_so_far.png`, `comparison_mean.png` — runs grouped by
  algorithm (GA vs random search), mean ± std over seeds;
* `champion_gallery.png` — one row per trial, so you can see whether
  independent runs converge to similar designs.

`genetic-bike generalize RUN...` adds `generalization.png`: champion distance on
the training tracks vs on unseen tracks.

## Race animations — `genetic-bike replay`

```bash
genetic-bike replay runs/showcase --generations 1 -1          # first vs last champion
genetic-bike replay runs/showcase --generations 1 10 30 -1    # several generations as ghosts
```

Champions of the chosen generations race on the same track as **ghosts**: they
do not collide, and each is drawn in a colour running from orange (early) to blue
(late). The camera follows the leader. A mini-map shows the whole track with
every bike's position. A bike that has stopped is drawn faded. The output format
follows the extension (`.gif` via Pillow, `.mp4` via FFmpeg).

The animation reuses its artists and only updates coordinates each frame. The
original `Vis` class cleared and redrew the whole axes on every frame.

## Interactive web player

`docs/player/` is a small, dependency-free web app (HTML + CSS + ~500 lines of
JavaScript on a `<canvas>`), published with the documentation.

* choose a run; replays of up to a dozen champions are embedded in its JSON;
* toggle which champions race (presets: *first vs last*, *every few gens*,
  *all*, *best only*); double-click a chip to inspect that bike's genes;
* play / pause / scrub / change speed; the camera follows the leader;
* a live leaderboard and a mini-map;
* an *Evolution* chart for **any recorded metric**: champion line, population
  mean and 10–90 % band, with markers for the champions shown in the race;
* follows the system's light/dark preference.

Data comes from `genetic-bike export-web`:

```bash
genetic-bike export-web runs/showcase runs/ga_seed1 runs/random_seed1 --out docs/player/data
python -m http.server -d docs/player 8000      # open http://localhost:8000
```

The JSON contains the terrain (sub-sampled to 20 cm), the history of every
metric, and for each selected champion its genes and a trajectory of
`[x0, y0, …, x3, y3, θ0, θ1]` frames at 25 fps, rounded to millimetres
(about 1 MB per run). Trajectories are produced with the run's own configuration
and numerical path, so the replayed distance on track 0 is exactly what evolution
measured on that track.
