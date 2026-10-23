"""Command-line interface: ``genetic-bike <command> ...`` (or ``python -m genetic_bike``)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from .config import RunConfig


def _config_from_args(args) -> RunConfig:
    cfg = RunConfig.load(args.config) if args.config else RunConfig()
    overrides = list(args.set or [])
    for flag, key in [
        ("device", "device"),
        ("generations", "ga.generations"),
        ("population", "ga.population"),
        ("algorithm", "ga.algorithm"),
        ("output_dir", "output_dir"),
    ]:
        value = getattr(args, flag, None)
        if value is not None:
            overrides.append(f"{key}={value}")
    compile_flag = getattr(args, "compile", None)
    if compile_flag is None and not args.config:
        compile_flag = True  # compiled physics is the sensible default for evolution runs
    if compile_flag is not None:
        overrides.append(f"sim.compile={'true' if compile_flag else 'false'}")
    cfg = cfg.override(overrides)
    if args.name:
        cfg.name = args.name
    return cfg


def cmd_evolve(args) -> None:
    from .evolve import evolve

    base = _config_from_args(args)
    seeds = args.seeds or [base.seed]
    for seed in seeds:
        cfg = RunConfig.from_dict(base.to_dict())
        cfg.seed = seed
        if len(seeds) > 1:
            cfg.name = f"{base.name}_seed{seed}"
        evolve(cfg, progress=not args.quiet)


def cmd_replay(args) -> None:
    from .evolve import Evaluator, Run
    from .viz import generation_colors, race

    run = Run.load(args.run)
    cfg = run.config
    cfg.device = args.device or "cpu"
    evaluator = Evaluator.from_config(cfg)
    n = len(run.champions)
    gens = [g if g > 0 else n + 1 + g for g in (args.generations or [1, -1])]
    genomes = [run.champion(g) for g in gens]
    labels = [f"gen {g} (avg {run.history['fitness_best'][g - 1]:.0f} m)" for g in gens]
    out = Path(args.out or run.path / "replay.gif")
    race(
        evaluator, genomes, labels, out, duration=args.duration, fps=args.fps, speed=args.speed, dpi=args.dpi,
        layout=args.layout, colors=generation_colors(len(gens)), title=args.title or f"{cfg.name}: champions",
    )  # fmt: skip
    print(f"wrote {out}")


def cmd_report(args) -> None:
    """All figures for one or more runs."""
    from . import plots
    from .evolve import Run
    from .terrain import Terrain
    from .viz import render_champion_evolution

    runs = [Run.load(p) for p in args.runs]
    out = Path(args.out or (runs[0].path / "figures" if len(runs) == 1 else "figures"))
    for run in runs:
        d = out / run.config.name if len(runs) > 1 else out
        plots.plot_fitness(run.history, d / "fitness.png", title=f"{run.config.name}: distance per generation")
        plots.plot_metric_grid(run.history, d / "metrics.png")
        plots.plot_fitness_heatmap(run.populations["fitness"], d / "fitness_heatmap.png")
        plots.plot_status(run.history, d / "status.png")
        plots.plot_terrain(Terrain.generate(run.config.terrain), d / "terrain.png")
        if args.animations:
            render_champion_evolution(run, d / "champion_evolution.gif")
    plots.plot_champion_gallery(runs, out / "champion_gallery.png")
    if len(runs) > 1:
        groups: dict[str, list] = {}
        for run in runs:
            groups.setdefault(run.config.ga.algorithm, []).append(run)
        for name, members in groups.items():
            suffix = f"_{name}" if len(groups) > 1 else ""
            for metric in args.metrics:
                stat = "champion" if metric == "fitness" else "mean"
                plots.plot_trials(members, metric, out / f"trials_{metric}{suffix}.png", stat=stat)
        plots.plot_group_metrics(groups, out / "group_metrics.png")
        plots.plot_comparison(groups, out / "comparison_best_so_far.png", title="Best distance found so far")
        plots.plot_comparison(groups, out / "comparison_mean.png", key="fitness_mean",
                              ylabel="population mean distance [m]", title="Population mean")  # fmt: skip
    print(f"figures written to {out}")


def cmd_generalize(args) -> None:
    """Score champions on held-out tracks to measure over-fitting to the training tracks."""

    from .evolve import Run, evaluate_held_out
    from .export import select_generations

    rows = []
    for path in args.runs:
        run = Run.load(path)
        cfg = run.config
        if args.device:
            cfg.device = args.device
        gens = select_generations(len(run.champions), args.points)
        genomes = torch.stack([run.champion(g) for g in gens])
        held = evaluate_held_out(cfg, genomes, n_tracks=args.tracks, seed_offset=args.seed_offset).cpu().numpy()
        for k, g in enumerate(gens):
            rows.append({"run": cfg.name, "train_tracks": cfg.terrain.tracks, "generation": g,
                         "train_fitness": float(run.history["fitness_best"][g - 1]),
                         "held_out_mean": float(held[:, k].mean()), "held_out_std": float(held[:, k].std()),
                         "held_out_min": float(held[:, k].min())})  # fmt: skip
            print(f"{cfg.name:24s} gen {g:4d}  train {rows[-1]['train_fitness']:7.1f} m   "
                  f"held-out {rows[-1]['held_out_mean']:7.1f} ± {rows[-1]['held_out_std']:5.1f} m")  # fmt: skip
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    from .plots import plot_generalization

    plot_generalization(rows, out.with_suffix(".png"))
    print(f"wrote {out} and {out.with_suffix('.png')}")


def cmd_export_web(args) -> None:
    from .export import export_run, write_index

    out = Path(args.out)
    for run in args.runs:
        name = Path(run).name
        path = export_run(run, out / f"{name}.json", n_champions=args.champions, fps=args.fps)
        print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")
    write_index(out)


def cmd_benchmark(args) -> None:
    from .benchmark import run_benchmark

    rows = run_benchmark(args.devices, args.sizes, steps=args.steps, compile_modes=args.compile_modes)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rows, indent=1))
        from .plots import plot_benchmark

        plot_benchmark(rows, Path(args.out).with_suffix(".png"))


def cmd_info(args) -> None:
    from .device import describe, resolve_device

    print(f"genetic-bike  torch {torch.__version__}  python {sys.version.split()[0]}")
    print(f"auto device : {describe(resolve_device('auto'))}")
    print(f"CUDA        : {torch.cuda.is_available()} ({torch.cuda.device_count()} device(s))")
    mps = getattr(torch.backends, "mps", None)
    print(f"MPS         : {bool(mps and mps.is_available())}")
    print(f"CPU threads : {torch.get_num_threads()}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="genetic-bike", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("evolve", help="run evolution")
    p.add_argument("--config", help="YAML config file")
    p.add_argument("--set", nargs="*", metavar="KEY=VALUE", help="override config values, e.g. ga.population=512")
    p.add_argument("--name")
    p.add_argument("--device", help="auto | cpu | cuda | cuda:N | mps")
    p.add_argument("--generations", type=int)
    p.add_argument("--population", type=int)
    p.add_argument("--algorithm", choices=["ga", "random"])
    p.add_argument("--output-dir", dest="output_dir")
    p.add_argument("--seeds", type=int, nargs="*", help="run once per seed (trials)")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None,
                   help="torch.compile the physics step (default: on, unless a --config says otherwise)")  # fmt: skip
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(func=cmd_evolve)

    p = sub.add_parser("replay", help="animate champions of chosen generations racing on the same track")
    p.add_argument("run")
    p.add_argument("--generations", type=int, nargs="*", help="1-based; negative counts from the end (default: 1 -1)")
    p.add_argument("--out")
    p.add_argument("--duration", type=float, default=30.0)
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--speed", type=float, default=1.0, help="playback speed relative to real time")
    p.add_argument("--dpi", type=int, default=100, help="resolution (the figure is 8 x 4.5 inches)")
    p.add_argument("--layout", choices=["ghosts", "lanes"], default="ghosts",
                   help="all bikes in one view, or one lane per bike")  # fmt: skip
    p.add_argument("--device")
    p.add_argument("--title")
    p.set_defaults(func=cmd_replay)

    p = sub.add_parser("report", help="figures for one run, or comparisons between several")
    p.add_argument("runs", nargs="+")
    p.add_argument("--out")
    p.add_argument("--metrics", nargs="*", default=["fitness", "speed", "total_mass", "radius_max", "torque_total"])
    p.add_argument("--animations", action="store_true", help="also render the champion-evolution GIF")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("generalize", help="evaluate champions on held-out tracks")
    p.add_argument("runs", nargs="+")
    p.add_argument("--tracks", type=int, default=16)
    p.add_argument("--seed-offset", type=int, default=1000)
    p.add_argument("--points", type=int, default=10, help="number of generations to evaluate")
    p.add_argument("--device")
    p.add_argument("--out", default="figures/generalization.json")
    p.set_defaults(func=cmd_generalize)

    p = sub.add_parser("export-web", help="export runs as JSON for the web player")
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", default="docs/player/data")
    p.add_argument("--champions", type=int, default=12)
    p.add_argument("--fps", type=int, default=25)
    p.set_defaults(func=cmd_export_web)

    p = sub.add_parser("benchmark", help="measure simulation throughput")
    p.add_argument("--devices", nargs="*", default=["cpu"])
    p.add_argument("--sizes", type=int, nargs="*", default=[1, 16, 64, 256, 1024, 4096])
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--compile-modes", nargs="*", default=["eager", "compiled"], choices=["eager", "compiled"])
    p.add_argument("--out", help="write results to this .json (and a .png plot)")
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("info", help="show available devices")
    p.set_defaults(func=cmd_info)
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    t0 = time.perf_counter()
    args.func(args)
    if args.command not in ("info",):
        print(f"done in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
