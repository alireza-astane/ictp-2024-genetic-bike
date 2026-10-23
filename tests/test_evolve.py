"""End-to-end: a tiny evolution run, its files, reloading, replay and the CLI."""

import json

import numpy as np
import pytest

from genetic_bike.cli import main
from genetic_bike.config import RunConfig
from genetic_bike.evolve import Evaluator, Run, evolve


def tiny_config(tmp_path, **ga):
    cfg = RunConfig(name="tiny", output_dir=str(tmp_path)).override(
        [
            "ga.population=12",
            "ga.generations=3",
            "sim.duration=4.0",
            "terrain.tracks=2",
            "terrain.length=60.0",
        ]
    )
    for k, v in ga.items():
        setattr(cfg.ga, k, v)
    return cfg


def test_run_writes_and_reloads(tmp_path):
    run_dir = evolve(tiny_config(tmp_path), progress=False)
    for name in ["config.yaml", "history.csv", "champions.npy", "populations.npz", "summary.json"]:
        assert (run_dir / name).exists()
    run = Run.load(run_dir)
    assert len(run.champions) == 3
    assert run.populations["track_fitness"].shape == (3, 2, 12)
    assert np.all(np.diff(run.history["best_so_far"]) >= 0)
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["tracks"] == 2


def test_fitness_is_mean_over_tracks_and_replay_reproduces_it(tmp_path):
    run = Run.load(evolve(tiny_config(tmp_path), progress=False))
    pops = run.populations
    g = 2
    np.testing.assert_allclose(pops["fitness"][g], pops["track_fitness"][g].mean(0), rtol=1e-5)
    champ = int(np.argmax(pops["fitness"][g]))
    evaluator = Evaluator.from_config(run.config)
    for track in range(2):
        _, result = evaluator.replay(run.champion(g + 1).unsqueeze(0), track=track, record_every=10)
        assert float(result.fitness[0]) == pytest.approx(float(pops["track_fitness"][g, track, champ]), abs=1e-4)


def test_random_search_runs(tmp_path):
    run_dir = evolve(tiny_config(tmp_path, algorithm="random"), progress=False)
    assert Run.load(run_dir).summary["algorithm"] == "random"


def test_cli_evolve_report_export(tmp_path):
    cfg = tiny_config(tmp_path)
    cfg_path = tmp_path / "tiny.yaml"
    cfg.save(cfg_path)
    main(["evolve", "--config", str(cfg_path), "--no-compile", "--quiet", "--seeds", "1", "2"])
    runs = sorted(tmp_path.glob("tiny_seed*"))
    assert len(runs) == 2
    main(["report", *map(str, runs), "--out", str(tmp_path / "fig")])
    assert (tmp_path / "fig" / "comparison_best_so_far.png").exists()
    assert (tmp_path / "fig" / "trials_fitness.png").exists()
    main(["export-web", str(runs[0]), "--out", str(tmp_path / "web"), "--champions", "3"])
    data = json.loads((tmp_path / "web" / f"{runs[0].name}.json").read_text())
    assert data["format"] == 1 and len(data["champions"]) >= 2
    assert json.loads((tmp_path / "web" / "index.json").read_text())["runs"][0]["file"] == f"{runs[0].name}.json"
