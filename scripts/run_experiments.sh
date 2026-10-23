#!/usr/bin/env bash
# Reproduces every experiment shown in the report and the documentation.
#
#   scripts/run_experiments.sh            # all experiments, JOBS runs in parallel
#   JOBS=2 DEVICE=cuda scripts/run_experiments.sh
#
# Each run uses roughly one CPU core (the batched kernels are small), so on a
# multi-core machine several runs can share the CPU efficiently.
set -euo pipefail
cd "$(dirname "$0")/.."

JOBS="${JOBS:-4}"
DEVICE="${DEVICE:-auto}"
OUT="${OUT:-runs}"
SEEDS="${SEEDS:-1 2 3 4 5}"
GB="${GB:-genetic-bike}"
mkdir -p "$OUT" figures

jobs=()
# 1) GA vs random search, several seeds (trials)
for s in $SEEDS; do
  jobs+=("evolve --config configs/trials.yaml --name ga_seed$s --set seed=$s --device $DEVICE --output-dir $OUT --quiet")
  jobs+=("evolve --config configs/trials.yaml --name random_seed$s --set seed=$s ga.algorithm=random --device $DEVICE --output-dir $OUT --quiet")
done
# 2) over-fitting ablation: a single training track instead of four
for s in 1 2 3; do
  jobs+=("evolve --config configs/trials.yaml --name onetrack_seed$s --set seed=$s terrain.tracks=1 --device $DEVICE --output-dir $OUT --quiet")
done
# 3) selection-pressure / mutation ablations (one seed each)
jobs+=("evolve --config configs/trials.yaml --name ablation_tournament2 --set seed=1 ga.tournament_size=2 --device $DEVICE --output-dir $OUT --quiet")
jobs+=("evolve --config configs/trials.yaml --name ablation_tournament6 --set seed=1 ga.tournament_size=6 --device $DEVICE --output-dir $OUT --quiet")
jobs+=("evolve --config configs/trials.yaml --name ablation_mutation_low --set seed=1 ga.mutation_prob=0.02 --device $DEVICE --output-dir $OUT --quiet")
jobs+=("evolve --config configs/trials.yaml --name ablation_mutation_high --set seed=1 ga.mutation_prob=0.25 --device $DEVICE --output-dir $OUT --quiet")
jobs+=("evolve --config configs/trials.yaml --name ablation_no_elitism --set seed=1 ga.elites=0 --device $DEVICE --output-dir $OUT --quiet")

printf '%s\n' "${jobs[@]}" | xargs -P "$JOBS" -I{} sh -c "$GB {} > /dev/null 2>&1 && echo 'done: {}' || echo 'FAILED: {}'"

# figures
$GB report $OUT/ga_seed* $OUT/random_seed* --out figures/trials
$GB generalize $OUT/ga_seed1 $OUT/ga_seed2 $OUT/ga_seed3 $OUT/onetrack_seed1 $OUT/onetrack_seed2 $OUT/onetrack_seed3 --points 7 --out figures/generalization.json
$GB report $OUT/showcase --animations --out figures/showcase 2>/dev/null || true
echo "all experiments finished"
