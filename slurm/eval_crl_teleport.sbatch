#!/bin/bash
# Evaluate saved CRL checkpoints on antmaze-teleport without training them, by default on the official tasks plus
# the shortcut tasks (task_set 'all'), where only an expert that knows the teleport destination would dive.
#
# Every run directory matched by RUNS is evaluated at each step in EPOCHS that it has a checkpoint for (missing ones
# are skipped); the runs go side by side on one GPU. Results per run: impls/exp/OGBench/<PREFIX>-<group>/<run>/eval.csv,
# where <group> is the evaluated run's group (e.g. eval-all-crl-teleport-peek0.75), one row per checkpoint step, with
# <task>_success and the per-task teleport statistics; the seed matches and flags.json names the evaluated run.
#
# Submit from the repository root, passing settings with --export (on Snellius, variables set in front of sbatch do
# not reach the job):
#   mkdir -p logs && sbatch slurm/eval_crl_teleport.sbatch
#   sbatch --export=ALL,RUNS='exp/OGBench/crl-teleport-peek0.75/sd000_*',EPOCHS="600000 1000000" slurm/eval_crl_teleport.sbatch
#
# Settings:
#   RUNS       run directories (globs, relative to impls/), space-separated
#              (default: every seed of crl-teleport-normal and crl-teleport-peek0.75)
#   EPOCHS     checkpoint steps (default "100000 200000 300000 400000 500000 600000", as in the comparison figure)
#   TASK_SET   official, shortcut or all (default all)
#   EPISODES   episodes per task and checkpoint (default 50)
#   PREFIX     output run group prefix (default eval-$TASK_SET)
# The agent settings must match training (CRL, alpha 0.1, as in train_crl_teleport*.sbatch).
#SBATCH --job-name=ogbench-crl-teleport-eval
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

module load 2024
module load Python/3.12.3-GCCcore-13.3.0

OGBENCH_DIR="${OGBENCH_DIR:-$HOME/ogbench}"
cd "$OGBENCH_DIR"
mkdir -p logs
source "${OGBENCH_VENV:-$OGBENCH_DIR/.venv}/bin/activate"

unset JAX_PLATFORMS
export MUJOCO_GL=egl
export PYTHONUNBUFFERED=1
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_BASE_URL="${WANDB_BASE_URL:-https://api.forge.coreweave.com}"
source "$OGBENCH_DIR/slurm/wandb_login.sh"  # Fails the job early if WANDB_MODE=online and no key works.
# Several evaluations share the GPU; each takes memory as it needs it instead of a fixed share.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# wandb writes into tempfile.mkdtemp(); keep it on disk so offline runs survive the job.
export TMPDIR="$OGBENCH_DIR/impls/exp/tmp/${SLURM_JOB_ID:-local}"
mkdir -p "$TMPDIR"

python -c "import jax; print(jax.devices()); assert any(d.platform == 'gpu' for d in jax.devices()), 'GPU not detected'"
python -c "import ogbench, os; assert os.path.realpath(ogbench.__file__).startswith(os.path.realpath('$OGBENCH_DIR')), 'ogbench is not the editable install of this repo'"

RUNS="${RUNS:-exp/OGBench/crl-teleport-normal/sd* exp/OGBench/crl-teleport-peek0.75/sd*}"
EPOCHS="${EPOCHS:-100000 200000 300000 400000 500000 600000}"
TASK_SET="${TASK_SET:-all}"
EPISODES="${EPISODES:-50}"
PREFIX="${PREFIX:-eval-$TASK_SET}"
echo "CRL teleport evaluation, task set $TASK_SET, steps $EPOCHS, commit $(git rev-parse --short HEAD) on $(hostname)"

cd impls
# The agent is built from a dataset batch (shapes only), so the original dataset serves every run.
python -c "import ogbench; ogbench.download_datasets(['antmaze-teleport-navigate-v0'])"

shopt -s nullglob
pids=()
for pattern in $RUNS; do
  for run in $pattern; do
    [[ -d "$run" ]] || continue
    epochs=()
    for epoch in $EPOCHS; do
      if [[ -f "$run/params_${epoch}.pkl" ]]; then
        epochs+=("$epoch")
      else
        echo "$run: no params_${epoch}.pkl, skipping that step."
      fi
    done
    if [[ ${#epochs[@]} -eq 0 ]]; then
      echo "$run: none of the checkpoints exist, skipping the run."
      continue
    fi
    name="$(basename "$run")"
    seed="${name#sd}"
    seed="$((10#${seed%%_*}))"
    group="$(basename "$(dirname "$run")")"
    echo "Evaluating $run (seed $seed) at steps ${epochs[*]}."
    python main.py \
      --env_name=antmaze-teleport-navigate-v0 \
      --agent=agents/crl.py \
      --agent.alpha=0.1 \
      --restore_path="$run" \
      --eval_epochs="$(IFS=,; echo "${epochs[*]}")" \
      --train_steps=0 \
      --eval_task_set="$TASK_SET" \
      --eval_episodes="$EPISODES" \
      --video_episodes=0 \
      --run_group="$PREFIX-$group" \
      --seed="$seed" \
      > "../logs/${SLURM_JOB_NAME:-crl-eval}-${SLURM_JOB_ID:-local}-${group}-${name}.log" 2>&1 &
    pids+=("$!")
    sleep 5  # The run directory name has one-second resolution.
  done
done
if [[ ${#pids[@]} -eq 0 ]]; then
  echo "No run directory matched RUNS='$RUNS' (relative to $OGBENCH_DIR/impls)."
  exit 1
fi
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
echo "Evaluations finished (status $status). Results: $OGBENCH_DIR/impls/exp/OGBench/$PREFIX-*/*/eval.csv" \
  "(flags.json in each names the evaluated run)."
exit "$status"
