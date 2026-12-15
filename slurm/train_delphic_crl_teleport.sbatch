#!/bin/bash
# Delphic CRL (agents/delphic_crl.py) on antmaze-teleport-navigate: CRL with an unconfounded and a confounded possible
# world, logging delphic uncertainty on a fixed evaluation set every DELPHIC_INTERVAL updates (delphic.csv, wandb
# delphic/*, world/*) and heatmaps of it over the maze every HEATMAP_INTERVAL updates (heatmaps/*.png, wandb
# delphic/heatmap). The actor is trained as in CRL. Runs the seeds in SEEDS side by side on one GPU.
#
# DATA=confounded (default) trains on the peeking-expert dataset that slurm/train_crl_teleport_confounded.sbatch
# generated (data_confounded/peek${PEEK_PROB}_gen${GEN_SEED}); run that job first if it does not exist. DATA=official
# trains on the official dataset, as a control in which the expert never peeks.
#
# Submit from the repository root, passing settings with --export (on Snellius, variables set in front of sbatch do
# not reach the job):
#   mkdir -p logs && sbatch slurm/train_delphic_crl_teleport.sbatch
#   sbatch --export=ALL,DATA=official slurm/train_delphic_crl_teleport.sbatch
#   sbatch --export=ALL,PRESET=small,SEEDS="0 1" slurm/train_delphic_crl_teleport.sbatch
#
# Settings:
#   DATA              confounded (default) or official
#   PEEK_PROB, GEN_SEED  which confounded dataset (default 0.75, 0)
#   SEEDS             training seeds (default "0 1 2 3")
#   PRESET            crl (default): CRL's sizes (d=512, 3x512 layers, batch 1024), comparable with the CRL runs;
#                     small: the suggested Delphic defaults (d=64, 2x256 layers, batch 256, K=2 contexts)
#   AGENT_ARGS        extra main.py flags, space-separated, without commas (e.g. "--agent.window_len=64")
#   TRAIN_STEPS       default 1000000
#   EVAL_TASK_SET     official, shortcut or all (default all: the 5 official and 5 shortcut tasks)
#   DELPHIC_INTERVAL  default 1000
#   HEATMAP_INTERVAL  default 50000 (0: no heatmaps); goals of their fixed-goal rows: HEATMAP_GOALS (task2,shortcut3)
#   MEM_FRACTION      GPU memory share per seed (default 0.2)
#
# One-time setup: see slurm/train_crl_teleport.sbatch.
#SBATCH --job-name=ogbench-delphic-crl-teleport
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --time=24:00:00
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
export XLA_PYTHON_CLIENT_MEM_FRACTION="${MEM_FRACTION:-0.2}"  # Each run shares the GPU with the others.
# wandb writes into tempfile.mkdtemp(); keep it on disk so offline runs survive the job.
export TMPDIR="$OGBENCH_DIR/impls/exp/tmp/${SLURM_JOB_ID:-local}"
mkdir -p "$TMPDIR"

python -c "import jax; print(jax.devices()); assert any(d.platform == 'gpu' for d in jax.devices()), 'GPU not detected'"
python -c "import ogbench, os; assert os.path.realpath(ogbench.__file__).startswith(os.path.realpath('$OGBENCH_DIR')), 'ogbench is not the editable install of this repo'"

DATA="${DATA:-confounded}"
PEEK_PROB="${PEEK_PROB:-0.75}"
GEN_SEED="${GEN_SEED:-0}"
SEEDS="${SEEDS:-0 1 2 3}"
PRESET="${PRESET:-crl}"
TRAIN_STEPS="${TRAIN_STEPS:-1000000}"
EVAL_TASK_SET="${EVAL_TASK_SET:-all}"
DELPHIC_INTERVAL="${DELPHIC_INTERVAL:-1000}"
HEATMAP_INTERVAL="${HEATMAP_INTERVAL:-50000}"
HEATMAP_GOALS="${HEATMAP_GOALS:-task2,shortcut3}"
read -r -a extra_args <<<"${AGENT_ARGS:-}"

case "$DATA" in
  confounded)
    DATA_DIR="${DATA_DIR:-$OGBENCH_DIR/data_confounded/peek${PEEK_PROB}_gen${GEN_SEED}}"
    if [[ ! -f "$DATA_DIR/antmaze-teleport-navigate-v0-val.npz" ]]; then
      echo "No confounded dataset in $DATA_DIR. Generate it first:" \
        "sbatch --export=ALL,PEEK_PROB=$PEEK_PROB,GEN_SEED=$GEN_SEED slurm/train_crl_teleport_confounded.sbatch" >&2
      exit 1
    fi
    RUN_GROUP="delphic-crl-peek${PEEK_PROB}"
    ;;
  official)
    DATA_DIR="${DATA_DIR:-$HOME/.ogbench/data}"
    python -c "import ogbench; ogbench.download_datasets(['antmaze-teleport-navigate-v0'], dataset_dir='$DATA_DIR')"
    RUN_GROUP="delphic-crl-normal"
    ;;
  *)
    echo "DATA must be confounded or official, not $DATA." >&2
    exit 1
    ;;
esac

case "$PRESET" in
  crl) preset_args=() ;;
  small)
    preset_args=(
      --agent.latent_dim=64
      --agent.value_hidden_dims="(256,256)"
      --agent.actor_hidden_dims="(256,256)"
      --agent.batch_size=256
      --agent.num_contexts=2
    )
    RUN_GROUP="$RUN_GROUP-small"
    ;;
  *)
    echo "PRESET must be crl or small, not $PRESET." >&2
    exit 1
    ;;
esac

echo "Delphic CRL, data $DATA ($DATA_DIR), preset $PRESET, seeds: $SEEDS, extra args: ${AGENT_ARGS:-none}," \
  "commit $(git rev-parse --short HEAD) on $(hostname)"

cd impls
pids=()
for seed in $SEEDS; do
  python main.py \
    --env_name=antmaze-teleport-navigate-v0 \
    --dataset_dir="$DATA_DIR" \
    --agent=agents/delphic_crl.py \
    --agent.alpha=0.1 \
    ${preset_args[@]+"${preset_args[@]}"} \
    ${extra_args[@]+"${extra_args[@]}"} \
    --train_steps="$TRAIN_STEPS" \
    --eval_episodes=50 \
    --eval_task_set="$EVAL_TASK_SET" \
    --delphic_interval="$DELPHIC_INTERVAL" \
    --heatmap_interval="$HEATMAP_INTERVAL" \
    --heatmap_goals="$HEATMAP_GOALS" \
    --save_interval=100000 \
    --run_group="$RUN_GROUP" \
    --seed="$seed" \
    > "../logs/${SLURM_JOB_NAME:-delphic}-${SLURM_JOB_ID:-local}-seed${seed}.log" 2>&1 &
  pids+=("$!")
  sleep 5  # The run directory name has one-second resolution.
done
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
echo "Seeds finished (status $status). Checkpoints and CSV logs (delphic.csv for the uncertainty):" \
  "$OGBENCH_DIR/impls/exp/OGBench/$RUN_GROUP/"
exit "$status"
