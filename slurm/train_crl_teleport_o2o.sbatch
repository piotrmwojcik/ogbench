#!/bin/bash
# Offline-to-online CRL on antmaze-teleport-navigate-v0: fine-tune saved offline agents with online data.
#
# Each seed restores an offline checkpoint, keeps the offline dataset it was trained on, and continues training on a
# mix of offline data and its own online episodes, collected in the original antmaze-teleport-v0 (the landing is
# random and hidden, so the agent's own dives are unconfounded). Without RESTORE it trains online from scratch.
#
# Submit from the repository root, passing settings with --export (on Snellius, variables set in front of sbatch do
# not reach the job):
#   # From the confounded offline run (its dataset is in DATA_DIR):
#   sbatch --export=ALL,RESTORE='exp/OGBench/crl-teleport-peek0.75/sd000_s_30142228*',DATA_DIR=$HOME/ogbench/data_confounded/peek0.75_gen0,RUN_GROUP=crl-teleport-o2o-peek0.75 slurm/train_crl_teleport_o2o.sbatch
#   # From the normal offline run:
#   sbatch --export=ALL,RESTORE='exp/OGBench/crl-teleport-normal/sd000_s_30142227*',RUN_GROUP=crl-teleport-o2o-normal slurm/train_crl_teleport_o2o.sbatch
#   # Online from scratch, without offline data:
#   sbatch --export=ALL,OFFLINE_DATA=0,RUN_GROUP=crl-teleport-o2o-scratch slurm/train_crl_teleport_o2o.sbatch
#
# Settings:
#   RESTORE        offline run directory (glob, relative to impls/). The text SEED is replaced by the zero-padded
#                  seed, e.g. 'exp/OGBench/crl-teleport-normal/sdSEED_*', to restore each seed's own offline run.
#                  Empty: no restore (online from scratch).
#   RESTORE_EPOCH  checkpoint step (default 1000000)
#   DATA_DIR       offline dataset directory (default ~/.ogbench/data, the original dataset)
#   OFFLINE_DATA   1 (default): batches mix offline and online data; 0: online data only
#   ONLINE_RATIO   fraction of each batch from online data (default: in proportion to the data, uniform over all)
#   ONLINE_STEPS   online environment steps (default 1000000)
#   ONLINE_GOALS   random (default, as in the datasets) or tasks (the 5 evaluation tasks)
#   SEEDS          online seeds, side by side on one GPU (default "0 1 2 3")
#   RUN_GROUP      run group (default crl-teleport-o2o)
#
# Logs per run (impls/exp/OGBench/<RUN_GROUP>/<run>/): train_online.csv, online_episodes.csv (one row per episode,
# with its teleports), eval_online.csv (success, dive rates and landings per task), and checkpoints.
#SBATCH --job-name=ogbench-crl-teleport-o2o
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
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.2  # Each run shares the GPU with the others.
# wandb writes into tempfile.mkdtemp(); keep it on disk so offline runs survive the job.
export TMPDIR="$OGBENCH_DIR/impls/exp/tmp/${SLURM_JOB_ID:-local}"
mkdir -p "$TMPDIR"

python -c "import jax; print(jax.devices()); assert any(d.platform == 'gpu' for d in jax.devices()), 'GPU not detected'"
python -c "import ogbench, os; assert os.path.realpath(ogbench.__file__).startswith(os.path.realpath('$OGBENCH_DIR')), 'ogbench is not the editable install of this repo'"

RESTORE="${RESTORE:-}"
RESTORE_EPOCH="${RESTORE_EPOCH:-1000000}"
DATA_DIR="${DATA_DIR:-$HOME/.ogbench/data}"
OFFLINE_DATA="${OFFLINE_DATA:-1}"
ONLINE_RATIO="${ONLINE_RATIO:-}"
ONLINE_STEPS="${ONLINE_STEPS:-1000000}"
ONLINE_GOALS="${ONLINE_GOALS:-random}"
SEEDS="${SEEDS:-0 1 2 3}"
RUN_GROUP="${RUN_GROUP:-crl-teleport-o2o}"
echo "CRL offline-to-online teleport: restore '${RESTORE:-none}' @ $RESTORE_EPOCH, data $DATA_DIR," \
  "offline data $OFFLINE_DATA, online ratio ${ONLINE_RATIO:-proportional}, $ONLINE_STEPS online steps," \
  "goals $ONLINE_GOALS, seeds: $SEEDS, commit $(git rev-parse --short HEAD) on $(hostname)"

cd impls
if [[ "$DATA_DIR" == "$HOME/.ogbench/data" ]]; then
  # Fetch the dataset once before the seeds start, so they do not download it in parallel.
  python -c "import ogbench; ogbench.download_datasets(['antmaze-teleport-navigate-v0'])"
fi

pids=()
for seed in $SEEDS; do
  args=(
    --env_name=antmaze-teleport-navigate-v0
    --dataset_dir="$DATA_DIR"
    --agent=agents/crl.py
    --agent.alpha=0.1
    --train_steps=0
    --online_steps="$ONLINE_STEPS"
    --online_offline_data="$OFFLINE_DATA"
    --online_goals="$ONLINE_GOALS"
    --eval_episodes=50
    --eval_interval=100000
    --save_interval=250000
    --run_group="$RUN_GROUP"
    --seed="$seed"
  )
  if [[ -n "$RESTORE" ]]; then
    restore="${RESTORE//SEED/$(printf '%03d' "$seed")}"
    matches=($restore)
    if [[ ${#matches[@]} -ne 1 || ! -f "${matches[0]}/params_${RESTORE_EPOCH}.pkl" ]]; then
      echo "Seed $seed: expected one run directory with params_${RESTORE_EPOCH}.pkl for '$restore', found: ${matches[*]}"
      exit 1
    fi
    args+=(--restore_path="${matches[0]}" --restore_epoch="$RESTORE_EPOCH")
  fi
  [[ -n "$ONLINE_RATIO" ]] && args+=(--online_ratio="$ONLINE_RATIO")
  python main.py "${args[@]}" > "../logs/${SLURM_JOB_NAME:-crl}-${SLURM_JOB_ID:-local}-seed${seed}.log" 2>&1 &
  pids+=("$!")
  sleep 5  # The run directory name has one-second resolution.
done
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
echo "Seeds finished (status $status). Logs and checkpoints: $OGBENCH_DIR/impls/exp/OGBench/$RUN_GROUP/"
exit "$status"
