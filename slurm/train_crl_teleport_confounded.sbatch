#!/bin/bash
# CRL on a confounded antmaze-teleport-navigate dataset (peeking expert).
#
# The data-collecting expert sees the pre-drawn teleport destination with probability PEEK_PROB (per goal) and
# enters a black hole only when that landing shortens its route; otherwise it behaves like the original expert.
# The destination is never stored in the dataset, and evaluation uses the original antmaze-teleport-v0, where the
# destination is random and hidden. PEEK_PROB=0 would reproduce the original expert.
#
# Step 1 generates the dataset once per PEEK_PROB (about 1.1M environment steps; skipped if it exists).
# Step 2 trains CRL on it, with the seeds in SEEDS side by side on one GPU (default: 4 seeds).
#
# Submit from the repository root:
#   mkdir -p logs && sbatch slurm/train_crl_teleport_confounded.sbatch
#   sbatch --export=ALL,PEEK_PROB=0.9,SEEDS="0 1 2 3" slurm/train_crl_teleport_confounded.sbatch
# Pass settings with --export: on Snellius, variables set in front of sbatch do not reach the job.
#
# One-time setup: see slurm/train_crl_teleport.sbatch.
#SBATCH --job-name=ogbench-crl-teleport-confounded
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --time=16:00:00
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
# wandb writes into tempfile.mkdtemp(); keep it on disk so offline runs survive the job.
export TMPDIR="$OGBENCH_DIR/impls/exp/tmp/${SLURM_JOB_ID:-local}"
mkdir -p "$TMPDIR"

python -c "import jax; print(jax.devices()); assert any(d.platform == 'gpu' for d in jax.devices()), 'GPU not detected'"
python -c "import ogbench, os; assert os.path.realpath(ogbench.__file__).startswith(os.path.realpath('$OGBENCH_DIR')), 'ogbench is not the editable install of this repo'"

PEEK_PROB="${PEEK_PROB:-0.75}"
GEN_SEED="${GEN_SEED:-0}"
SEEDS="${SEEDS:-0 1 2 3}"
DATA_DIR="${DATA_DIR:-$OGBENCH_DIR/data_confounded/peek${PEEK_PROB}_gen${GEN_SEED}}"
RUN_GROUP="crl-teleport-peek${PEEK_PROB}"
echo "CRL confounded teleport, peek_prob=$PEEK_PROB, data seed $GEN_SEED, seeds: $SEEDS," \
  "commit $(git rev-parse --short HEAD) on $(hostname)"

# ---- Step 1: generate the confounded dataset (once per PEEK_PROB and GEN_SEED) ----
mkdir -p "$DATA_DIR"
# Lock across nodes: mkdir is atomic on the shared file system (flock is not honoured across GPFS nodes). The lock
# records its job; a lock whose job is no longer in the queue is stale and is taken over.
LOCK="$DATA_DIR/.generating"
until mkdir "$LOCK" 2>/dev/null; do
  owner="$(cat "$LOCK/job" 2>/dev/null || true)"
  if [[ -n "$owner" ]] && ! squeue -h -j "$owner" 2>/dev/null | grep -q .; then
    echo "Removing stale generation lock of job $owner."
    rm -rf "$LOCK"
    continue
  fi
  echo "Job ${owner:-?} is generating this dataset; waiting."
  sleep 60
done
echo "${SLURM_JOB_ID:-local}" >"$LOCK/job"
trap 'rm -rf "$LOCK"' EXIT
(
  if [[ -f "$DATA_DIR/antmaze-teleport-navigate-v0-val.npz" ]]; then
    echo "Dataset exists in $DATA_DIR, skipping generation."
  else
    cd data_gen_scripts
    if [[ ! -d experts/ant ]]; then
      # Expert walker policies released with OGBench (see README, "Reproducing datasets").
      wget -q https://rail.eecs.berkeley.edu/datasets/ogbench/experts.tar.gz
      tar xf experts.tar.gz && rm experts.tar.gz
    fi
    # Same settings as the released dataset (data_gen_scripts/commands.sh), plus the peeking expert.
    PYTHONPATH="../impls${PYTHONPATH:+:$PYTHONPATH}" python generate_locomaze.py \
      --env_name=antmaze-teleport-v0 \
      --save_path="$DATA_DIR/antmaze-teleport-navigate-v0.npz" \
      --dataset_type=navigate \
      --num_episodes=1000 \
      --max_episode_steps=1001 \
      --restore_path=experts/ant \
      --restore_epoch=400000 \
      --peek_prob="$PEEK_PROB" \
      --seed="$GEN_SEED"
  fi
)
rm -rf "$LOCK"
trap - EXIT

# ---- Step 2: train CRL on it; evaluation uses the original environment ----
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.2  # Each run shares the GPU with the others.
cd impls
pids=()
for seed in $SEEDS; do
  python main.py \
    --env_name=antmaze-teleport-navigate-v0 \
    --dataset_dir="$DATA_DIR" \
    --agent=agents/crl.py \
    --agent.alpha=0.1 \
    --eval_episodes=50 \
    --save_interval=100000 \
    --run_group="$RUN_GROUP" \
    --seed="$seed" \
    > "../logs/${SLURM_JOB_NAME:-crl}-${SLURM_JOB_ID:-local}-seed${seed}.log" 2>&1 &
  pids+=("$!")
  sleep 5  # The run directory name has one-second resolution.
done
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
echo "Seeds finished (status $status). Checkpoints and CSV logs: $OGBENCH_DIR/impls/exp/OGBench/$RUN_GROUP/"
echo "Hidden confounder record (not seen by the learner): $DATA_DIR/antmaze-teleport-navigate-v0-confounder.npz"
exit "$status"
