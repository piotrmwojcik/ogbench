#!/bin/bash
# CRL on the original antmaze-teleport-navigate-v0 (baseline for the confounded version).
# Runs the seeds in SEEDS side by side on one GPU (default: 4 seeds).
#
# Submit from the repository root:
#   mkdir -p logs && sbatch slurm/train_crl_teleport.sbatch
#   sbatch --export=ALL,SEEDS="4 5 6 7" slurm/train_crl_teleport.sbatch
# Pass settings (SEEDS, OGBENCH_DIR, OGBENCH_VENV, WANDB_MODE, WANDB_API_KEY_FILE) with --export: on Snellius,
# variables set in front of sbatch do not reach the job. W&B login: see slurm/wandb_login.sh.
#
# One-time setup on the cluster (the editable install matters: impls/requirements.txt would install the PyPI
# ogbench, which lacks this fork's changes):
#   module load 2024 Python/3.12.3-GCCcore-13.3.0
#   python -m venv .venv && source .venv/bin/activate
#   pip install -e . && pip install "jax[cuda12]" flax distrax ml_collections matplotlib moviepy wandb
#SBATCH --job-name=ogbench-crl-teleport
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --time=12:00:00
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
# Each run shares the GPU with the others.
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.2
# wandb writes into tempfile.mkdtemp(); keep it on disk so offline runs survive the job.
export TMPDIR="$OGBENCH_DIR/impls/exp/tmp/${SLURM_JOB_ID:-local}"
mkdir -p "$TMPDIR"

python -c "import jax; print(jax.devices()); assert any(d.platform == 'gpu' for d in jax.devices()), 'GPU not detected'"
python -c "import ogbench, os; assert os.path.realpath(ogbench.__file__).startswith(os.path.realpath('$OGBENCH_DIR')), 'ogbench is not the editable install of this repo'"

SEEDS="${SEEDS:-0 1 2 3}"
echo "CRL antmaze-teleport-navigate-v0, seeds: $SEEDS, commit $(git rev-parse --short HEAD) on $(hostname)"

cd impls
# Fetch the dataset once before the seeds start, so they do not download it in parallel.
python -c "import ogbench; ogbench.download_datasets(['antmaze-teleport-navigate-v0'])"

pids=()
for seed in $SEEDS; do
  python main.py \
    --env_name=antmaze-teleport-navigate-v0 \
    --agent=agents/crl.py \
    --agent.alpha=0.1 \
    --eval_episodes=50 \
    --save_interval=100000 \
    --run_group=crl-teleport-normal \
    --seed="$seed" \
    > "../logs/${SLURM_JOB_NAME:-crl}-${SLURM_JOB_ID:-local}-seed${seed}.log" 2>&1 &
  pids+=("$!")
  sleep 5  # The run directory name has one-second resolution.
done
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
echo "Seeds finished (status $status). Checkpoints and CSV logs: $OGBENCH_DIR/impls/exp/OGBench/crl-teleport-normal/"
exit "$status"
