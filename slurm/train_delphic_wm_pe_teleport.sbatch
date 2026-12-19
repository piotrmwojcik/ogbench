#!/bin/bash
# Stage 1 of Delphic ORL on antmaze-teleport-navigate (agents/delphic_wm_pe.py): policy evaluation, no RL. First only
# CRL's contrastive critic is trained for PE_STEPS steps (a Monte Carlo estimate of the behavior policy's occupancy,
# the counterpart of the source's pre-fitted Q of the behavior policy); then it is frozen and NUM_WORLDS Delphic world
# models are fitted against it until TRAIN_STEPS. No actor is trained and nothing is evaluated in the environment.
# Logs delphic uncertainty (prior z, no ratio: there is no policy) on a fixed evaluation set every DELPHIC_INTERVAL
# updates (delphic.csv, wandb delphic_prior/, epistemic/, observational/, world*/, wm/*, critic/*) and heatmaps of it
# over the maze every HEATMAP_INTERVAL updates (heatmaps/*.png, wandb delphic/heatmap). training/phase is 1 while the
# critic trains and 2 while the world models do. Runs the seeds in SEEDS side by side on one GPU.
#
# DATA=confounded (default) trains on the peeking-expert dataset that slurm/train_crl_teleport_confounded.sbatch
# generated (data_confounded/peek${PEEK_PROB}_gen${GEN_SEED}); run that job first if it does not exist. DATA=official
# trains on the official dataset, as a control in which the expert never peeks.
#
# Submit from the repository root, passing settings with --export (on Snellius, variables set in front of sbatch do
# not reach the job):
#   mkdir -p logs && sbatch slurm/train_delphic_wm_pe_teleport.sbatch
#   sbatch --export=ALL,DATA=official slurm/train_delphic_wm_pe_teleport.sbatch
#   sbatch --export=ALL,SEEDS="0 1",NUM_WORLDS=5 slurm/train_delphic_wm_pe_teleport.sbatch
#
# Settings:
#   DATA              confounded (default) or official
#   PEEK_PROB, GEN_SEED  which confounded dataset (default 0.75, 0)
#   SEEDS             training seeds (default "0 1 2 3")
#   PE_STEPS          critic (policy evaluation) steps before the world models (default 500000)
#   NUM_WORLDS        world models W (default 10)
#   WINDOW_LEN        steps per world-model window (default 20, as the released code)
#   AGENT_ARGS        extra main.py flags, space-separated, without commas (e.g. "--agent.wm_kl_weight=0.1")
#   TRAIN_STEPS       critic plus world-model steps (default 1000000)
#   EVAL_TASK_SET     task set of the heatmap goals: official, shortcut or all (default all)
#   DELPHIC_INTERVAL  default 1000
#   HEATMAP_INTERVAL  default 50000 (0: no heatmaps); goals of their fixed-goal rows: HEATMAP_GOALS (task2,shortcut3)
#   MEM_FRACTION      GPU memory share per seed (default 0.7 divided by the number of seeds; the rest is for the
#                     driver, see slurm/train_td_infonce_teleport.sbatch)
#
# One-time setup: see slurm/train_crl_teleport.sbatch.
#SBATCH --job-name=ogbench-delphic-wm-pe-teleport
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --time=36:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

module load 2024
module load Python/3.12.3-GCCcore-13.3.0

OGBENCH_DIR="${OGBENCH_DIR:-$HOME/ogbench}"
cd "$OGBENCH_DIR"
mkdir -p logs
source "${OGBENCH_VENV:-$OGBENCH_DIR/.venv}/bin/activate"

DATA="${DATA:-confounded}"
PEEK_PROB="${PEEK_PROB:-0.75}"
GEN_SEED="${GEN_SEED:-0}"
SEEDS="${SEEDS:-0 1 2 3}"
PE_STEPS="${PE_STEPS:-500000}"
NUM_WORLDS="${NUM_WORLDS:-10}"
WINDOW_LEN="${WINDOW_LEN:-20}"
TRAIN_STEPS="${TRAIN_STEPS:-1000000}"
EVAL_TASK_SET="${EVAL_TASK_SET:-all}"
DELPHIC_INTERVAL="${DELPHIC_INTERVAL:-1000}"
HEATMAP_INTERVAL="${HEATMAP_INTERVAL:-50000}"
HEATMAP_GOALS="${HEATMAP_GOALS:-task2,shortcut3}"
read -r -a extra_args <<<"${AGENT_ARGS:-}"
read -r -a seeds <<<"$SEEDS"

unset JAX_PLATFORMS
export MUJOCO_GL=egl
export PYTHONUNBUFFERED=1
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_BASE_URL="${WANDB_BASE_URL:-https://api.forge.coreweave.com}"
source "$OGBENCH_DIR/slurm/wandb_login.sh"  # Fails the job early if WANDB_MODE=online and no key works.
# Each run shares the GPU with the others; keep 30% outside the pools for the driver and turn XLA's CUDA graphs
# (command buffers) off, as in slurm/train_td_infonce_teleport.sbatch.
export XLA_PYTHON_CLIENT_MEM_FRACTION="${MEM_FRACTION:-$(python -c "print(round(0.7 / ${#seeds[@]}, 3))")}"
export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_enable_command_buffer="
# wandb writes into tempfile.mkdtemp(); keep it on disk so offline runs survive the job.
export TMPDIR="$OGBENCH_DIR/impls/exp/tmp/${SLURM_JOB_ID:-local}"
mkdir -p "$TMPDIR"

python -c "import jax; print(jax.devices()); assert any(d.platform == 'gpu' for d in jax.devices()), 'GPU not detected'"
python -c "import ogbench, os; assert os.path.realpath(ogbench.__file__).startswith(os.path.realpath('$OGBENCH_DIR')), 'ogbench is not the editable install of this repo'"

case "$DATA" in
  confounded)
    DATA_DIR="${DATA_DIR:-$OGBENCH_DIR/data_confounded/peek${PEEK_PROB}_gen${GEN_SEED}}"
    if [[ ! -f "$DATA_DIR/antmaze-teleport-navigate-v0-val.npz" ]]; then
      echo "No confounded dataset in $DATA_DIR. Generate it first:" \
        "sbatch --export=ALL,PEEK_PROB=$PEEK_PROB,GEN_SEED=$GEN_SEED slurm/train_crl_teleport_confounded.sbatch" >&2
      exit 1
    fi
    RUN_GROUP="delphic-wm-pe-peek${PEEK_PROB}"
    ;;
  official)
    DATA_DIR="${DATA_DIR:-$HOME/.ogbench/data}"
    python -c "import ogbench; ogbench.download_datasets(['antmaze-teleport-navigate-v0'], dataset_dir='$DATA_DIR')"
    RUN_GROUP="delphic-wm-pe-normal"
    ;;
  *)
    echo "DATA must be confounded or official, not $DATA." >&2
    exit 1
    ;;
esac

echo "Delphic world models on policy evaluation, data $DATA ($DATA_DIR), $PE_STEPS critic steps then world models" \
  "until $TRAIN_STEPS, $NUM_WORLDS worlds, window $WINDOW_LEN, seeds: $SEEDS," \
  "memory fraction $XLA_PYTHON_CLIENT_MEM_FRACTION, extra args: ${AGENT_ARGS:-none}," \
  "commit $(git rev-parse --short HEAD) on $(hostname)"

cd impls
pids=()
for seed in "${seeds[@]}"; do
  python main.py \
    --env_name=antmaze-teleport-navigate-v0 \
    --dataset_dir="$DATA_DIR" \
    --agent=agents/delphic_wm_pe.py \
    --agent.pe_steps="$PE_STEPS" \
    --agent.num_worlds="$NUM_WORLDS" \
    --agent.window_len="$WINDOW_LEN" \
    ${extra_args[@]+"${extra_args[@]}"} \
    --train_steps="$TRAIN_STEPS" \
    --eval_task_set="$EVAL_TASK_SET" \
    --delphic_interval="$DELPHIC_INTERVAL" \
    --heatmap_interval="$HEATMAP_INTERVAL" \
    --heatmap_goals="$HEATMAP_GOALS" \
    --save_interval=100000 \
    --run_group="$RUN_GROUP" \
    --seed="$seed" \
    > "../logs/${SLURM_JOB_NAME:-delphic-wm-pe}-${SLURM_JOB_ID:-local}-seed${seed}.log" 2>&1 &
  pids+=("$!")
  sleep 5  # The run directory name has one-second resolution.
done
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
echo "Seeds finished (status $status). Checkpoints (the frozen critic for the next stage), CSV logs and heatmaps/:" \
  "$OGBENCH_DIR/impls/exp/OGBench/$RUN_GROUP/"
exit "$status"
