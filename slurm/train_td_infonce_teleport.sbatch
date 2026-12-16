#!/bin/bash
# TD InfoNCE (agents/td_infonce.py) against CRL (agents/crl.py) on antmaze-teleport-navigate-v0, both evaluated on the
# 5 official and the 5 shortcut tasks. Every agent in AGENTS runs every seed in SEEDS, all side by side on one GPU, from
# the same commit and with the same evaluation settings. Both use CRL's sizes (d=512, 3x512 layers, batch 1024) and
# its DDPG+BC actor (alpha 0.1), so the comparison isolates the critic objective (Monte Carlo vs temporal-difference
# InfoNCE).
#
# Submit from the repository root, passing settings with --export (on Snellius, variables set in front of sbatch do
# not reach the job):
#   mkdir -p logs && sbatch slurm/train_td_infonce_teleport.sbatch
#   sbatch --export=ALL,AGENTS=td_infonce,SEEDS="4 5 6 7" slurm/train_td_infonce_teleport.sbatch
#   sbatch --export=ALL,TRAIN_STEPS=20000,SEEDS=0,EVAL_INTERVAL=10000,EVAL_EPISODES=5 slurm/train_td_infonce_teleport.sbatch
#
# Settings:
#   AGENTS          agents to run (default "td_infonce crl")
#   SEEDS           training seeds (default "0 1 2 3")
#   DATA            official (default) or confounded (the peeking-expert dataset of train_crl_teleport_confounded.sbatch)
#   PEEK_PROB, GEN_SEED  which confounded dataset (default 0.75, 0)
#   AGENT_ARGS      extra main.py flags for every agent, space-separated, without commas
#   TD_ARGS         extra main.py flags for td_infonce only (e.g. "--agent.logit_agg=mean")
#   TRAIN_STEPS     default 1000000
#   EVAL_TASK_SET   official, shortcut or all (default all)
#   EVAL_INTERVAL   default 100000;  EVAL_EPISODES  default 50
#   MEM_FRACTION    GPU memory share per run (default 0.7 divided by the number of runs). The rest is for what each
#                   process allocates outside its JAX pool (CUDA context, CUDA graphs), about 0.5 GB or more per run.
#
# W&B groups: td-infonce-teleport-<data> and crl-teleport-<data>-<task set>. One-time setup: see
# slurm/train_crl_teleport.sbatch.
#SBATCH --job-name=ogbench-td-infonce-teleport
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

module load 2024
module load Python/3.12.3-GCCcore-13.3.0

OGBENCH_DIR="${OGBENCH_DIR:-$HOME/ogbench}"
cd "$OGBENCH_DIR"
mkdir -p logs
source "${OGBENCH_VENV:-$OGBENCH_DIR/.venv}/bin/activate"

AGENTS="${AGENTS:-td_infonce crl}"
SEEDS="${SEEDS:-0 1 2 3}"
DATA="${DATA:-official}"
PEEK_PROB="${PEEK_PROB:-0.75}"
GEN_SEED="${GEN_SEED:-0}"
TRAIN_STEPS="${TRAIN_STEPS:-1000000}"
EVAL_TASK_SET="${EVAL_TASK_SET:-all}"
EVAL_INTERVAL="${EVAL_INTERVAL:-100000}"
EVAL_EPISODES="${EVAL_EPISODES:-50}"
read -r -a agents <<<"$AGENTS"
read -r -a seeds <<<"$SEEDS"
read -r -a extra_args <<<"${AGENT_ARGS:-}"
read -r -a td_args <<<"${TD_ARGS:-}"
num_runs=$(( ${#agents[@]} * ${#seeds[@]} ))

unset JAX_PLATFORMS
export MUJOCO_GL=egl
export PYTHONUNBUFFERED=1
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_BASE_URL="${WANDB_BASE_URL:-https://api.forge.coreweave.com}"
source "$OGBENCH_DIR/slurm/wandb_login.sh"  # Fails the job early if WANDB_MODE=online and no key works.
# Each run shares the GPU with the others. With 8 runs, pools of 0.9/8 left too little for the driver: XLA's CUDA
# graphs failed to instantiate (RESOURCE_EXHAUSTED in jit_update). So keep 30% outside the pools and turn the graphs
# (command buffers) off, which only costs a little launch overhead.
export XLA_PYTHON_CLIENT_MEM_FRACTION="${MEM_FRACTION:-$(python -c "print(round(0.7 / $num_runs, 3))")}"
export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_enable_command_buffer="
# wandb writes into tempfile.mkdtemp(); keep it on disk so offline runs survive the job.
export TMPDIR="$OGBENCH_DIR/impls/exp/tmp/${SLURM_JOB_ID:-local}"
mkdir -p "$TMPDIR"

python -c "import jax; print(jax.devices()); assert any(d.platform == 'gpu' for d in jax.devices()), 'GPU not detected'"
python -c "import ogbench, os; assert os.path.realpath(ogbench.__file__).startswith(os.path.realpath('$OGBENCH_DIR')), 'ogbench is not the editable install of this repo'"

case "$DATA" in
  official)
    DATA_DIR="${DATA_DIR:-$HOME/.ogbench/data}"
    # Fetch the dataset once before the runs start, so they do not download it in parallel.
    python -c "import ogbench; ogbench.download_datasets(['antmaze-teleport-navigate-v0'], dataset_dir='$DATA_DIR')"
    DATA_TAG=normal
    ;;
  confounded)
    DATA_DIR="${DATA_DIR:-$OGBENCH_DIR/data_confounded/peek${PEEK_PROB}_gen${GEN_SEED}}"
    if [[ ! -f "$DATA_DIR/antmaze-teleport-navigate-v0-val.npz" ]]; then
      echo "No confounded dataset in $DATA_DIR. Generate it first:" \
        "sbatch --export=ALL,PEEK_PROB=$PEEK_PROB,GEN_SEED=$GEN_SEED slurm/train_crl_teleport_confounded.sbatch" >&2
      exit 1
    fi
    DATA_TAG="peek${PEEK_PROB}"
    ;;
  *)
    echo "DATA must be official or confounded, not $DATA." >&2
    exit 1
    ;;
esac

echo "Agents: $AGENTS, seeds: $SEEDS, data $DATA ($DATA_DIR), eval tasks $EVAL_TASK_SET, $num_runs runs at GPU" \
  "memory fraction $XLA_PYTHON_CLIENT_MEM_FRACTION, commit $(git rev-parse --short HEAD) on $(hostname)"

cd impls
pids=()
groups=()
for agent in "${agents[@]}"; do
  case "$agent" in
    td_infonce) run_group="td-infonce-teleport-$DATA_TAG"; agent_args=(${td_args[@]+"${td_args[@]}"}) ;;
    crl) run_group="crl-teleport-$DATA_TAG-$EVAL_TASK_SET"; agent_args=() ;;
    *)
      echo "AGENTS may contain td_infonce and crl, not $agent." >&2
      exit 1
      ;;
  esac
  groups+=("$run_group")
  for seed in "${seeds[@]}"; do
    python main.py \
      --env_name=antmaze-teleport-navigate-v0 \
      --dataset_dir="$DATA_DIR" \
      --agent="agents/$agent.py" \
      --agent.alpha=0.1 \
      ${extra_args[@]+"${extra_args[@]}"} \
      ${agent_args[@]+"${agent_args[@]}"} \
      --train_steps="$TRAIN_STEPS" \
      --eval_interval="$EVAL_INTERVAL" \
      --eval_episodes="$EVAL_EPISODES" \
      --eval_task_set="$EVAL_TASK_SET" \
      --save_interval=100000 \
      --run_group="$run_group" \
      --seed="$seed" \
      > "../logs/${SLURM_JOB_NAME:-tdi}-${SLURM_JOB_ID:-local}-$agent-seed${seed}.log" 2>&1 &
    pids+=("$!")
    sleep 5  # The run directory name has one-second resolution.
  done
done
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
echo "Runs finished (status $status). Checkpoints and CSV logs:"
for run_group in "${groups[@]}"; do
  echo "  $OGBENCH_DIR/impls/exp/OGBench/$run_group/"
done
exit "$status"
