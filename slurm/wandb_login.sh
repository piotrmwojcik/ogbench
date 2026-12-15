# Log in to W&B at the start of a job (sourced by the sbatch scripts after WANDB_MODE and WANDB_BASE_URL are set).
#
# Runs only when WANDB_MODE=online. A missing or rejected key stops the job here, before any dataset generation or
# training, instead of failing in every seed's wandb.init.
#
# The key is taken from, in order:
#   1. WANDB_API_KEY, if passed to the job (sbatch --export=ALL,WANDB_API_KEY=...);
#   2. the file WANDB_API_KEY_FILE (default: ~/.wandb_api_key), holding only the key. Create it once on the cluster:
#        (umask 077; read -rs -p 'W&B API key: ' k; echo "$k" >~/.wandb_api_key)
#   3. credentials already stored on the cluster by an earlier `wandb login --host <WANDB_BASE_URL>` (~/.netrc).
# A key from 1 or 2 is also stored in ~/.netrc by `wandb login`, like a manual login.

if [[ "${WANDB_MODE:-online}" == online ]]; then
  wandb_key_file="${WANDB_API_KEY_FILE:-$HOME/.wandb_api_key}"
  if [[ -z "${WANDB_API_KEY:-}" && -r "$wandb_key_file" ]]; then
    WANDB_API_KEY="$(tr -d '[:space:]' <"$wandb_key_file")"
    export WANDB_API_KEY
  fi
  # No TTY in a batch job: without a key, wandb login fails instead of prompting.
  if ! wandb login --host "${WANDB_BASE_URL:-https://api.wandb.ai}" --verify </dev/null; then
    echo "W&B login to ${WANDB_BASE_URL:-https://api.wandb.ai} failed. Store the key in $wandb_key_file, pass" \
      "WANDB_API_KEY with --export, run 'wandb login --host ${WANDB_BASE_URL:-https://api.wandb.ai}' on the" \
      "cluster once, or submit with --export=ALL,WANDB_MODE=offline." >&2
    exit 1
  fi
  unset wandb_key_file
fi
