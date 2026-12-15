#!/usr/bin/env bash
# Copy Delphic CRL checkpoints from Snellius to this machine, for analysis/delphic_heatmap.py.
#
# For each run of the given Slurm job (one per seed), copies flags.json, the CSV logs and one checkpoint
# (params_<step>.pkl) into $DEST/<run group>/<run>/. With DATA_TOO=1 (the default) it also copies the confounded
# validation split the runs were trained on, once, into $DEST/data/.
#
# Usage:
#   slurm/fetch_delphic_checkpoint.sh <jobid>             # latest checkpoint of every seed of that job
#   slurm/fetch_delphic_checkpoint.sh <jobid> 500000      # that step
#   slurm/fetch_delphic_checkpoint.sh <jobid> all         # every checkpoint (large)
# then, for example:
#   .venv/bin/python analysis/delphic_heatmap.py --run_dir checkpoints/delphic-crl-peek0.75/<run> \
#       --data checkpoints/data/peek0.75_gen0/antmaze-teleport-navigate-v0-val.npz
#
# Settings (environment variables):
#   REMOTE      SSH host alias (default: snellius). Empty means REMOTE_DIR is a local path (for testing).
#   REMOTE_DIR  OGBench folder on the host, relative to the remote home (default: ogbench)
#   DEST        local folder (default: checkpoints/ in this repository; not tracked by git)
#   DATA_TOO    1 to also copy the confounded validation data (default: 1)
#   PEEK_PROB, GEN_SEED  which confounded data (default: 0.75 and 0, as in the training job)
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
  exit 1
fi
JOB="$1"
STEP="${2:-latest}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
REMOTE="${REMOTE-snellius}"
REMOTE_DIR="${REMOTE_DIR:-ogbench}"
DEST="${DEST:-$REPO/checkpoints}"
DATA_TOO="${DATA_TOO:-1}"
PEEK_PROB="${PEEK_PROB:-0.75}"
GEN_SEED="${GEN_SEED:-0}"

mkdir -p "$DEST"
# One SSH connection for every step below, so a password or 2FA prompt appears only once.
CTL="$DEST/.ssh-%C"
SSH=(ssh -o ControlMaster=auto -o "ControlPath=$CTL" -o ControlPersist=5m)
remote() {  # Run a command on the host (or locally when REMOTE is empty).
  if [[ -n "$REMOTE" ]]; then "${SSH[@]}" "$REMOTE" "$1"; else bash -c "$1"; fi
}
src() {  # rsync source for a remote path.
  if [[ -n "$REMOTE" ]]; then echo "$REMOTE:$1"; else echo "$1"; fi
}
RSYNC=(rsync -a --info=progress2 -e "${SSH[*]}")
rsync --info=progress2 --version >/dev/null 2>&1 || RSYNC=(rsync -a --progress -e "${SSH[*]}")  # Older rsync.

# Run folders of this job: <group>/sd<seed>_s_<jobid>.<task>.<time>.
runs=$(remote "cd $REMOTE_DIR/impls/exp/OGBench && ls -d delphic-crl-*/*_${JOB}.* 2>/dev/null" || true)
if [[ -z "$runs" ]]; then
  echo "No Delphic runs of job $JOB in $REMOTE_DIR/impls/exp/OGBench on ${REMOTE:-this machine}." >&2
  exit 1
fi

for run in $runs; do
  base="$REMOTE_DIR/impls/exp/OGBench/$run"
  steps=$(remote "cd $base && ls params_*.pkl 2>/dev/null | sed 's/params_\(.*\)\.pkl/\1/' | sort -n" || true)
  if [[ -z "$steps" ]]; then
    echo "$run: no checkpoint yet (they are saved every 100k steps); copying only the logs."
    files=()
  elif [[ "$STEP" == all ]]; then
    files=($(for s in $steps; do echo "params_$s.pkl"; done))
  elif [[ "$STEP" == latest ]]; then
    files=("params_$(echo "$steps" | tail -1).pkl")
  elif echo "$steps" | grep -qx "$STEP"; then
    files=("params_$STEP.pkl")
  else
    echo "$run: no checkpoint at step $STEP (it has: $(echo $steps)); skipping." >&2
    continue
  fi
  mkdir -p "$DEST/$run"
  echo "$run: ${files[*]:-logs only}"
  includes=(--include=flags.json --include='*.csv')
  for f in ${files[@]+"${files[@]}"}; do includes+=(--include="$f"); done
  "${RSYNC[@]}" "${includes[@]}" --exclude='*' "$(src "$base/")" "$DEST/$run/"
done

if [[ "$DATA_TOO" == 1 ]]; then
  data="data_confounded/peek${PEEK_PROB}_gen${GEN_SEED}/antmaze-teleport-navigate-v0-val.npz"
  local_data="$DEST/data/peek${PEEK_PROB}_gen${GEN_SEED}/antmaze-teleport-navigate-v0-val.npz"
  if [[ ! -f "$local_data" ]]; then
    mkdir -p "$(dirname "$local_data")"
    echo "Confounded validation data: $data"
    "${RSYNC[@]}" "$(src "$REMOTE_DIR/$data")" "$local_data" \
      || echo "Could not copy $data; the heatmap script then needs another --data." >&2
  fi
fi

echo "Done. Runs are in $DEST; plot one with:"
echo "  .venv/bin/python analysis/delphic_heatmap.py --run_dir $DEST/<group>/<run> --data ${local_data:-<val.npz>}"
