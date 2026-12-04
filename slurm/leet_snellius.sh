#!/usr/bin/env bash
# Watch the Snellius OGBench runs in W&B LEET on this machine.
#
# Mirrors the wandb run folders that the sbatch jobs write to impls/exp/tmp/<jobid>/ on the cluster, keeps them in
# sync in the background, and opens LEET on the local copy. Quit LEET (q) to stop syncing.
#
# Usage:
#   slurm/leet_snellius.sh                       # all jobs
#   slurm/leet_snellius.sh 30142029 30142030     # only these job IDs
#
# Settings (environment variables):
#   REMOTE      SSH host alias (default: snellius). Empty means REMOTE_DIR is a local path (for testing).
#   REMOTE_DIR  run folder root on the host (default: ogbench/impls/exp/tmp, relative to the remote home)
#   CACHE       local mirror (default: ~/.cache/ogbench-leet)
#   INTERVAL    seconds between syncs (default: 60)
#   WANDB       wandb executable (default: this repo's .venv/bin/wandb)
set -euo pipefail

REMOTE="${REMOTE-snellius}"
REMOTE_DIR="${REMOTE_DIR:-ogbench/impls/exp/tmp}"
CACHE="${CACHE:-$HOME/.cache/ogbench-leet}"
INTERVAL="${INTERVAL:-60}"
WANDB="${WANDB:-$(cd "$(dirname "$0")/.." && pwd)/.venv/bin/wandb}"
JOBS=("$@")

mkdir -p "$CACHE/mirror" "$CACHE/view"
# One SSH connection for all syncs, so a password or 2FA prompt appears only once.
SSH="ssh -o ControlMaster=auto -o ControlPath=$CACHE/ssh-%C -o ControlPersist=15m"

sources=()
prefix=""
[[ -n "$REMOTE" ]] && prefix="$REMOTE:"
if ((${#JOBS[@]})); then
  for job in "${JOBS[@]}"; do sources+=("$prefix$REMOTE_DIR/$job"); done
else
  sources=("$prefix$REMOTE_DIR/")
fi

sync_runs() {
  # Copy only the wandb folders (the jobs' TMPDIR also holds other temporary files). --inplace keeps each file's
  # inode, so LEET sees a running run's log grow instead of losing it to a replaced file.
  rsync -a --inplace --prune-empty-dirs -e "$SSH" \
    --exclude='logs/' --include='*/' --include='**/wandb/**' --exclude='*' \
    "${sources[@]}" "$CACHE/mirror/"
  # Gather every run folder in one directory for LEET's run browser.
  shopt -s nullglob
  local runs=("$CACHE"/mirror/*/tmp*/wandb/*run-*)
  ((${#runs[@]})) && rsync -a --inplace "${runs[@]}" "$CACHE/view/"
  return 0
}

echo "Syncing runs from ${prefix}${REMOTE_DIR} ..."
sync_runs
shopt -s nullglob
view_runs=("$CACHE"/view/*run-*)
if ((${#view_runs[@]} == 0)); then
  echo "No wandb runs found yet (jobs still queued?). Nothing to show."
  exit 1
fi
echo "${#view_runs[@]} run(s) in $CACHE/view. Re-syncing every ${INTERVAL}s while LEET is open."

(
  while sleep "$INTERVAL"; do
    sync_runs >>"$CACHE/sync.log" 2>&1 || echo "$(date) sync failed" >>"$CACHE/sync.log"
  done
) &
syncer=$!
trap 'kill "$syncer" 2>/dev/null || true' EXIT

"$WANDB" leet "$CACHE/view"
