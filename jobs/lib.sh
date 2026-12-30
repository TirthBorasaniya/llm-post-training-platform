#!/usr/bin/env bash
# Small shell helpers shared by submit wrappers and job bodies; defines functions only.

die() { echo "error: $*" >&2; exit 1; }
log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }

# print the Python interpreter that can import the platform package and read configs
bootstrap_python() {
  local root="${PLATFORM_ROOT:-$HOME/llmplatform}"
  if [ -x "$root/envs/core/bin/python" ]; then
    echo "$root/envs/core/bin/python"
  elif [ -x "$REPO_DIR/.venv/bin/python" ]; then
    echo "$REPO_DIR/.venv/bin/python"
  else
    command -v python3.11 || command -v python3 || die "no python interpreter found"
  fi
}

# run a platform config query with the bootstrap interpreter
compute_query() {
  PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}" "$(bootstrap_python)" -m llmplatform.common.compute "$@"
}

# stop while jobs with one of these names wait or run, because two jobs of one run would write into
# the same folder
# usage: require_no_jobs NAME,NAME
require_no_jobs() {
  local queued
  queued="$(squeue --user "$(id -un)" --name "$1" --noheader --format %i | tr '\n' ' ')"
  [ -z "$queued" ] ||
    die "wait for these jobs of the comparison, or cancel them with scancel: $queued"
}

# submit a job after others, given as 1:2 or as nothing, set JOB to its number, and count it in
# SUBMITTED
# usage: submit_after JOBS NAME [options] [-- arguments]
submit_after() {
  local after="$1" name="$2" line
  shift 2
  # a scheduler can limit how many jobs of a user wait
  line="$("$REPO_DIR/scripts/run_job.sh" "$name" ${after:+--dependency "$after"} "$@" < /dev/null)" ||
    die "$name was refused. ${SUBMITTED:-0} jobs are submitted; when they are done, run this again"
  echo "$line"
  # shellcheck disable=SC2034 # the caller reads it
  JOB="${line##* }"
  SUBMITTED=$((${SUBMITTED:-0} + 1))
}
