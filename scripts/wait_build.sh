#!/usr/bin/env bash
# Wait for an ACR build record to reach a terminal state.
#
# Condition literals matter: these APIs emit compact JSON ("BuildStatus":"SUCCESS",
# no space after the colon). A condition written with a space never matches and the
# watcher spins until --max-time, which looks exactly like a stuck build.
set -uo pipefail

INSTANCE=""; REPO=""; RECORD=""; REGION="cn-shanghai"
POLL=45; MAX=3600

while [[ $# -gt 0 ]]; do
  case "$1" in
    --instance-id) INSTANCE="$2"; shift 2 ;;
    --repo-id)     REPO="$2"; shift 2 ;;
    --build-record-id) RECORD="$2"; shift 2 ;;
    --region)      REGION="$2"; shift 2 ;;
    --poll-interval) POLL="$2"; shift 2 ;;
    --max-time)    MAX="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 1 ;;
  esac
done
[[ -n "$INSTANCE" && -n "$REPO" && -n "$RECORD" ]] || {
  echo "usage: $0 --instance-id .. --repo-id .. --build-record-id .. [--poll-interval 45] [--max-time 3600]" >&2
  exit 1
}

start=$(date +%s)
last=""
while true; do
  now=$(date +%s)
  if (( now - start >= MAX )); then
    echo "TIMEOUT after ${MAX}s; last status: ${last}" >&2
    exit 2
  fi
  out=$(aliyun cr get-repo-build-record-status \
          --instance-id "$INSTANCE" --repo-id "$REPO" \
          --build-record-id "$RECORD" --region "$REGION" 2>&1) || true
  # an intermittent EOF from the API must not be read as a terminal state
  if [[ "$out" == *'"BuildStatus":"SUCCESS"'* || "$out" == *'"BuildStatus": "SUCCESS"'* ]]; then
    echo "SUCCESS: $out"; exit 0
  fi
  if [[ "$out" == *'"BuildStatus":"FAILED"'* || "$out" == *'"BuildStatus": "FAILED"'* ]]; then
    echo "FAILED: $out"; exit 3
  fi
  status=$(echo "$out" | grep -o '"BuildStatus":[^,}]*' | tr -d '" ' | cut -d: -f2)
  last="${status:-unknown}"
  echo "[$(date -u +%T)] build status: ${last} (elapsed $(( now - start ))s)" >&2
  sleep "$POLL"
done