#!/usr/bin/env bash
# Stage 3b: volumes + PVCs, the CPU probe, then the single GPU run.
#
# Spending discipline:
#   * the probe runs on a CPU node, so an import/config failure costs ~0.4 CNY/h
#     instead of a GPU node-hour;
#   * the GPU pool is scaled to 1 only after the probe passes, and it is the last
#     thing this script does;
#   * stages/teardown.sh scales it back to 0 and deletes the cluster.
set -uo pipefail

REGION="${REGION:-cn-shanghai}"
ACR_INSTANCE="${ACR_INSTANCE:-cri-49hkfmbw85y3jjt4}"
ACR_USER="${ACR_USER:-aliyun0806965638}"
ACR_PASS="${ACR_PASS:-test-nkj1}"
ACR_HOST="test-acr-business-registry-vpc.cn-shanghai.cr.aliyuncs.com"
TAG="${TAG:-elec-v1}"
NS="fe"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ART="$ROOT/artifacts"; CK="$ROOT/checklists"; mkdir -p "$ART" "$CK" "$ROOT/logs"
NOTIFY="$ROOT/scripts/lib/notify.sh"
STATE="$ART/stage3a_state.env"
KUBECONFIG_PATH="${KUBECONFIG_PATH:-$(grep '^KUBECONFIG_PATH=' "$STATE" | cut -d= -f2-)}"
CLUSTER_ID="${CLUSTER_ID:-$(grep '^CLUSTER_ID=' "$STATE" | cut -d= -f2-)}"
POOL_GPU="${POOL_GPU:-$(grep '^POOL_GPU=' "$STATE" | cut -d= -f2-)}"
POOL_CPU="${POOL_CPU:-$(grep '^POOL_CPU=' "$STATE" | cut -d= -f2-)}"
[[ -n "$CLUSTER_ID" && -n "$KUBECONFIG_PATH" && -n "$POOL_GPU" ]] || {
  echo "stage3a must run first ($STATE)" >&2; exit 1; }

say()  { printf '\n\033[36m== %s ==\033[0m\n' "$*"; }
log()  { echo "  $*"; }
die()  { printf '\033[31mFAIL: %s\033[0m\n' "$*" >&2
         bash "$NOTIFY" "[fe/stage3b] FAILED: $*" >/dev/null 2>&1; exit 1; }

K="kubectl --kubeconfig $KUBECONFIG_PATH"

say "1. regenerate manifests for tag $TAG"
"$ROOT/.venv/bin/python" "$ROOT/scripts/gen_manifests.py" --tag "$TAG" | sed 's/^/  /' || die "gen_manifests"

say "2. namespace + OSS volumes + ACR pull secret"
$K apply -f "$ROOT/k8s/gen/00_namespace.yaml" 2>&1 | sed 's/^/  /'
$K -n "$NS" create secret generic oss-ak \
  --from-literal=akId="$(awk -F= '/accessKeyID/{print $2}' ~/.ossutilconfig)" \
  --from-literal=akSecret="$(awk -F= '/accessKeySecret/{print $2}' ~/.ossutilconfig)" \
  --dry-run=client -o yaml 2>/dev/null | $K apply -f - >/dev/null 2>&1 \
  || die "failed to create oss-ak secret"
# the node pulls from the -vpc host; the secret must carry both hosts because the
# kubelet resolves whichever the image reference names
$K -n "$NS" create secret docker-registry acr-cred \
  --docker-server="$ACR_HOST" --docker-username="$ACR_USER" --docker-password="$ACR_PASS" \
  --dry-run=client -o yaml 2>/dev/null | $K apply -f - >/dev/null 2>&1 \
  || die "failed to create acr-cred secret"
$K -n "$NS" create secret docker-registry acr-cred-pub \
  --docker-server="test-acr-business-registry.cn-shanghai.cr.aliyuncs.com" \
  --docker-username="$ACR_USER" --docker-password="$ACR_PASS" \
  --dry-run=client -o yaml 2>/dev/null | $K apply -f - >/dev/null 2>&1 || true
$K apply -f "$ROOT/k8s/gen/01_volumes.yaml" 2>&1 | sed 's/^/  /'
for pvc in pv-input pv-output; do
  for i in $(seq 1 30); do
    PH=$($K -n "$NS" get pvc "$pvc" -o jsonpath='{.status.phase}' 2>/dev/null)
    [[ "$PH" == "Bound" ]] && break
    sleep 4
  done
  [[ "$PH" == "Bound" ]] || die "pvc $pvc not Bound (phase=$PH)"
  log "pvc $pvc Bound"
done

say "3. probe on a CPU node (no GPU is billing yet)"
$K scale node-pool "$POOL_CPU" --replicas=1 -n default 2>/dev/null \
  || aliyun cs scale-cluster-node-pool --cluster-id "$CLUSTER_ID" \
       --nodepool-id "$POOL_CPU" --count 1 --region "$REGION" >/dev/null 2>&1 \
  || die "cannot scale cpu pool"
CPU_NODE=""
for i in $(seq 1 60); do
  CPU_NODE=$($K get nodes -o json 2>/dev/null | jq -r '
    .items[] | select(.status.conditions[]|select(.type=="Ready" and .status=="True"))
    | select(.status.allocatable["nvidia.com/gpu"] // "0" == "0")
    | .metadata.name' | head -1)
  [[ -n "$CPU_NODE" ]] && break
  sleep 15
done
[[ -n "$CPU_NODE" ]] || die "no Ready CPU node after 15 min"
log "cpu node $CPU_NODE"
$K label node "$CPU_NODE" fe-role=cpu --overwrite >/dev/null 2>&1 || true

# probe Job: pin it to the CPU node so it cannot land on a GPU node later
sed "s/^      restartPolicy: Never/      restartPolicy: Never\n      nodeSelector:\n        fe-role: cpu/" \
  "$ROOT/k8s/gen/10_probe.yaml" > /tmp/fe_probe.yaml
$K -n "$NS" delete job fe-probe --ignore-not-found >/dev/null 2>&1
$K apply -f /tmp/fe_probe.yaml 2>&1 | sed 's/^/  /'
PROBE_RC=""
for i in $(seq 1 80); do
  PH=$($K -n "$NS" get pod -l mode=probe -o jsonpath='{.items[0].status.phase}' 2>/dev/null)
  case "$PH" in
    Succeeded) PROBE_RC=0; break ;;
    Failed)    PROBE_RC=1; break ;;
  esac
  sleep 10
done
$K -n "$NS" logs -l mode=probe --tail=40 2>/dev/null | sed 's/^/    /' | tee "$ART/probe.log"
[[ "${PROBE_RC:-}" == "0" ]] || die "probe failed; see artifacts/probe.log"
grep -q 'PROBE_RESULT:PASS' "$ART/probe.log" || die "probe did not report PASS (backends present but assertions failed)"
log "probe passed"

say "4. release the CPU node (probe done, it is not needed again)"
aliyun cs scale-cluster-node-pool --cluster-id "$CLUSTER_ID" --nodepool-id "$POOL_CPU" \
  --count 0 --region "$REGION" >/dev/null 2>&1 && log "cpu pool scaled to 0"

say "5. scale the GPU pool to 1 - billing starts here"
aliyun cs scale-cluster-node-pool --cluster-id "$CLUSTER_ID" --nodepool-id "$POOL_GPU" \
  --count 1 --region "$REGION" > "$ART/scale_gpu.json" 2>&1 \
  || die "scale-cluster-node-pool: $(cat "$ART/scale_gpu.json")"
bash "$NOTIFY" "[fe/stage3b] GPU node scaling up (billing started)" >/dev/null 2>&1

GPU_NODE=""
for i in $(seq 1 90); do
  GPU_NODE=$($K get nodes -o json 2>/dev/null | jq -r '
    .items[] | select(.status.conditions[]|select(.type=="Ready" and .status=="True"))
    | select((.status.allocatable["nvidia.com/gpu"] // "0") != "0")
    | .metadata.name' | head -1)
  [[ -n "$GPU_NODE" ]] && break
  sleep 20
done
[[ -n "$GPU_NODE" ]] || die "no Ready GPU node after 30 min"
log "gpu node $GPU_NODE"
$K get node "$GPU_NODE" -o custom-columns='NAME:.metadata.name,GPU:.status.allocatable.nvidia\.com/gpu,TYPE:.metadata.labels.node\.kubernetes\.io/instance-type' 2>/dev/null | sed 's/^/    /'
$K get node "$GPU_NODE" -L aliyun.accelerator/nvidia_name 2>/dev/null | sed 's/^/    /'

say "6. start the pipeline Job"
$K -n "$NS" delete job fe-pipeline --ignore-not-found >/dev/null 2>&1
$K apply -f "$ROOT/k8s/gen/20_pipeline.yaml" 2>&1 | sed 's/^/  /'

{
  echo "# Checklist - stage3b (run)"
  echo
  echo "generated: $(date -u +%FT%TZ)"
  echo
  echo "| item | value |"
  echo "|---|---|"
  echo "| cluster | $CLUSTER_ID |"
  echo "| gpu node pool | $POOL_GPU |"
  echo "| gpu node | $GPU_NODE |"
  echo "| image tag | $TAG |"
  echo "| probe | PASS |"
} > "$CK/stage3b.md"
say "STAGE3B PASSED - pipeline Job started"