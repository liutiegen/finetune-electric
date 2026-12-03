#!/usr/bin/env bash
# Stage 3a: network + ACK cluster + node pools at desired_size=0.
#
# Ordering: vSwitch (nodes) / vSwitch (pods) -> cluster -> node pool with zero
# nodes. The node pool is created empty on purpose: creating it costs nothing,
# so the scale call later is the single deliberate spending decision. A bug here
# cannot leave a GPU node running, because no code path in this file scales.
#
# The VPC is the one the ACR instance is already linked to. A second VPC would
# need a second ACR VPC endpoint, and this ACR instance is at its linked-VPC
# limit (verified: INSTANCE_ACCESS_VPC_LIMIT_EXCEED), so image pulls would have
# to leave the VPC and go over the public internet -- 1.07 s per request against
# the public host vs 37 ms over the -vpc endpoint, on a 10 GB pull.
set -uo pipefail

REGION="${REGION:-cn-shanghai}"
ZONE="${ZONE:-cn-shanghai-n}"
RG="${RG:-rg-aek62v7zhc2g5wy}"
VPC_ID="${VPC_ID:-vpc-uf60rmh8tz5wdtl4kwrdx}"     # ACR-linked VPC
VSW_NODE_NAME="${VSW_NODE_NAME:-fe-node-vsw}"
VSW_POD_NAME="${VSW_POD_NAME:-fe-pod-vsw}"
CLUSTER_NAME="${CLUSTER_NAME:-fe-electric-cluster}"
KEYPAIR="${KEYPAIR:-ecs_secret}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ART="$ROOT/artifacts"; CK="$ROOT/checklists"; mkdir -p "$ART" "$CK" "$ROOT/logs"
NOTIFY="$ROOT/scripts/lib/notify.sh"
STATE="$ART/stage3a_state.env"; touch "$STATE"
PY="$ROOT/.venv/bin/python"

say()  { printf '\n\033[36m== %s ==\033[0m\n' "$*"; }
log()  { echo "  $*"; }
die()  { printf '\033[31mFAIL: %s\033[0m\n' "$*" >&2
         bash "$NOTIFY" "[fe/stage3a] FAILED: $*" >/dev/null 2>&1; exit 1; }
save() { grep -q "^$1=" "$STATE" 2>/dev/null && sed -i "s|^$1=.*|$1=$2|" "$STATE" || echo "$1=$2" >> "$STATE"; }
load() { grep "^$1=" "$STATE" 2>/dev/null | tail -1 | cut -d= -f2-; }

say "1. GPU stock at $ZONE (re-verified now; stock moves by the hour)"
WANT=$("$PY" -c "import sys;sys.path.insert(0,'src');from common.config import GPU_INSTANCE_TYPES;print(','.join(GPU_INSTANCE_TYPES))")
STOCK=$(aliyun ecs describe-available-resource --biz-region-id "$REGION" --region "$REGION" \
  --destination-resource InstanceType --instance-charge-type PostPaid --zone-id "$ZONE" 2>/dev/null \
  | jq -r --arg w "$WANT" '($w|split(",")) as $want
      | [.AvailableZones.AvailableZone[].AvailableResources.AvailableResource[]
         .SupportedResources.SupportedResource[]?
         | select(.Value as $v | $want | index($v)) | select(.Status=="Available") | .Value] | unique | join(",")')
log "configured=$WANT stocked=${STOCK:-none}"
[[ -n "$STOCK" ]] || die "no stock for $WANT at $ZONE"
save GPU_TYPES_STOCKED "$STOCK"

say "2. key pair (needed by the ESS scaling group)"
mkdir -p ~/ecs_secrets/"$REGION"
PEM=~/ecs_secrets/"$REGION"/ecs_secret.pem
if [[ ! -s "$PEM" ]]; then
  aliyun ecs describe-key-pairs --biz-region-id "$REGION" --region "$REGION" \
    --key-pair-names '["ecs_secret"]' 2>/dev/null \
    | jq -e '.KeyPairs.KeyPair[]?|select(.KeyPairName=="ecs_secret")' >/dev/null 2>&1 \
    && log "key pair ecs_secret exists (a paired ESS node needs no SSH key file)" \
    || aliyun ecs create-key-pair --biz-region-id "$REGION" --region "$REGION" \
        --key-pair-name ecs_secret 2>/dev/null | jq -r '.PrivateKeyBody' > "$PEM"
  chmod 600 "$PEM" 2>/dev/null || true
fi
log "key pair ecs_secret ready"
save KEYPAIR ecs_secret

say "3. vSwitches in the ACR-linked VPC"
VSW_NODE=$(load VSW_NODE); VSW_POD=$(load VSW_POD)
if [[ -z "$VSW_NODE" ]]; then
  VSW_NODE=$(aliyun vpc describe-vswitches --biz-region-id "$REGION" --region "$REGION" \
    --vpc-id "$VPC_ID" 2>/dev/null | jq -r --arg n "$VSW_NODE_NAME" \
    '.VSwitches.VSwitch[]?|select(.VSwitchName==$n)|.VSwitchId' | head -1)
fi
if [[ -z "$VSW_NODE" ]]; then
  OUT=$(aliyun vpc create-vswitch --biz-region-id "$REGION" --region "$REGION" \
        --zone-id "$ZONE" --cidr-block 10.147.0.0/24 --vpc-id "$VPC_ID" \
        --vswitch-name "$VSW_NODE_NAME" 2>&1)
  VSW_NODE=$(echo "$OUT" | jq -r '.VSwitchId // empty')
  [[ -n "$VSW_NODE" ]] || die "create-vswitch node: $OUT"
fi
save VSW_NODE "$VSW_NODE"; log "node vswitch $VSW_NODE"

if [[ -z "$VSW_POD" ]]; then
  VSW_POD=$(aliyun vpc describe-vswitches --biz-region-id "$REGION" --region "$REGION" \
    --vpc-id "$VPC_ID" 2>/dev/null | jq -r --arg n "$VSW_POD_NAME" \
    '.VSwitches.VSwitch[]?|select(.VSwitchName==$n)|.VSwitchId' | head -1)
fi
if [[ -z "$VSW_POD" ]]; then
  OUT=$(aliyun vpc create-vswitch --biz-region-id "$REGION" --region "$REGION" \
        --zone-id "$ZONE" --cidr-block 10.148.0.0/24 --vpc-id "$VPC_ID" \
        --vswitch-name "$VSW_POD_NAME" 2>&1)
  VSW_POD=$(echo "$OUT" | jq -r '.VSwitchId // empty')
  [[ -n "$VSW_POD" ]] || die "create-vswitch pod: $OUT"
fi
save VSW_POD "$VSW_POD"; log "pod vswitch $VSW_POD"
save VPC_ID "$VPC_ID"

say "4. ACK cluster"
CLUSTER_ID=$(load CLUSTER_ID)
if [[ -z "$CLUSTER_ID" ]]; then
  CLUSTER_ID=$(aliyun cs describe-clusters-v1 --region "$REGION" 2>/dev/null \
    | jq -r --arg n "$CLUSTER_NAME" '.clusters[]?|select(.name==$n)|.cluster_id' | head -1)
fi
if [[ -n "$CLUSTER_ID" ]]; then
  log "cluster $CLUSTER_ID already exists"
else
  OUT=$(aliyun cs create-cluster \
    --addons name=metrics-server \
    --addons name=coredns \
    --addons name=managed-security-inspector \
    --addons '{"name":"terway-controlplane","config":"{\"ENITrunking\":\"true\"}"}' \
    --addons '{"name":"terway-eniip","config":"{\"IPVlan\":\"false\",\"NetworkPolicy\":\"false\",\"ENITrunking\":\"true\"}"}' \
    --addons name=csi-plugin \
    --addons name=managed-csiprovisioner \
    --addons '{"name":"storage-operator","config":"{\"CnfsOssEnable\":\"false\",\"CnfsNasEnable\":\"false\"}"}' \
    --addons '{"name":"loongcollector","config":"{\"IngressDashboardEnabled\":\"true\"}"}' \
    --addons '{"name":"ack-node-problem-detector","config":"{\"sls_project_name\":\"\"}"}' \
    --addons name=nginx-ingress-controller disabled=true \
    --addons name=ack-node-local-dns \
    --api-audiences https://kubernetes.default.svc/ \
    --audit-log-config enabled=true \
    --cluster-spec ack.pro.small \
    --cluster-type ManagedKubernetes \
    --controlplane-log-components apiserver kcm scheduler ccm controlplane-events alb \
    --controlplane-log-ttl 30 \
    --deletion-protection false \
    --enable-rrsa true \
    --endpoint-public-access true \
    --ip-stack ipv4 \
    --is-enterprise-security-group true \
    --kubernetes-version 1.37.2-aliyun.1 \
    --logging-type SLS \
    --maintenance-window '{"enable":false}' \
    --name "$CLUSTER_NAME" \
    --operation-policy '{"cluster_auto_upgrade":{"enabled":true,"channel":"stable"}}' \
    --pod-vswitch-ids "$VSW_POD" \
    --biz-profile Default \
    --proxy-mode ipvs \
    --biz-region-id "$REGION" \
    --resource-group-id "$RG" \
    --service-account-issuer https://kubernetes.default.svc/ \
    --service-cidr 192.168.0.0/16 \
    --snat-entry true \
    --support-policy Standard \
    --timezone Asia/Shanghai \
    --vpcid "$VPC_ID" \
    --vswitch-ids "$VSW_NODE" \
    --region "$REGION" 2>&1)
  echo "$OUT" > "$ART/cluster_create.json"
  CLUSTER_ID=$(echo "$OUT" | jq -r '.cluster_id // empty' 2>/dev/null)
  TASK_ID=$(echo "$OUT" | jq -r '.task_id // empty' 2>/dev/null)
  [[ -n "$CLUSTER_ID" ]] || die "create-cluster: $(echo "$OUT" | head -c 300)"
  log "cluster $CLUSTER_ID creating (task ${TASK_ID:-none})"
  if [[ -n "$TASK_ID" ]]; then
    bash "$ROOT/scripts/lib/WaitTask.sh" \
      --repeat-command "aliyun cs describe-task-info --task-id $TASK_ID --region $REGION" \
      --condition '"state": *"fail"|"state": *"success"' \
      --poll-interval 30 --max-time 3000 > "$ART/cluster_task.json" 2>&1 \
      || die "cluster creation task failed; see artifacts/cluster_task.json"
  fi
fi
save CLUSTER_ID "$CLUSTER_ID"

say "5. kubeconfig -> ~/.kube/config_<cluster_id>"
KC="$HOME/.kube/config_$CLUSTER_ID"
mkdir -p "$HOME/.kube"
aliyun cs describe-cluster-user-kubeconfig --cluster-id "$CLUSTER_ID" \
  --private-ip-address false --region "$REGION" 2>/dev/null \
  | jq -r '.config' > "$KC"
[[ -s "$KC" ]] || die "empty kubeconfig for $CLUSTER_ID"
chmod 600 "$KC"
save KUBECONFIG_PATH "$KC"
log "kubeconfig $KC"

say "6. kubectl works with that kubeconfig"
for i in $(seq 1 20); do
  if kubectl --kubeconfig "$KC" get nodes >/dev/null 2>&1; then break; fi
  sleep 15
done
kubectl --kubeconfig "$KC" get nodes 2>&1 | sed 's/^/    /' || die "kubectl cannot use $KC"
kubectl --kubeconfig "$KC" version -o yaml 2>/dev/null | awk '/serverVersion:/{f=1} f&&/gitVersion/{print "    apiserver "$2; exit}'

say "7. node pools at desired_size=0 (no nodes, no cost)"
mk_pool() {  # mk_pool <name> <instance-type-json> <data-disk-size>; echoes the pool id
  # NB: this runs inside $( ) in the caller, so die/exit here would only leave the
  # subshell and the caller would carry on with an empty id -- that is exactly how
  # a failed pool creation once printed STAGE3A PASSED. Failures print to stderr
  # and return non-zero; the caller checks status and dies in the main shell.
  local name="$1" types="$2" dsize="$3" out pool task existing
  existing=$(aliyun cs describe-cluster-node-pools --cluster-id "$CLUSTER_ID" --region "$REGION" 2>/dev/null \
             | jq -r --arg n "$name" '.nodepools[]?|select(.nodepool_info.name==$n)|.nodepool_info.nodepool_id' | head -1)
  if [[ -n "$existing" ]]; then echo "$existing"; return 0; fi
  out=$(aliyun cs create-cluster-node-pool \
    --cluster-id "$CLUSTER_ID" \
    --nodepool-info "{\"name\":\"$name\",\"type\":\"ess\",\"resource_group_id\":\"$RG\"}" \
    --auto-scaling '{"enable":false}' \
    --management '{"enable":false}' \
    --scaling-group "{\"key_pair\":\"$KEYPAIR\",\"vswitch_ids\":[\"$VSW_NODE\"],\"instance_types\":$types,\"instance_charge_type\":\"PostPaid\",\"image_id\":\"aliyun_4_x64_20G_container_optimized_alibase_20261103.vhd\",\"image_type\":\"AliyunLinux4ContainerOptimized\",\"system_disk_category\":\"cloud_essd\",\"system_disk_performance_level\":\"PL0\",\"data_disks\":[{\"category\":\"cloud_essd\",\"encrypted\":\"false\",\"performance_level\":\"PL0\",\"size\":$dsize}],\"internet_max_bandwidth_out\":100,\"system_disk_size\":80,\"desired_size\":0,\"internet_charge_type\":\"PayByTraffic\"}" \
    --node-config '{"node_os_config":{}}' \
    --kubernetes-config '{"runtime":"containerd","runtime_version":"2.3.4","unschedulable":false}' \
    --tee-config '{"tee_enable":false}' \
    --region "$REGION" 2>&1)
  echo "$out" > "$ART/nodepool_${name}.json"
  pool=$(echo "$out" | jq -r '.nodepool_id // empty')
  task=$(echo "$out" | jq -r '.task_id // empty')
  if [[ -z "$pool" ]]; then
    echo "node pool $name creation failed: $(echo "$out" | head -c 400)" >&2
    return 1
  fi
  if [[ -n "$task" ]]; then
    bash "$ROOT/scripts/lib/WaitTask.sh" \
      --repeat-command "aliyun cs describe-task-info --task-id $task --region $REGION" \
      --condition '"state": *"fail"|"state": *"success"' \
      --poll-interval 20 --max-time 1800 > "$ART/nodepool_${name}_task.json" 2>&1 || {
        echo "node pool $name creation task failed; see $ART/nodepool_${name}_task.json" >&2
        return 1; }
    # the task can also end in 'fail' with exit 0 from the watcher, so check it
    grep -q '"state": *"success"' "$ART/nodepool_${name}_task.json" || {
      echo "node pool $name task did not reach success" >&2; return 1; }
  fi
  echo "$pool"
}

GPU_TYPES_JSON="[\"$STOCK\"]"
if [[ "$STOCK" == *,* ]]; then
  GPU_TYPES_JSON=$(echo "$STOCK" | jq -Rc 'split(",")')
fi
# the GPU pool carries a 200 GiB data disk: /tmp holds the staged model plus the
# merged checkpoints, and running out of node ephemeral-storage evicts the Pod
# mid-training
POOL_GPU=$(mk_pool fe-gpu-np "$(echo "$GPU_TYPES_JSON" | jq -Rc 'fromjson? // .')" 200) \
  || die "gpu node pool creation failed (see artifacts/nodepool_*.json)"
[[ -n "$POOL_GPU" ]] || die "gpu node pool id is empty"
log "gpu node pool $POOL_GPU"
save POOL_GPU "$POOL_GPU"

# a CPU pool for the probe and for utility pods; 0 nodes until needed
POOL_CPU=$(mk_pool fe-cpu-np '["ecs.g7.xlarge","ecs.c7.xlarge","ecs.u1-c1m4.xlarge"]' 100) \
  || die "cpu node pool creation failed (see artifacts/nodepool_*.json)"
[[ -n "$POOL_CPU" ]] || die "cpu node pool id is empty"
log "cpu node pool $POOL_CPU"
save POOL_CPU "$POOL_CPU"

{
  echo "# Checklist - stage3a (network + cluster)"
  echo
  echo "generated: $(date -u +%FT%TZ)"
  echo
  echo "| item | value |"
  echo "|---|---|"
  echo "| region / zone | $REGION / $ZONE |"
  echo "| resource group | $RG |"
  echo "| vpc | $VPC_ID (ACR-linked) |"
  echo "| node vswitch | $VSW_NODE |"
  echo "| pod vswitch | $VSW_POD |"
  echo "| cluster | $CLUSTER_ID |"
  echo "| kubeconfig | $KC |"
  echo "| gpu node pool | $POOL_GPU (desired_size=0) |"
  echo "| cpu node pool | $POOL_CPU (desired_size=0) |"
  echo "| gpu instance types | $STOCK |"
  echo
  echo "**STAGE3A PASSED** - nothing is billing yet: both pools are at 0 nodes"
} > "$CK/stage3a.md"
bash "$NOTIFY" "[fe/stage3a] cluster $CLUSTER_ID ready, node pools at 0 nodes" >/dev/null 2>&1
say "STAGE3A PASSED"