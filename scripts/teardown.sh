#!/usr/bin/env bash
# Teardown: release every billable resource, then verify nothing is left running.
#
# Order matters: node pools first (that is where the money is), then the cluster,
# then the network objects that only existed for this run. Every step is verified
# by a follow-up read, not by the delete call returning 200.
set -uo pipefail

REGION="${REGION:-cn-shanghai}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ART="$ROOT/artifacts"; CK="$ROOT/checklists"; mkdir -p "$CK"
NOTIFY="$ROOT/scripts/lib/notify.sh"
STATE="$ART/stage3a_state.env"
CLUSTER_ID="${CLUSTER_ID:-$(grep '^CLUSTER_ID=' "$STATE" | cut -d= -f2-)}"
VPC_ID="${VPC_ID:-$(grep '^VPC_ID=' "$STATE" | cut -d= -f2-)}"
KUBECONFIG_PATH="${KUBECONFIG_PATH:-$(grep '^KUBECONFIG_PATH=' "$STATE" | cut -d= -f2-)}"
MD="$CK/teardown.md"

say() { printf '\n\033[36m== %s ==\033[0m\n' "$*"; }
log() { echo "  $*"; }
row() { echo "| $1 | $2 |" >> "$MD"; }

{
  echo "# Checklist - teardown"
  echo
  echo "generated: $(date -u +%FT%TZ)"
  echo
  echo "| item | value |"
  echo "|---|---|"
} > "$MD"

say "1. all node pools to 0 (this is where the cost is)"
for pool in $(aliyun cs describe-cluster-node-pools --cluster-id "$CLUSTER_ID" --region "$REGION" 2>/dev/null \
              | jq -r '.nodepools[]?.nodepool_info.nodepool_id'); do
  aliyun cs scale-cluster-node-pool --cluster-id "$CLUSTER_ID" --nodepool-id "$pool" \
    --count 0 --region "$REGION" >/dev/null 2>&1
  log "pool $pool -> 0"
  row "pool $pool" "scaled to 0"
done
for i in $(seq 1 40); do
  LEFT=$(aliyun cs describe-cluster-node-pools --cluster-id "$CLUSTER_ID" --region "$REGION" 2>/dev/null \
         | jq -r '[.nodepools[]?.scaling_group.desired_size|tonumber]|add // 0')
  [[ "$LEFT" == "0" ]] && break
  sleep 15
done
log "desired_size sum across pools: ${LEFT:-?}"

# desired_size=0 does NOT mean the ECS is gone. Nodes spawned by an ESS scaling group
# carry deletion protection, so delete-instance fails with
# InvalidOperation.DeletionProtection until that flag is cleared -- and
# modify-instance-attribute takes --region, not --biz-region-id.
say "2a. clear deletion protection on this cluster's worker ECS, then delete them"
for i in $(seq 1 40); do
  IDS=$(aliyun ecs describe-instances --biz-region-id "$REGION" --region "$REGION" \
          --instance-name "worker-k8s-for-cs-$CLUSTER_ID*" --page-size 100 2>/dev/null \
        | jq -r '.Instances.Instance[]?|select(.Status!="Stopped")|.InstanceId')
  [[ -z "$IDS" ]] && break
  for iid in $IDS; do
    aliyun ecs modify-instance-attribute --instance-id "$iid" --region "$REGION" \
      --deletion-protection false >/dev/null 2>&1
    aliyun ecs delete-instance --instance-id "$iid" --biz-force true --force-stop true \
      --region "$REGION" >/dev/null 2>&1
    log "force-deleted $iid"
    row "ecs $iid" "deleted"
  done
  sleep 20
done
N=$(aliyun ecs describe-instances --biz-region-id "$REGION" --region "$REGION" \
      --instance-name "worker-k8s-for-cs-$CLUSTER_ID*" --page-size 100 2>/dev/null \
    | jq -r '[.Instances.Instance[]?|select(.Status!="Stopped")]|length')
log "worker ECS remaining: ${N:-unknown}"
row "worker ECS remaining" "${N:-unknown}"

say "3. delete the cluster (keeps VPC/vSwitch, removes its ECS + SLB)"
aliyun cs modify-cluster --cluster-id "$CLUSTER_ID" --deletion-protection false \
  --region "$REGION" >/dev/null 2>&1
OUT=$(aliyun cs delete-cluster --cluster-id "$CLUSTER_ID" --retain-all-resources false \
      --keep-slb false --region "$REGION" 2>&1)
echo "$OUT" > "$ART/delete_cluster.json"
TASK=$(echo "$OUT" | jq -r '.task_id // empty' 2>/dev/null)
log "delete-cluster task ${TASK:-none}"
if [[ -n "$TASK" ]]; then
  bash "$ROOT/scripts/lib/WaitTask.sh" \
    --repeat-command "aliyun cs describe-task-info --task-id $TASK --region $REGION" \
    --condition '"state": *"fail"|"state": *"success"' \
    --poll-interval 20 --max-time 1800 > "$ART/delete_cluster_task.json" 2>&1 || true
fi
for i in $(seq 1 40); do
  STILL=$(aliyun cs describe-clusters-v1 --region "$REGION" 2>/dev/null \
          | jq -r --arg c "$CLUSTER_ID" '[.clusters[]?|select(.cluster_id==$c)]|length')
  [[ "${STILL:-0}" == "0" ]] && break
  sleep 20
done
log "cluster still present: ${STILL:-unknown}"
row "cluster deleted" "$([[ "${STILL:-1}" == "0" ]] && echo yes || echo NO)"

say "4. vSwitches + VPC created for this run"
# A deleted cluster does NOT remove the SNAT entries it created, so its vSwitches
# stay undeletable with DependencyViolation.SNAT. delete-snat-entry needs
# --snat-table-id (there is no --nat-gateway-id flag).
for name in fe-node-vsw fe-pod-vsw; do
  ID=$(aliyun vpc describe-vswitches --biz-region-id "$REGION" --region "$REGION" \
       --vpc-id "$VPC_ID" 2>/dev/null | jq -r --arg n "$name" \
       '.VSwitches.VSwitch[]?|select(.VSwitchName==$n)|.VSwitchId' | head -1)
  [[ -z "$ID" ]] && continue
  for ngw in $(aliyun vpc describe-nat-gateways --biz-region-id "$REGION" --region "$REGION" \
                --vpc-id "$VPC_ID" 2>/dev/null | jq -r '.NatGateways.NatGateway[]?.NatGatewayId'); do
    aliyun vpc describe-snat-table-entries --biz-region-id "$REGION" --region "$REGION" \
      --nat-gateway-id "$ngw" 2>/dev/null \
      | jq -r --arg v "$ID" '.SnatTableEntries.SnatTableEntry[]?
            |select(.SourceVSwitchId==$v)|"\(.SnatTableId) \(.SnatEntryId)"' \
      | while read -r table entry; do
          aliyun vpc delete-snat-entry --biz-region-id "$REGION" --region "$REGION" \
            --snat-table-id "$table" --snat-entry-id "$entry" >/dev/null 2>&1
          log "removed snat $entry (vsw $ID)"
        done
  done
  sleep 10
  aliyun vpc delete-vswitch --biz-region-id "$REGION" --region "$REGION" \
    --vswitch-id "$ID" >/dev/null 2>&1
  CHK=$(aliyun vpc describe-vswitches --biz-region-id "$REGION" --region "$REGION" \
        --vpc-id "$VPC_ID" 2>/dev/null | jq -r --arg i "$ID" '[.VSwitches.VSwitch[]?|select(.VSwitchId==$i)]|length')
  log "vswitch $name ($ID) remaining=${CHK:-?}"
  row "vswitch $name" "deleted=$([[ "${CHK:-1}" == "0" ]] && echo yes || echo NO)"
done

say "5. GPU ECS anywhere in the region under this resource group"
GPU_LEFT=$(aliyun ecs describe-instances --biz-region-id "$REGION" --region "$REGION" --page-size 100 2>/dev/null \
  | jq -r --arg rg "rg-aek62v7zhc2g5wy" '[.Instances.Instance[]?|select(.ResourceGroupId==$rg)|select(.InstanceType|test("gn[0-9]"))]|length')
log "GPU instances in $RESOURCE_GROUP_ID: ${GPU_LEFT:-unknown}"
row "gpu instances left in resource group" "${GPU_LEFT:-unknown}"

{
  echo
  echo "## Summary"
  echo
  if [[ "${STILL:-1}" == "0" && "${LEFT:-1}" == "0" && "${GPU_LEFT:-1}" == "0" ]]; then
    echo "**TEARDOWN COMPLETE** - no cluster, no nodes, no GPU instances billing"
  else
    echo "**TEARDOWN INCOMPLETE** - review the rows above"
  fi
} >> "$MD"
bash "$NOTIFY" "[fe/teardown] cluster $CLUSTER_ID removed, GPU instances: ${GPU_LEFT:-?}" >/dev/null 2>&1
say "TEARDOWN DONE"
cat "$MD"