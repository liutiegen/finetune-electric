#!/usr/bin/env bash
# Run the pipeline from src/ mounted out of a ConfigMap, not from the image.
#
# Why: a source-only fix would otherwise need a 10 GB image rebuild, and the image
# tag must change each time (ACR reuses old layers for a repeated tag). Dev iteration
# goes through this script; the final verification run still uses the tagged image so
# the artifact is reproducible from the image alone.
#
# Usage: run_src.sh {probe|pipeline} [--rebuild-configmap]
set -uo pipefail

MODE="${1:-pipeline}"
KUBECONFIG_PATH="${KUBECONFIG_PATH:-/root/.kube/config_c8e961b19862545eb8a23501ac78cbc31}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
K="kubectl --kubeconfig $KUBECONFIG_PATH"
NS=fe
TAG="${TAG:-elec-v1}"
IMAGE="test-acr-business-registry-vpc.cn-shanghai.cr.aliyuncs.com/test-llm-compressor/repo-finetune-electric:$TAG"

say() { printf '\n\033[36m== %s ==\033[0m\n' "$*"; }
die() { printf '\033[31mFAIL: %s\033[0m\n' "$*" >&2; exit 1; }

say "1. push src/ into per-directory ConfigMaps"
# ConfigMap limitation: `--from-file=<dir>` flattens a tree (every file lands under
# its basename; slashes are not valid keys), so each package directory gets its own
# ConfigMap and its own volumeMount. One flat ConfigMap produces
# "No module named 'common'" at import time.
TMP=$(mktemp -d)
cp -r "$ROOT/src/." "$TMP/"
find "$TMP" -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null

$K -n "$NS" create configmap fe-src \
  $(find "$TMP" -maxdepth 1 -name '*.py' -printf '--from-file=%p ') \
  --dry-run=client -o yaml | $K apply -f - >/dev/null || die "configmap fe-src failed"
for d in common eval finetune; do
  [[ -d "$TMP/$d" ]] || die "missing package dir $d"
  $K -n "$NS" create configmap "fe-src-$d" \
    $(find "$TMP/$d" -maxdepth 1 -name '*.py' -printf '--from-file=%p ') \
    --dry-run=client -o yaml | $K apply -f - >/dev/null || die "configmap fe-src-$d failed"
done
echo "  configmaps: fe-src fe-src-common fe-src-eval fe-src-finetune"
rm -rf "$TMP"

VOL_MOUNTS=$'            - {name: src, mountPath: /workspace/src}\n            - {name: src-common, mountPath: /workspace/src/common}\n            - {name: src-eval, mountPath: /workspace/src/eval}\n            - {name: src-finetune, mountPath: /workspace/src/finetune}'
VOL_SRC=$'        - name: src\n          configMap: {name: fe-src}\n        - name: src-common\n          configMap: {name: fe-src-common}\n        - name: src-eval\n          configMap: {name: fe-src-eval}\n        - name: src-finetune\n          configMap: {name: fe-src-finetune}'

say "2. write the Job manifest for mode=$MODE"
if [[ "$MODE" == "probe" ]]; then
  NAME=fe-probe-src; NODESEL=$'      nodeSelector:\n        fe-role: cpu'
  RES=$'          resources:\n            requests: {cpu: "2", memory: 8Gi, ephemeral-storage: 20Gi}\n            limits: {cpu: "2", memory: 8Gi, ephemeral-storage: 20Gi}'
  # the probe reads the real inputs to prove they are reachable from the cluster:
  # a missing /data mount is exactly the failure it must catch, not skip
  VOLS=$'      volumes:\n        - name: data\n          persistentVolumeClaim: {claimName: pv-input}\n        - name: scratch\n          emptyDir: {sizeLimit: 20Gi}\n'"$VOL_SRC"
  MOUNTS=$'          volumeMounts:\n            - {name: data, mountPath: /data, readOnly: true}\n            - {name: scratch, mountPath: /tmp}\n'"$VOL_MOUNTS"
else
  NAME=fe-pipeline-src
  NODESEL=$'      nodeSelector:\n        "aliyun.accelerator/nvidia_name": "NVIDIA-GeForce-RTX-3090"\n      tolerations:\n        - {key: nvidia.com/gpu, operator: Exists, effect: NoSchedule}'
  RES=$'          resources:\n            requests: {cpu: "12", memory: 56Gi, ephemeral-storage: 120Gi}\n            limits: {nvidia.com/gpu: 1, cpu: "12", memory: 56Gi, ephemeral-storage: 120Gi}'
  VOLS=$'      volumes:\n        - name: data\n          persistentVolumeClaim: {claimName: pv-input}\n        - name: output\n          persistentVolumeClaim: {claimName: pv-output}\n        - name: shm\n          emptyDir: {medium: Memory, sizeLimit: 8Gi}\n        - name: scratch\n          emptyDir: {sizeLimit: 120Gi}\n'"$VOL_SRC"
  MOUNTS=$'          volumeMounts:\n            - {name: data, mountPath: /data, readOnly: true}\n            - {name: output, mountPath: /output}\n            - {name: shm, mountPath: /dev/shm}\n            - {name: scratch, mountPath: /tmp}\n'"$VOL_MOUNTS"
fi

cat > /tmp/fe_job_src.yaml <<EOF
apiVersion: batch/v1
kind: Job
metadata:
  name: $NAME
  namespace: $NS
  labels: {app: fe, mode: $MODE}
spec:
  backoffLimit: 0
  ttlSecondsAfterFinished: 86400
  template:
    metadata:
      labels: {app: fe, mode: $MODE}
    spec:
      restartPolicy: Never
      imagePullSecrets: [{name: acr-cred}]
$NODESEL
      containers:
        - name: worker
          image: $IMAGE
          imagePullPolicy: IfNotPresent
          command: ["python3", "/workspace/src/entrypoint.py"]
          env:
            - {name: MODE, value: "$MODE"}
$RES
$MOUNTS
$VOLS
EOF

say "3. apply"
$K -n "$NS" delete job "$NAME" --ignore-not-found >/dev/null 2>&1
$K apply -f /tmp/fe_job_src.yaml | sed 's/^/  /'
echo "  watch: $K -n $NS logs -f job/$NAME"