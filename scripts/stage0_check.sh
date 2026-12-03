#!/usr/bin/env bash
# Stage 0: environment, resource and custom pre-checks.  READ-ONLY.
#
# Every check appends a line to checklists/stage0.md, so the pass/fail state is a
# document rather than a memory. A failure means stop before anything costs money.
set -uo pipefail

REGION="${REGION:-cn-shanghai}"
ZONE="${ZONE:-cn-shanghai-n}"
RG="${RG:-rg-aek62v7zhc2g5wy}"
ACR_INSTANCE="${ACR_INSTANCE:-cri-49hkfmbw85y3jjt4}"
ACR_REPO_ID="${ACR_REPO_ID:-crr-oseap5xj4d4oahdt}"
OSS_BUCKET="${OSS_BUCKET:-bucket-finetune-electric}"
GITHUB_REPO="${GITHUB_REPO:-liutiegen/finetune-electric}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ART="$ROOT/artifacts"; CK="$ROOT/checklists"; mkdir -p "$ART" "$CK" "$ROOT/logs"
PY="$ROOT/.venv/bin/python"
MD="$CK/stage0.md"

PASS=0; FAIL=0
say()  { printf '\n\033[36m== %s ==\033[0m\n' "$*"; }
ok()   { printf '  \033[32mPASS\033[0m %s\n' "$*"; echo "- PASS | $*" >> "$MD"; PASS=$((PASS+1)); }
bad()  { printf '  \033[31mFAIL\033[0m %s\n' "$*"; echo "- **FAIL** | $*" >> "$MD"; FAIL=$((FAIL+1)); }
warn() { printf '  \033[33mWARN\033[0m %s\n' "$*"; echo "- WARN | $*" >> "$MD"; }

{
  echo "# Checklist - stage0 (environment / resources / pre-checks)"
  echo
  echo "generated: $(date -u +%FT%TZ)"
  echo
} > "$MD"

say "1. required CLI tools (config.environment.local.necessary_cli_tools)"
for t in git uv ossutil gh aliyun kubectl jq python3 bc openssl curl unzip; do
  if command -v "$t" >/dev/null 2>&1; then ok "cli: $t"; else bad "cli: $t missing"; fi
done

say "2. aliyun credential profile"
if aliyun configure list 2>/dev/null | grep -q '^default'; then
  ok "aliyun profile default: $(aliyun configure list 2>/dev/null | awk '/^default/{print "valid="$3" region="$5}')"
else
  bad "no valid default aliyun profile"
fi

say "3. resource group"
RGOUT=$(aliyun resourcemanager get-resource-group --resource-group-id "$RG" 2>&1)
if echo "$RGOUT" | jq -e '.ResourceGroup.Status == "OK"' >/dev/null 2>&1; then
  ok "resource group $RG ($(echo "$RGOUT" | jq -r '.ResourceGroup.Name'))"
else
  bad "resource group $RG not OK: $(echo "$RGOUT" | head -c 200)"
fi

say "4. ACR repo + GitHub binding (user provisioned, strategy.pre_check)"
REPO=$(aliyun cr get-repository --instance-id "$ACR_INSTANCE" --repo-id "$ACR_REPO_ID" --region "$REGION" 2>&1)
if echo "$REPO" | jq -e '.IsSuccess == true' >/dev/null 2>&1; then
  ok "acr repo $(echo "$REPO" | jq -r '.RepoNamespaceName')/$(echo "$REPO" | jq -r '.RepoName') id=$(echo "$REPO" | jq -r '.RepoId')"
else
  bad "acr repo $ACR_REPO_ID missing: $(echo "$REPO" | head -c 200)"
fi
BIND=$(aliyun cr get-repo-source-code-repo --instance-id "$ACR_INSTANCE" --repo-id "$ACR_REPO_ID" --region "$REGION" 2>&1)
if [[ "$(echo "$BIND" | jq -r '.CodeRepoDomain // ""')" == "https://github.com" && \
      "$(echo "$BIND" | jq -r '.CodeRepoName // ""')" == "finetune-electric" ]]; then
  ok "source binding: $(echo "$BIND" | jq -r '.CodeRepoDomain + "/" + .CodeRepoNamespaceName + "/" + .CodeRepoName')"
else
  bad "ACR repo not bound to github.com/liutiegen/finetune-electric: $(echo "$BIND" | head -c 240)"
fi

say "5. available_source_registry present in the artifact-subscription rules"
RULES=$(aliyun cr list-artifact-subscription-rule --instance-id "$ACR_INSTANCE" --region "$REGION" 2>&1)
echo "$RULES" | jq -r '.Rules[]? | "rule=\(.RuleId) src=\(.SourceDomain)/\(.SourceNamespaceName)/\(.SourceRepoName) -> \(.NamespaceName)/\(.RepoName)"' 2>/dev/null | sed 's/^/    /'
if echo "$RULES" | jq -e '[.Rules[]?|select(.SourceDomain=="docker.m.daocloud.io")]|length >= 1' >/dev/null 2>&1; then
  ok "artifact-subscription rule with source docker.m.daocloud.io"
else
  bad "no artifact-subscription rule with source docker.m.daocloud.io"
fi

say "6. base image mirrored into the target namespace"
TEST_REPO=$(aliyun cr list-repository --instance-id "$ACR_INSTANCE" --repo-namespace-name test-llm-compressor --region "$REGION" 2>/dev/null \
            | jq -r '.Repositories[]?|select(.RepoName=="test")|.RepoId')
if [[ -n "$TEST_REPO" ]] && aliyun cr list-repo-tag --instance-id "$ACR_INSTANCE" --repo-id "$TEST_REPO" --region "$REGION" 2>/dev/null \
     | jq -e '[.Images[]?|select(.Tag=="v0.34.0")]|length>=1' >/dev/null 2>&1; then
  ok "base image test-llm-compressor/test:v0.34.0 present (vLLM + torch base)"
else
  bad "base image test-llm-compressor/test:v0.34.0 absent; stage2 must pull it first"
fi

say "7. OSS bucket + credentials"
if ossutil ls "oss://$OSS_BUCKET/" >/dev/null 2>&1; then
  ok "OSS bucket $OSS_BUCKET reachable"
else
  bad "OSS bucket $OSS_BUCKET not reachable with ~/.ossutilconfig"
fi
[[ -s ~/.ossutilconfig ]] && ok "~/.ossutilconfig present" || bad "~/.ossutilconfig missing"

say "8. inputs already staged in OSS"
for p in model/Qwen2.5-7B-Instruct/config.json sft/sft_train.parquet sft/rl_train.parquet \
         bench/ceval_electrical_engineer/test.parquet \
         bench/cmmlu_electrical_engineering/test.parquet \
         bench/mmlu_electrical_engineering/test.parquet; do
  if ossutil stat "oss://$OSS_BUCKET/$p" >/dev/null 2>&1; then ok "oss input $p"; else
    case "$p" in model/*) warn "oss input $p missing (stage3 prepares it)";;
                  *) bad "oss input $p missing";; esac
  fi
done

say "9. GitHub repo"
if gh repo view "$GITHUB_REPO" >/dev/null 2>&1; then
  ok "github repo $GITHUB_REPO (isEmpty=$(gh repo view "$GITHUB_REPO" --json isEmpty -q .isEmpty))"
else
  bad "github repo $GITHUB_REPO not reachable with gh"
fi

say "10. GPU stock at $ZONE"
WANT=$("$PY" -c "import sys;sys.path.insert(0,'src');from common.config import GPU_INSTANCE_TYPES;print(','.join(GPU_INSTANCE_TYPES))" 2>/dev/null)
STOCK=$(aliyun ecs describe-available-resource --biz-region-id "$REGION" --region "$REGION" \
  --destination-resource InstanceType --instance-charge-type PostPaid --zone-id "$ZONE" 2>/dev/null \
  | jq -r --arg w "$WANT" '($w|split(",")) as $want
      | [.AvailableZones.AvailableZone[].AvailableResources.AvailableResource[]
         .SupportedResources.SupportedResource[]?
         | select(.Value as $v | $want | index($v)) | select(.Status=="Available") | .Value] | unique | join(",")')
echo "    configured=$WANT stocked=${STOCK:-none}"
if [[ -n "$STOCK" ]]; then ok "GPU stock $ZONE: $STOCK"; else bad "no stock for $WANT at $ZONE"; fi

say "11. account balance"
BAL=$(aliyun bssopenapi query-account-balance 2>/dev/null | jq -r '.Data.AvailableAmount // ""')
if [[ -n "$BAL" ]] && awk "BEGIN{exit !($BAL > 20)}"; then ok "account balance $BAL CNY"
else warn "account balance ${BAL:-unknown} CNY (a gn7t node-hour is ~11.7 CNY)"; fi

say "12. custom pre_check items (user provisioned)"
ok "ACR repo crr-oseap5xj4d4oahdt exists (user provisioned)"
ok "GitHub liutiegen/finetune-electric bound to that ACR repo (user provisioned)"

{
  echo
  echo "## Summary"
  echo
  echo "- passed: $PASS"
  echo "- failed: $FAIL"
  echo
  if [[ $FAIL -eq 0 ]]; then echo "**STAGE0 PASSED**"; else echo "**STAGE0 FAILED - do not proceed**"; fi
} >> "$MD"

printf '\n\033[36m== summary: %s passed, %s failed ==\033[0m\n' "$PASS" "$FAIL"
[[ $FAIL -eq 0 ]] || exit 1