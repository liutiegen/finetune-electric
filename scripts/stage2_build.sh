#!/usr/bin/env bash
# Stage 2: base image presence check, then build the target image in ACR.
#
# The GitHub repo is the build context: ACR clones it, so whatever is committed
# and pushed is exactly what gets built. Nothing is copied from the local tree.
#
# ACR rejects a rebuild of the same commit+tag (BUILD_SAME_BUILD_EXIST_ERROR), and
# silently reuses old layers for a repeated tag on the node side -- so the tag is
# caller-supplied and must be unique per content change.
set -uo pipefail

REGION="${REGION:-cn-shanghai}"
ACR_INSTANCE="${ACR_INSTANCE:-cri-49hkfmbw85y3jjt4}"
ACR_REPO_ID="${ACR_REPO_ID:-crr-oseap5xj4d4oahdt}"
GITHUB_REPO="${GITHUB_REPO:-liutiegen/finetune-electric}"
BRANCH="${BRANCH:-main}"
DOCKERFILE="${DOCKERFILE:-src/docker/Dockerfile}"
TAG="${TAG:-elec-v1}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ART="$ROOT/artifacts"; CK="$ROOT/checklists"; mkdir -p "$ART" "$CK" "$ROOT/logs"
NOTIFY="$ROOT/scripts/lib/notify.sh"; MD="$CK/stage2.md"

say()  { printf '\n\033[36m== %s ==\033[0m\n' "$*"; }
log()  { echo "  $*"; }
die()  { printf '\033[31mFAIL: %s\033[0m\n' "$*" >&2
         bash "$NOTIFY" "[fe/stage2] FAILED: $*" >/dev/null 2>&1; exit 1; }

{
  echo "# Checklist - stage2 (image build)"
  echo
  echo "generated: $(date -u +%FT%TZ)"
  echo
  echo "| item | value |"
  echo "|---|---|"
} > "$MD"
row() { echo "| $1 | $2 |" >> "$MD"; }

say "1. base image already mirrored (strategy.pull_base_image is a no-op here)"
# The base came in through the artifact-subscription rule that the account owner
# set up; there is no separate "pull" API for an arbitrary first-party image, so
# this stage asserts the mirror exists instead of pretending to pull it.
TEST_REPO=$(aliyun cr list-repository --instance-id "$ACR_INSTANCE" \
  --repo-namespace-name test-llm-compressor --region "$REGION" 2>/dev/null \
  | jq -r '.Repositories[]?|select(.RepoName=="test")|.RepoId')
[[ -n "$TEST_REPO" ]] || die "repo test-llm-compressor/test not found"
BASE_TAGS=$(aliyun cr list-repo-tag --instance-id "$ACR_INSTANCE" --repo-id "$TEST_REPO" \
  --region "$REGION" 2>/dev/null | jq -r '.Images[]?.Tag')
echo "$BASE_TAGS" | grep -qx 'v0.34.0' \
  || die "base tag v0.34.0 missing from test-llm-compressor/test (found: $(echo "$BASE_TAGS" | tr '\n' ' '))"
BASE_DIGEST=$(aliyun cr list-repo-tag --instance-id "$ACR_INSTANCE" --repo-id "$TEST_REPO" \
  --region "$REGION" 2>/dev/null | jq -r '.Images[]?|select(.Tag=="v0.34.0")|.Digest')
log "base test-llm-compressor/test:v0.34.0 digest=$BASE_DIGEST"
row "base image" "test-llm-compressor/test:v0.34.0"
row "base digest" "$BASE_DIGEST"

say "2. code is committed and pushed to $GITHUB_REPO:$BRANCH"
cd "$ROOT"
LOCAL_HEAD=$(git rev-parse HEAD 2>/dev/null || echo none)
REMOTE_HEAD=$(git ls-remote "https://github.com/$GITHUB_REPO" "refs/heads/$BRANCH" 2>/dev/null | cut -f1)
[[ -n "$REMOTE_HEAD" ]] || die "cannot read refs/heads/$BRANCH from $GITHUB_REPO"
[[ "$LOCAL_HEAD" == "$REMOTE_HEAD" ]] \
  || die "local HEAD $LOCAL_HEAD != remote $REMOTE_HEAD; push before building (ACR builds what is on GitHub)"
log "HEAD $LOCAL_HEAD is on GitHub"
row "git commit" "$LOCAL_HEAD"

say "3. build rule for dockerfile=$DOCKERFILE tag=$TAG"
# A rule per (dockerfile, tag): the build record references the rule, so the
# inputs of any past build are reconstructable.
RULE_OUT=$(aliyun cr create-repo-build-rule \
  --instance-id "$ACR_INSTANCE" --repo-id "$ACR_REPO_ID" \
  --dockerfile-location / --dockerfile-name "$DOCKERFILE" \
  --push-type GIT_BRANCH --push-name "$BRANCH" \
  --image-tag "$TAG" --platforms linux/amd64 \
  --region "$REGION" 2>&1)
echo "$RULE_OUT" > "$ART/build_rule.json"
RULE_ID=$(echo "$RULE_OUT" | jq -r '.BuildRuleId // empty' 2>/dev/null)
[[ -n "$RULE_ID" ]] || die "create-repo-build-rule returned no BuildRuleId: $(echo "$RULE_OUT" | head -c 300)"
log "build rule $RULE_ID"
row "build rule" "$RULE_ID"
row "dockerfile" "$DOCKERFILE"
row "branch" "$BRANCH"
row "tag" "$TAG"

say "4. trigger the build"
# The CR API intermittently returns EOF on the first call against a fresh rule.
# Retrying is safe: a duplicate build on the same commit+tag is refused by ACR.
REC_ID=""
for attempt in 1 2 3 4 5; do
  REC_OUT=$(aliyun cr create-build-record-by-rule \
    --instance-id "$ACR_INSTANCE" --repo-id "$ACR_REPO_ID" --build-rule-id "$RULE_ID" \
    --region "$REGION" 2>&1)
  echo "$REC_OUT" > "$ART/build_record.json"
  REC_ID=$(echo "$REC_OUT" | jq -r '.BuildRecordId // empty' 2>/dev/null)
  [[ -n "$REC_ID" ]] && break
  if echo "$REC_OUT" | grep -q 'SAME_BUILD_EXIST'; then
    die "a build for this commit+tag already exists; bump TAG (current $TAG)"
  fi
  log "attempt $attempt: $(echo "$REC_OUT" | jq -r '.message // .' 2>/dev/null | head -c 160)"
  sleep 8
done
[[ -n "$REC_ID" ]] || die "no BuildRecordId after 5 attempts"
log "build record $REC_ID"
row "build record" "$REC_ID"

say "5. poll until terminal"
bash "$ROOT/scripts/wait_build.sh" \
  --instance-id "$ACR_INSTANCE" --repo-id "$ACR_REPO_ID" \
  --build-record-id "$REC_ID" --region "$REGION" \
  --poll-interval 30 --max-time 5400
RC=$?

if [[ $RC -ne 0 ]]; then
  say "6. build failed (rc=$RC) - log length first, then the tail"
  OFFSET=$(bash "$ROOT/scripts/lib/FindLastValidOffset.sh" \
             --InstanceId "$ACR_INSTANCE" --RepoId "$ACR_REPO_ID" \
             --BuildRecordId "$REC_ID" --Region "$REGION" 2>/dev/null \
           | grep 'Last valid offset' | grep -oE '[0-9]+$')
  log "last valid log offset: ${OFFSET:-unknown}"
  if [[ -n "${OFFSET:-}" ]]; then
    aliyun cr list-repo-build-record-log --instance-id "$ACR_INSTANCE" --repo-id "$ACR_REPO_ID" \
      --build-record-id "$REC_ID" --offset "$OFFSET" --region "$REGION" \
      > "$ART/build_log_tail.json" 2>&1
    jq -r '.Logs[]?.Content // empty' "$ART/build_log_tail.json" 2>/dev/null \
      | tail -80 | tee "$ART/build_log_tail.txt"
  fi
  die "image build $REC_ID failed; see artifacts/build_log_tail.txt"
fi

say "7. verify the produced image and digest"
IMG_JSON=$(aliyun cr list-repo-tag --instance-id "$ACR_INSTANCE" --repo-id "$ACR_REPO_ID" \
  --region "$REGION" 2>/dev/null | jq -c --arg t "$TAG" '.Images[]?|select(.Tag==$t)')
[[ -n "$IMG_JSON" ]] || die "tag $TAG not present in the repo after a successful build"
DIGEST=$(echo "$IMG_JSON" | jq -r '.Digest')
SIZE=$(echo "$IMG_JSON" | jq -r '.ImageSize')
log "tag=$TAG size=$SIZE digest=$DIGEST"
row "image" "test-acr-business-registry-vpc.cn-shanghai.cr.aliyuncs.com/test-llm-compressor/repo-finetune-electric:$TAG"
row "image digest" "$DIGEST"
row "image size (B)" "$SIZE"

{
  echo
  echo "## Summary"
  echo
  echo "**STAGE2 PASSED** - image tag \`$TAG\` pushed, digest \`$DIGEST\`"
} >> "$MD"
bash "$NOTIFY" "[fe/stage2] image $TAG built (digest ${DIGEST:0:12})" >/dev/null 2>&1
say "STAGE2 PASSED"