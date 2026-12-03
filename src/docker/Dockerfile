# One image, several modes (probe / baseline eval / SFT / GRPO / post-train eval).
#
# Base is the vLLM image already synced into this ACR instance through the
# artifact-subscription rule (it carries torch + CUDA). FROM must use the -vpc
# registry host: the ACR build machine sits inside the ACR VPC, and the public
# host fails there with "tls: bad certificate".
#
# Layer order is deliberate: torch-adjacent wheels first (they are the ~2 GB layer
# and change rarely), then the three HF libraries, then this repo's code, which
# changes every commit. Rebuilding after a code-only change reuses every wheel
# layer and takes well under a minute.
FROM test-acr-business-registry-vpc.cn-shanghai.cr.aliyuncs.com/test-llm-compressor/test:v0.34.0

ARG PIP_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple/
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/tmp/hf \
    HF_HUB_ENABLE_HF_TRANSFER=0 \
    TOKENIZERS_PARALLELISM=false \
    PATH=/usr/local/bin:$PATH

# The vLLM base ships `python3` only; assert it is what the rest of the file assumes
RUN python3 -V && python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"

RUN pip3 install --no-cache-dir -i ${PIP_INDEX} \
        "transformers==5.22.2" \
        "tokenizers" \
        "sentencepiece" \
        "protobuf" \
        "jinja2" \
        "ninja"

# trl 1.19 supplies SFTConfig/SFTTrainer and GRPOConfig/GRPOTrainer with
# assistant_only_loss support; peft 0.22 provides the LoRA/merge API used here.
RUN pip3 install --no-cache-dir -i ${PIP_INDEX} \
        "trl==1.19.0" \
        "peft==0.22.0" \
        "accelerate==1.16.0" \
        "datasets==5.2.0" \
        "safetensors" \
        "pyarrow"

# Versions are part of the measurement contract: a silent minor bump changes a
# metric. Fail the build, not the run.
RUN python3 - <<'PY'
import importlib.metadata as m
want = {"torch": "2.14", "transformers": "5.22", "trl": "1.19", "peft": "0.22",
        "accelerate": "1.16", "datasets": "5.2", "vllm": "0.34"}
bad = []
for pkg, prefix in want.items():
    try:
        got = m.version(pkg)
    except m.PackageNotFoundError:
        bad.append(f"{pkg}: missing")
        continue
    print(f"{pkg}=={got}")
    if not got.startswith(prefix):
        bad.append(f"{pkg}: expected {prefix}.x, got {got}")
if bad:
    raise SystemExit("dependency assertion failed: " + "; ".join(bad))
PY

# Import the deep symbols the pipeline actually calls. `import vllm` succeeding
# while `from vllm import LLM` moved is exactly the gap that otherwise surfaces
# after a GPU node is already billing.
RUN python3 - <<'PY'
import importlib
for mod, attr in [("trl", "SFTTrainer"), ("trl", "GRPOConfig"), ("trl", "GRPOTrainer"),
                  ("peft", "LoraConfig"), ("peft", "PeftModel"),
                  ("datasets", "load_dataset"), ("vllm", "LLM"),
                  ("pyarrow.parquet", "read_table")]:
    m = importlib.import_module(mod)
    if attr:
        getattr(m, attr)
    print("import ok:", mod, attr or "")
PY

COPY src/ /workspace/src/
WORKDIR /workspace

RUN mkdir -p /data /output /bench /tmp/model /tmp/hf

ENTRYPOINT ["python3", "/workspace/src/entrypoint.py"]
CMD []