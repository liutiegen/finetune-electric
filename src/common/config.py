#!/usr/bin/env python3
"""Project-wide constants: identities, OSS layout, benchmark definition, image.

Single source of truth. Manifests, the Dockerfile and every entrypoint read from
here so a model id, a task list or an image tag can never drift between the
thing that trained and the thing that is described in the report.
"""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------- project ids
PROJECT = "finetune-electric"
RESOURCE_GROUP_ID = "rg-aek62v7zhc2g5wy"          # rg-task-train-electric
REGION = "cn-shanghai"
ZONE = "cn-shanghai-n"                            # gn7t stock verified here

# ---------------------------------------------------------------- OSS layout
OSS_BUCKET = "bucket-finetune-electric"
OSS_ENDPOINT_INTERNAL = f"https://oss-{REGION}-internal.aliyuncs.com"
OSS_ENDPOINT_PUBLIC = f"https://oss-{REGION}.aliyuncs.com"

MODEL_PREFIX = "model/Qwen2.5-7B-Instruct"
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
SFT_DATA_PREFIX = "sft"                           # sft_train.parquet + build_stats.json
BENCH_PREFIX = "bench"                            # raw benchmark files (read-only mount)
OUTPUT_PREFIX = "output"                          # read-write mount

# ---------------------------------------------------------------- image
ACR_REGISTRY = "test-acr-business-registry.cn-shanghai.cr.aliyuncs.com"
ACR_REGISTRY_VPC = "test-acr-business-registry-vpc.cn-shanghai.cr.aliyuncs.com"
ACR_INSTANCE_ID = "cri-49hkfmbw85y3jjt4"
ACR_NAMESPACE = "test-llm-compressor"
ACR_REPO = "repo-finetune-electric"
ACR_REPO_ID = "crr-oseap5xj4d4oahdt"
IMAGE_TAG = os.environ.get("FE_IMAGE_TAG", "elec-v1")
IMAGE = f"{ACR_REGISTRY_VPC}/{ACR_NAMESPACE}/{ACR_REPO}:{IMAGE_TAG}"

# ---------------------------------------------------------------- benchmark
# Power / electrical engineering multiple choice, all with published answers.
# Chinese exam items are the core of the metric; the English MMLU subject is a
# third opinion on the same competence. Nothing here appears in any training
# file: build_datasets.py asserts that by question-text dedupe.
BENCH_TASKS = [
    {"name": "ceval_electrical_engineer", "lang": "zh", "dataset": "ceval/ceval-exam",
     "config": "electrical_engineer", "n_fewshot": 5,
     "title": "C-Eval 注册电气工程师"},
    {"name": "cmmlu_electrical_engineering", "lang": "zh", "dataset": "cmmlu",
     "config": "electrical_engineering", "n_fewshot": 5,
     "title": "CMMLU 电气工程"},
    {"name": "mmlu_electrical_engineering", "lang": "en", "dataset": "cais/mmlu",
     "config": "electrical_engineering", "n_fewshot": 5,
     "title": "MMLU electrical engineering"},
]
BENCH_PRIMARY = "ceval_electrical_engineer"
EVAL_MAX_TOKENS = 24
EVAL_SEED = 1234

# ---------------------------------------------------------------- training
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"]
MAX_SEQ_LEN = 1024
SFT_PER_DEVICE_BS = 2
SFT_GRAD_ACCUM = 8
SFT_LR = 1e-4
SFT_EPOCHS = 1.0

GRPO_LR = 1e-5
GRPO_NUM_GENERATIONS = 4
GRPO_MAX_COMPLETION = 320
GRPO_PER_DEVICE_BS = 2
GRPO_GRAD_ACCUM = 4
GRPO_MAX_STEPS = 200
GRPO_SEED = 20261203
# cap on the English MMLU textbook rows folded into SFT, so one auto-generated
# subject cannot dominate the Chinese exam items the benchmark actually scores
MMLU_AUX_CAP = 1500

# ---------------------------------------------------------------- k8s / gpu
K8S_NAMESPACE = "fe"
GPU_INSTANCE_TYPES = ["ecs.gn7t-c16g1.4xlarge"]   # 1x RTX 3090 24G (sm86)
GPU_NODE_SELECTOR = {"aliyun.accelerator/nvidia_name": "NVIDIA-GeForce-RTX-3090"}
CPU_INSTANCE_TYPES = ["ecs.g7.xlarge", "ecs.c7.xlarge", "ecs.g6.xlarge"]


def oss_uri(prefix: str) -> str:
    return f"oss://{OSS_BUCKET}/{prefix}".rstrip("/")


def src_root() -> Path:
    return Path(os.environ.get("FE_ROOT", "/workspace"))