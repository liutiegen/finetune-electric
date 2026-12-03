# Checklist - stage0 (environment / resources / pre-checks)

generated: 2026-12-03T14:35:36Z

- PASS | cli: git
- PASS | cli: uv
- PASS | cli: ossutil
- PASS | cli: gh
- PASS | cli: aliyun
- PASS | cli: kubectl
- PASS | cli: jq
- PASS | cli: python3
- PASS | cli: bc
- PASS | cli: openssl
- PASS | cli: curl
- PASS | cli: unzip
- PASS | aliyun profile default: valid=| region=|
- PASS | resource group rg-aek62v7zhc2g5wy (rg-task-train-electric)
- PASS | acr repo test-llm-compressor/repo-finetune-electric id=crr-oseap5xj4d4oahdt
- PASS | source binding: https://github.com/liutiegen/finetune-electric
- PASS | artifact-subscription rule with source docker.m.daocloud.io
- PASS | base image test-llm-compressor/test:v0.34.0 present (vLLM + torch base)
- PASS | OSS bucket bucket-finetune-electric reachable
- PASS | ~/.ossutilconfig present
- PASS | oss input model/Qwen2.5-7B-Instruct/config.json
- PASS | oss input sft/sft_train.parquet
- PASS | oss input sft/rl_train.parquet
- PASS | oss input bench/ceval_electrical_engineer/test.parquet
- PASS | oss input bench/cmmlu_electrical_engineering/test.parquet
- PASS | oss input bench/mmlu_electrical_engineering/test.parquet
- PASS | github repo liutiegen/finetune-electric (isEmpty=true)
- PASS | GPU stock cn-shanghai-n: ecs.gn7t-c16g1.4xlarge
- PASS | account balance 162.32 CNY
- PASS | ACR repo crr-oseap5xj4d4oahdt exists (user provisioned)
- PASS | GitHub liutiegen/finetune-electric bound to that ACR repo (user provisioned)

## Summary

- passed: 31
- failed: 0

**STAGE0 PASSED**
