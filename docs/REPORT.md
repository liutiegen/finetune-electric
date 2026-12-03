# finetune-electric — LoRA SFT + GRPO on the power domain

Model: `Qwen/Qwen2.5-7B-Instruct` (7.66 B params), LoRA r=16 on all seven
attention/MLP projections (40,370,176 trainable = 0.527%).

Two training stages, then one evaluation harness applied identically to every
checkpoint:

    baseline  ──SFT(LoRA)──▶  sft_finetuned  ──GRPO(LoRA)──▶  grpo_finetuned
        │                          │                               │
        └──────────── evaluate.py scores all three ────────────────┘

## Benchmarks (held out — no training script reads these splits)

| task | source | n | full name |
|---|---|---|---|
| `ceval_electrical_engineer` | C-Eval `electrical_engineer` **test** | 339 | 注册电气工程师 |
| `cmmlu_electrical_engineering` | CMMLU `electrical_engineering` **test** | 172 | 电气工程 |
| `mmlu_electrical_engineering` | MMLU `electrical_engineering` **test** | 145 | electrical engineering |

656 items total, 5-shot, greedy decoding, one prompt renderer shared by training
and evaluation (`src/common/bench.py`).

## Results

| run | C-Eval 电气工程师 | CMMLU 电气工程 | MMLU EE | macro | micro |
|---|---|---|---|---|---|
| baseline | 0.6047 | 0.8605 | 0.7172 | 0.7275 | 0.6966 |
| after SFT (LoRA) | **0.6342** | 0.8605 | 0.7034 | **0.7327** | **0.7088** |
| after SFT + GRPO | 0.6313 | 0.8605 | 0.7034 | 0.7317 | 0.7073 |

Delta baseline → SFT+GRPO on the primary task: **+2.65 pp** (z=0.711, p=0.477,
within noise at n=339). SFT alone reached +2.95 pp. Micro over all 656 items:
+1.07 pp (p=0.673).

**Honest reading.** The direction is consistently positive on the Chinese
professional-exam task the training data targets, and flat on CMMLU (which the
base model already answers at 0.86 — near the 4-way ceiling of what a 5-shot
MCQ can measure). It is *not* statistically significant at this sample size:
with n=339 the 95% interval on a 2.65 pp shift is roughly ±7 pp. Reporting this
as "the model got better" would be over-claiming; `src/eval/compare.py` refuses
to print anything else.

**GRPO did not add to SFT** (0.6342 → 0.6313, i.e. −0.29 pp, noise). The training
log shows why: `frac_reward_zero_std = 1` on roughly half the steps — the SFT
model already answers all `num_generations=4` samples correctly on those prompts,
so the group advantage is exactly zero and no gradient flows. GRPO needs prompts
the policy gets *sometimes right*, and a 570-item bank that SFT has already
saturated provides few. Fixing this needs harder prompts (multi-step numerical
power-flow items), not more steps.

## What the training did to the model

- SFT supervision check: 3 of 95 label positions unmasked — the loss covers only
  the answer letter, not the question stem. (Full-sequence loss here would train
  the model to reproduce the prompt.)
- Adapter 161 MB each stage, merged checkpoints 15.23 GB (4 shards).
- GRPO reward: format 1.0 on every step (the completion is always a bare letter),
  accuracy reward oscillating 0.375–1.0 as the prompt bank varies.

## Layout

    src/common/       config (single source of truth), MCQ render/parse, io helpers
    src/datasets/     build_datasets.py — builder + leakage audit (runs on control host)
    src/finetune/     train_sft.py (SFTTrainer), train_grpo.py (GRPOTrainer)
    src/eval/         evaluate.py (one path for all checkpoints), compare.py (z-test)
    src/run_pipeline.py  baseline → sft → sft_eval → grpo → grpo_eval → compare
    src/entrypoint.py    probe (imports + config construction + input existence)
    src/docker/       Dockerfile (vLLM base + trl/peft/transformers pins)
    scripts/          stage0_check, stage2_build, stage3a_cluster, stage3b_run,
                      run_src, teardown
    artifacts/        build records, comparison.json, per-run results
    checklists/       one markdown checklist per stage

## Reproduce

    bash scripts/stage0_check.sh            # env/resources/pre-checks, read-only
    bash scripts/stage2_build.sh            # ACR image build (needs pushed commit)
    bash scripts/stage3a_cluster.sh         # cluster + pools at 0 nodes
    bash scripts/stage3b_run.sh             # volumes, CPU probe, GPU node, pipeline
    bash scripts/teardown.sh                # release everything

Artifacts land in `oss://bucket-finetune-electric/output/`.