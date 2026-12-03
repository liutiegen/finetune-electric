#!/usr/bin/env python3
"""Import probe + environment assertion. Runs on a CPU pod before any GPU node.

Every failure this catches would otherwise surface after a GPU node is already
billing: a library that cannot import, a class that moved (lm_eval's vLLM backend
class is `VLLM`, not `VLLMModel`), a dataset file that is not where the pipeline
expects it.

  MODE=probe          import + config assertions only
  MODE=baseline|sft|grpo|sft_eval|grpo_eval|pipeline
                      dispatch to the matching script
"""
from __future__ import annotations

import importlib
import os
import runpy
import sys
from pathlib import Path

ROOT = Path("/workspace/src")
sys.path.insert(0, str(ROOT))

MODES = {
    "baseline": ("eval/evaluate.py", {"LABEL": "baseline", "OUT_DIR": "/output/baseline",
                                      "MODEL_PATH": "/data/model/Qwen2.5-7B-Instruct"}),
    "sft": ("finetune/train_sft.py", {}),
    "grpo": ("finetune/train_grpo.py", {}),
    "sft_eval": ("eval/evaluate.py", {"LABEL": "sft_finetuned",
                                      "OUT_DIR": "/output/sft_finetuned",
                                      "MODEL_PATH": "/output/sft_lora/merged_model"}),
    "grpo_eval": ("eval/evaluate.py", {"LABEL": "grpo_finetuned",
                                       "OUT_DIR": "/output/grpo_finetuned",
                                       "MODEL_PATH": "/output/grpo_lora/merged_model"}),
    "compare": ("eval/compare.py", {}),
    "pipeline": ("run_pipeline.py", {}),
}

CHECKS = [
    ("torch", None), ("transformers", "AutoTokenizer"), ("accelerate", None),
    ("datasets", "load_dataset"), ("peft", "LoraConfig"), ("peft", "PeftModel"),
    ("trl", "SFTTrainer"), ("trl", "SFTConfig"), ("trl", "GRPOConfig"),
    ("trl", "GRPOTrainer"), ("vllm", "LLM"), ("pyarrow.parquet", "read_table"),
]


def probe() -> int:
    failures = []
    for mod, attr in CHECKS:
        try:
            m = importlib.import_module(mod)
            if attr:
                getattr(m, attr)
            print(f"OK   {mod}{'.' + attr if attr else ''}", flush=True)
        except Exception as exc:                        # noqa: BLE001
            failures.append(f"{mod}{'.' + attr if attr else ''}: {type(exc).__name__}: {exc}")
            print(f"FAIL {mod}{'.' + attr if attr else ''}: {type(exc).__name__}: {exc}",
                  flush=True)

    # the project's own contract must import cleanly too
    try:
        from common.bench import parse_letter, render_question
        from common.config import BENCH_TASKS, MODEL_PREFIX
        print(f"OK   project config: {len(BENCH_TASKS)} bench tasks, model prefix={MODEL_PREFIX}")
        # prompt shape must be what the training data was rendered with
        q = render_question("测试题", ["甲", "乙", "丙", "丁"], "zh")
        assert q.endswith("答案："), q[-12:]
        assert parse_letter(" B") == "B"
        assert parse_letter("答案：C") == "C"
        assert parse_letter("我不确定") is None
        print("OK   prompt rendering + answer parsing", flush=True)
    except Exception as exc:                            # noqa: BLE001
        failures.append(f"project contract: {type(exc).__name__}: {exc}")
        print(f"FAIL project contract: {type(exc).__name__}: {exc}", flush=True)

    # Constructing the *config objects* is where signature drift bites: a field
    # that trl/transformers renamed raises TypeError before any training step, but
    # only once a GPU node is already billing (warmup_ratio -> warmup_steps cost
    # one such cycle). These constructors allocate no GPU memory, so exercising
    # them here is free.
    try:
        from trl import GRPOConfig, SFTConfig

        from common.config import (GRPO_GRAD_ACCUM, GRPO_LR, GRPO_MAX_COMPLETION,
                                   GRPO_NUM_GENERATIONS, GRPO_PER_DEVICE_BS, GRPO_SEED,
                                   LORA_ALPHA, LORA_R, LORA_TARGETS, MAX_SEQ_LEN,
                                   SFT_GRAD_ACCUM, SFT_LR, SFT_PER_DEVICE_BS)
        sft_cfg = SFTConfig(
            output_dir="/tmp/probe/sft", per_device_train_batch_size=SFT_PER_DEVICE_BS,
            gradient_accumulation_steps=SFT_GRAD_ACCUM, learning_rate=SFT_LR,
            num_train_epochs=1.0, max_steps=-1, warmup_steps=0.03,
            lr_scheduler_type="cosine", save_strategy="no", report_to=[],
            # this probe pod has no GPU, and TrainingArguments rejects bf16=True
            # without one. Keep every other kwarg identical to the training run so
            # the signature is still what gets checked; only the precision flag and
            # the target device differ.
            bf16=False, use_cpu=True,
            gradient_checkpointing=False,
            max_length=MAX_SEQ_LEN, packing=False, assistant_only_loss=True)
        grpo_cfg = GRPOConfig(
            output_dir="/tmp/probe/grpo", learning_rate=GRPO_LR,
            per_device_train_batch_size=GRPO_PER_DEVICE_BS,
            gradient_accumulation_steps=GRPO_GRAD_ACCUM,
            num_generations=GRPO_NUM_GENERATIONS,
            max_completion_length=GRPO_MAX_COMPLETION, max_steps=1,
            save_strategy="no", report_to=[], bf16=False, use_cpu=True,
            gradient_checkpointing=False,
            use_vllm=False, temperature=1.0, seed=GRPO_SEED)
        assert getattr(sft_cfg, "assistant_only_loss", False), "assistant_only_loss was not accepted"
        print("OK   SFTConfig/GRPOConfig construct with the pipeline's exact kwargs",
              flush=True)

        from peft import LoraConfig
        LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.0,
                   target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM")
        print("OK   LoraConfig constructs", flush=True)
    except Exception as exc:                            # noqa: BLE001
        failures.append(f"trainer config construction: {type(exc).__name__}: {exc}")
        print(f"FAIL trainer config construction: {type(exc).__name__}: {exc}", flush=True)

    # every input the pipeline will read must exist before a GPU node comes up
    for path in ("/data/model/Qwen2.5-7B-Instruct/config.json",
                 "/data/bench/ceval_electrical_engineer/test.parquet",
                 "/data/bench/cmmlu_electrical_engineering/test.parquet",
                 "/data/bench/mmlu_electrical_engineering/test.parquet",
                 "/data/sft/sft_train.parquet",
                 "/data/sft/rl_train.parquet"):
        p = Path(path)
        if p.exists() and p.stat().st_size > 0:
            print(f"OK   input {path} ({p.stat().st_size} B)", flush=True)
        else:
            failures.append(f"missing input {path}")
            print(f"FAIL missing input {path}", flush=True)

    try:
        import torch
        print(f"torch={torch.__version__} cuda_available={torch.cuda.is_available()} "
              f"cuda={torch.version.cuda}", flush=True)
        if torch.cuda.is_available():
            cap = torch.cuda.get_device_capability(0)
            print(f"gpu={torch.cuda.get_device_name(0)} sm{cap[0]}{cap[1]} "
                  f"bf16={torch.cuda.is_bf16_supported()} "
                  f"vram={torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB",
                  flush=True)
    except Exception as exc:                            # noqa: BLE001
        failures.append(f"torch probe: {exc}")

    print("PROBE_RESULT:" + ("FAIL" if failures else "PASS"), flush=True)
    for f in failures:
        print("  - " + f, flush=True)
    return 1 if failures else 0


def main() -> int:
    mode = os.environ.get("MODE", "probe").strip().lower()
    if mode == "probe":
        return probe()
    if mode not in MODES:
        print(f"unknown MODE={mode}; expected one of probe/{'/'.join(MODES)}", file=sys.stderr)
        return 2
    script, env = MODES[mode]
    os.environ.update({k: str(v) for k, v in env.items()})
    sys.argv = [str(ROOT / script)]
    runpy.run_path(str(ROOT / script), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())