#!/usr/bin/env python3
"""LoRA GRPO fine-tuning on power-domain multiple-choice items (verifiable reward).

Why GRPO and not PPO: the reward is checkable (the gold letter), so no reward
model is needed, and GRPO drops the value head that a 7B model on one 24 GB card
cannot afford.

Two rewards, summed:
  * format  — the completion starts with a standalone A/B/C/D
  * accuracy — that letter equals the gold letter

The prompt set is the *training* half of the exam banks (never the items being
scored), so a gain here is competence, not memorised answers. Training state is
written on every exit path.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

def _bootstrap_path() -> None:
    """See eval/evaluate.py: a ConfigMap mount is symlinked, so resolve() does not
    point at the source root."""
    candidates = [os.environ.get("FE_SRC", "/workspace/src"),
                  str(Path(__file__).resolve().parents[1])]
    for cand in candidates:
        if cand and (Path(cand) / "common").is_dir() and cand not in sys.path:
            sys.path.insert(0, cand)


_bootstrap_path()

from common.bench import parse_letter, render_question  # noqa: E402
from common.config import (GRPO_GRAD_ACCUM, GRPO_LR, GRPO_MAX_COMPLETION,  # noqa: E402
                           GRPO_MAX_STEPS, GRPO_NUM_GENERATIONS, GRPO_PER_DEVICE_BS,
                           GRPO_SEED, LORA_ALPHA, LORA_R, LORA_TARGETS,
                           MODEL_PREFIX, SFT_DATA_PREFIX)
from common.io_utils import fail, log, push_tree, stage_model, write_json  # noqa: E402

SYSTEM = "你是电力与电气工程领域的专家。请阅读题目并只回答正确选项的字母。"


def _text(completion) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        return last.get("content", "") if isinstance(last, dict) else str(last)
    return str(completion)


def reward_format(completions, **kwargs) -> list[float]:
    return [1.0 if parse_letter(_text(c)) else 0.0 for c in completions]


def reward_accuracy(completions, answer=None, **kwargs) -> list[float]:
    gold = answer if answer is not None else kwargs.get("gold", [])
    out = []
    for c, g in zip(completions, gold):
        got = parse_letter(_text(c))
        out.append(1.0 if got is not None and g is not None and got == str(g).upper() else 0.0)
    return out


def build_prompt_dataset(path: str):
    """RL prompt rows: chat turns plus a `gold` column the reward can read."""
    from datasets import load_dataset

    ds = load_dataset("parquet", data_files=path, split="train")

    def to_row(r):
        return {
            "prompt": [{"role": "system", "content": SYSTEM},
                       {"role": "user", "content": render_question(
                           r["question"], [r["A"], r["B"], r["C"], r["D"]], "zh")}],
            "gold": r["answer"],
        }

    return ds.map(to_row, remove_columns=ds.column_names)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=os.environ.get("MODEL_PATH", f"/data/{MODEL_PREFIX}"))
    ap.add_argument("--dataset", default=os.environ.get(
        "DATASET", f"/data/{SFT_DATA_PREFIX}/rl_train.parquet"))
    ap.add_argument("--output-dir", default=os.environ.get("OUTPUT_DIR", "/output/grpo_lora"))
    ap.add_argument("--run-name", default=os.environ.get("RUN_NAME", "grpo_lora"))
    ap.add_argument("--max-steps", type=int, default=int(os.environ.get("MAX_STEPS", GRPO_MAX_STEPS)))
    ap.add_argument("--num-generations", type=int,
                    default=int(os.environ.get("NUM_GENERATIONS", GRPO_NUM_GENERATIONS)))
    ap.add_argument("--max-completion-length", type=int,
                    default=int(os.environ.get("MAX_COMPLETION_LENGTH", GRPO_MAX_COMPLETION)))
    ap.add_argument("--merge", action="store_true",
                    default=os.environ.get("MERGE", "").lower() in ("1", "true", "yes"),
                    help="merge the adapter into the base and save a full checkpoint")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / "status.json"
    started = time.time()
    write_json(status_path, {"run_name": args.run_name, "kind": "grpo_lora",
                             "status": "running", "max_steps": args.max_steps,
                             "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    try:
        import torch
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import GRPOConfig, GRPOTrainer

        log(f"torch {torch.__version__} cuda {torch.version.cuda} "
            f"device {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")
        if not torch.cuda.is_available():
            raise RuntimeError("no CUDA device visible; refusing to run on CPU")

        model_path = stage_model(args.model_path) if str(args.model_path).startswith("/data") \
            else args.model_path
        tok = AutoTokenizer.from_pretrained(model_path)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"       # GRPO samples: left padding keeps positions aligned

        ds = build_prompt_dataset(args.dataset)
        log(f"grpo rows: {len(ds)}")

        # A completion is at most ~6 tokens; 320 leaves room for a short rationale
        # without letting one sample dominate the group's reward variance.
        model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0})

        cfg = GRPOConfig(
            output_dir="/tmp/grpo_out",
            run_name=args.run_name,
            learning_rate=GRPO_LR,
            per_device_train_batch_size=GRPO_PER_DEVICE_BS,
            gradient_accumulation_steps=GRPO_GRAD_ACCUM,
            num_generations=args.num_generations,
            max_completion_length=args.max_completion_length,
            max_steps=args.max_steps,
            logging_steps=1,
            save_strategy="no",
            report_to=[],
            bf16=torch.cuda.is_bf16_supported(),
            fp16=not torch.cuda.is_bf16_supported(),
            gradient_checkpointing=True,
            use_vllm=False,              # sharing one 24 GB card, vLLM cannot coexist
            temperature=1.0,
            seed=GRPO_SEED,
        )
        trainer = GRPOTrainer(
            model=model,
            reward_funcs=[reward_format, reward_accuracy],
            args=cfg,
            train_dataset=ds,
            processing_class=tok,
            peft_config=LoraConfig(
                r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.0,
                target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM"),
        )
        t0 = time.time()
        trainer.train()
        train_time = time.time() - t0
        hist = trainer.state.log_history
        log(f"grpo finished in {train_time:.0f}s: {json.dumps(hist[-1] if hist else {}, default=str)}")

        adapter_dir = Path("/tmp/grpo_out/adapter")
        trainer.model.save_pretrained(str(adapter_dir))
        push_tree(str(adapter_dir), str(out_dir / "adapter"))

        merged_dir = None
        if args.merge:
            log("merging GRPO adapter into base weights")
            merged = trainer.model.merge_and_unload()
            merged_dir = Path("/tmp/grpo_out/merged_model")
            merged.save_pretrained(str(merged_dir), safe_serialization=True, max_shard_size="4GB")
            tok.save_pretrained(str(merged_dir))
            shards = sorted(merged_dir.glob("*.safetensors"))
            log(f"merged: {len(shards)} shard(s) "
                f"{sum(s.stat().st_size for s in shards) / 1e9:.2f} GB")
            if not shards:
                raise RuntimeError("merged GRPO model has no safetensors shards")
            push_tree(str(merged_dir), str(out_dir / "merged_model"))

        write_json(status_path, {
            "run_name": args.run_name, "kind": "grpo_lora", "status": "ok",
            "base_model": model_path, "dataset": args.dataset, "rows": len(ds),
            "max_steps": args.max_steps, "num_generations": args.num_generations,
            "max_completion_length": args.max_completion_length,
            "log_history": hist[-40:],
            "merged_model_dir": str(out_dir / "merged_model") if merged_dir else None,
            "adapter_dir": str(out_dir / "adapter"),
            "train_seconds": round(train_time, 1),
            "elapsed_sec": round(time.time() - started, 1),
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        log("GRPO complete")
        return 0
    except BaseException as exc:                        # noqa: BLE001
        fail(str(status_path), args.run_name, exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())