#!/usr/bin/env python3
"""LoRA supervised fine-tuning of Qwen2.5-7B-Instruct on the power-domain set.

Design points that are easy to get wrong, each with the failure it prevents:

  * LoRA targets are resolved against named_modules() and asserted non-empty.
    peft accepts an empty target list and then "trains" an inert adapter, so the
    fine-tuned checkpoint is byte-identical in behaviour to the base model.
  * With assistant_only_loss the loss must only cover the assistant turn. A silent
    fallback to full-sequence loss trains the model to reproduce the prompt, which
    on this dataset (long question stem, one-letter answer) is catastrophic: it
    teaches the model to emit question text instead of a letter.
  * The adapter is saved BEFORE merge_and_unload(). After merging the object is no
    longer a PeftModel, and save_pretrained writes a whole 7B checkpoint.
  * Everything is written to local disk first, then copied into the ossfs mount:
    save_pretrained over ossfs does thousands of small renames.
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

from common.config import (LORA_ALPHA, LORA_DROPOUT, LORA_R, LORA_TARGETS,  # noqa: E402
                           MAX_SEQ_LEN, MODEL_PREFIX, SFT_DATA_PREFIX,
                           SFT_EPOCHS, SFT_GRAD_ACCUM, SFT_LR, SFT_PER_DEVICE_BS)
from common.io_utils import fail, log, push_tree, stage_model, write_json  # noqa: E402


def resolve_target_modules(model) -> list[str]:
    """Verify LoRA will actually inject into this architecture."""
    present = {name.split(".")[-1] for name, _ in model.named_modules()}
    resolved = [m for m in LORA_TARGETS if m in present]
    if not resolved:
        raise RuntimeError(
            "no LoRA target module found; refusing to train an inert adapter "
            f"(looked for {LORA_TARGETS}; module suffixes present: {sorted(present)[:40]})")
    return resolved


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=os.environ.get("MODEL_PATH", f"/data/{MODEL_PREFIX}"))
    ap.add_argument("--dataset", default=os.environ.get(
        "DATASET", f"/data/{SFT_DATA_PREFIX}/sft_train.parquet"))
    ap.add_argument("--output-dir", default=os.environ.get("OUTPUT_DIR", "/output/sft_lora"))
    ap.add_argument("--run-name", default=os.environ.get("RUN_NAME", "sft_lora"))
    ap.add_argument("--max-steps", type=int, default=int(os.environ.get("MAX_STEPS", "-1")))
    ap.add_argument("--epochs", type=float, default=float(os.environ.get("EPOCHS", SFT_EPOCHS)))
    ap.add_argument("--lr", type=float, default=float(os.environ.get("LR", SFT_LR)))
    ap.add_argument("--skip-merge", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / "status.json"
    started = time.time()
    write_json(status_path, {"run_name": args.run_name, "kind": "sft_lora",
                             "status": "running",
                             "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import SFTConfig, SFTTrainer

        log(f"torch {torch.__version__} cuda {torch.version.cuda} "
            f"device {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")
        if not torch.cuda.is_available():
            raise RuntimeError("no CUDA device visible; refusing to run on CPU")

        model_path = stage_model(args.model_path) if str(args.model_path).startswith("/data") \
            else args.model_path
        tok = AutoTokenizer.from_pretrained(model_path)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        ds = load_dataset("parquet", data_files=args.dataset, split="train")
        ds = ds.map(lambda r: {"messages": json.loads(r["messages"])},
                    remove_columns=[c for c in ds.column_names if c != "qid"])
        log(f"train rows: {len(ds)} | sample: {json.dumps(ds[0]['messages'], ensure_ascii=False)[:300]}")

        model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map={"": 0} if torch.cuda.is_available() else None)
        targets = resolve_target_modules(model)
        log(f"lora targets: {targets}")

        model = get_peft_model(model, LoraConfig(
            r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
            target_modules=targets, bias="none", task_type="CAUSAL_LM"))
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        ratio = trainable / total
        log(f"trainable params: {trainable:,} / {total:,} ({ratio:.3%})")
        if trainable == 0:
            raise RuntimeError("trainable parameter count is zero: adapter is inert")
        if ratio > 0.5:
            raise RuntimeError(f"trainable ratio {ratio:.1%} suggests peft wrapped the base "
                               "model instead of injecting adapters")

        local_out = Path("/tmp/sft_out")
        local_out.mkdir(parents=True, exist_ok=True)
        cfg = SFTConfig(
            output_dir=str(local_out / "checkpoints"),
            run_name=args.run_name,
            per_device_train_batch_size=SFT_PER_DEVICE_BS,
            gradient_accumulation_steps=SFT_GRAD_ACCUM,
            learning_rate=args.lr,
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            # trl 1.19's SFTConfig has no warmup_ratio; passing it raises TypeError
            # at construction, i.e. before any training step. `warmup_steps` with a
            # float in [0,1) is the ratio form transformers 5.x accepts.
            warmup_steps=0.03,
            lr_scheduler_type="cosine",
            logging_steps=5,
            save_strategy="no",
            report_to=[],
            bf16=torch.cuda.is_bf16_supported(),
            fp16=not torch.cuda.is_bf16_supported(),
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            max_length=MAX_SEQ_LEN,
            packing=False,
            # only the assistant turn contributes to the loss
            assistant_only_loss=True,
            seed=42,
            dataloader_num_workers=2,
        )
        trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok)

        t0 = time.time()
        trainer.train()
        train_time = time.time() - t0
        hist = trainer.state.log_history
        metrics = {k: v for k, v in hist[-1].items()} if hist else {}
        log(f"train finished in {train_time:.0f}s: {json.dumps(metrics, default=str)}")

        # Prove assistant-only masking took effect instead of trusting the flag.
        sample = trainer.train_dataset[0]
        labels = sample.get("labels")
        if labels is None:
            log("WARNING: no labels column; cannot prove assistant-only masking")
        else:
            sup = sum(1 for x in labels if x != -100)
            log(f"supervision check: {sup}/{len(labels)} non-masked label positions")
            if sup == 0:
                raise RuntimeError("every label is masked: nothing would be learned")
            if sup / len(labels) > 0.9:
                raise RuntimeError(f"{sup}/{len(labels)} labels unmasked: assistant_only_loss "
                                   "did not restrict supervision to the assistant turn")

        adapter_dir = local_out / "adapter"
        trainer.model.save_pretrained(str(adapter_dir))
        adapter_size = sum(f.stat().st_size for f in adapter_dir.glob("*.safetensors"))
        log(f"adapter: {adapter_size} bytes")
        if adapter_size == 0:
            raise RuntimeError("adapter_model.safetensors is empty")

        merged_dir = None
        if not args.skip_merge:
            log("merging adapter into base weights")
            merged = trainer.model.merge_and_unload()
            merged_dir = local_out / "merged_model"
            merged.save_pretrained(str(merged_dir), safe_serialization=True,
                                   max_shard_size="4GB")
            tok.save_pretrained(str(merged_dir))
            shards = sorted(merged_dir.glob("*.safetensors"))
            size_gb = sum(s.stat().st_size for s in shards) / 1e9
            log(f"merged model: {len(shards)} shard(s) {size_gb:.2f} GB")
            if not shards:
                raise RuntimeError("merged model has no safetensors shards")

        push_tree(str(adapter_dir), str(out_dir / "adapter"))
        if merged_dir is not None:
            push_tree(str(merged_dir), str(out_dir / "merged_model"))

        write_json(status_path, {
            "run_name": args.run_name, "kind": "sft_lora", "status": "ok",
            "base_model": model_path, "dataset": args.dataset, "rows": len(ds),
            "train_metrics": metrics, "trainable_params": trainable,
            "total_params": total, "trainable_ratio": round(ratio, 6),
            "lora_targets": targets,
            "lora": {"r": LORA_R, "alpha": LORA_ALPHA, "dropout": LORA_DROPOUT},
            "merged_model_dir": str(out_dir / "merged_model") if merged_dir else None,
            "adapter_dir": str(out_dir / "adapter"),
            "train_seconds": round(train_time, 1),
            "elapsed_sec": round(time.time() - started, 1),
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        log("SFT complete")
        return 0
    except BaseException as exc:                        # noqa: BLE001
        fail(str(status_path), args.run_name, exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())