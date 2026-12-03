#!/usr/bin/env python3
"""Score any checkpoint on the three power-domain MCQ benchmarks, one code path.

Baseline and post-training runs differ only in MODEL_PATH, which is what makes
the before/after delta a property of the weights rather than of two different
harnesses. Greedy decoding, fixed prompt rendering (common/bench.py), fixed seed.

Backend: vLLM with continuous batching (a 656-item 4-way MCQ sweep finishes in
well under a minute on one card), falling back to plain transformers generation
if vLLM cannot initialise. The backend actually used is recorded in the result.

Metric: accuracy over each task's test split, plus a 5-shot flag; stderr is the
binomial standard error sqrt(p(1-p)/n), which is the honest denominator here --
single-sample-per-item, no resampling.

Usage:
  MODEL_PATH=/data/model/Qwen2.5-7B-Instruct LABEL=baseline OUT_DIR=/output/baseline \
    python3 src/eval/evaluate.py
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

def _bootstrap_path() -> None:
    """Put this project's src/ on sys.path regardless of how the file was reached.

    A ConfigMap-mounted tree is symlinked (..data/..2026_..), so
    Path(__file__).resolve() lands inside the mount's internal directory and
    parents[1] is NOT the source root -- importing `common` then fails with
    ModuleNotFoundError. Prefer the fixed in-container root and keep the computed
    one as a fallback for running straight from a checkout.
    """
    candidates = [os.environ.get("FE_SRC", "/workspace/src"),
                  str(Path(__file__).resolve().parents[1])]
    for cand in candidates:
        if cand and (Path(cand) / "common").is_dir() and cand not in sys.path:
            sys.path.insert(0, cand)


_bootstrap_path()

from common.bench import parse_letter, render_question  # noqa: E402
from common.config import (BENCH_PREFIX, BENCH_PRIMARY, BENCH_TASKS,  # noqa: E402
                           EVAL_MAX_TOKENS, MODEL_PREFIX)
from common.io_utils import fail, log, read_json, stage_model, stage_dir, write_json  # noqa: E402

# task name in BENCH_TASKS -> (family, subject) so file names stay explicit
FILE_MAP = {
    "ceval_electrical_engineer": ("ceval", "ceval_electrical_engineer"),
    "cmmlu_electrical_engineering": ("cmmlu", "cmmlu_electrical_engineering"),
    "mmlu_electrical_engineering": ("mmlu", "mmlu_electrical_engineering"),
}


def load_task(bench_root: Path, name: str, lang: str, fewshot: int) -> list[dict]:
    """Read a task's dev (few-shot pool) and test (scored) parquet files."""
    _, stem = FILE_MAP[name]
    import pyarrow.parquet as pq

    base = bench_root / stem
    test = pq.read_table(base / "test.parquet").to_pylist()
    dev = pq.read_table(base / "dev.parquet").to_pylist() if (base / "dev.parquet").exists() else []

    prompts = []
    for i, r in enumerate(test):
        prefix = ""
        # few-shot demonstrations from dev, exactly the items lm-eval would use
        for d in dev[:fewshot]:
            prefix += (render_question(d["question"], [d["A"], d["B"], d["C"], d["D"]], lang)
                       + f" {d['answer']}\n\n")
        prompts.append({
            "qid": r["qid"],
            "prompt": prefix + render_question(r["question"], [r["A"], r["B"], r["C"], r["D"]], lang),
            "gold": r["answer"],
        })
    return prompts


def build_chat_prompts(tok, rows: list[dict], lang: str) -> list[str]:
    system = ("你是电力与电气工程领域的专家。请阅读题目并只回答正确选项的字母。" if lang == "zh"
              else "You are an expert in electrical engineering. Reply with only the letter "
                   "of the correct option.")
    out = []
    for r in rows:
        msgs = [{"role": "system", "content": system},
                {"role": "user", "content": r["prompt"]}]
        out.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    return out


def generate_vllm(model_path: str, texts: list[str]) -> list[str]:
    from vllm import LLM, SamplingParams

    llm = LLM(model=model_path, dtype="bfloat16", gpu_memory_utilization=0.85,
              max_model_len=2048, tensor_parallel_size=1, enforce_eager=False,
              trust_remote_code=False, disable_log_stats=True)
    params = SamplingParams(temperature=0.0, max_tokens=EVAL_MAX_TOKENS, n=1)
    outs = llm.generate(texts, params)
    return [o.outputs[0].text for o in outs]


def generate_hf(model_path: str, texts: list[str], tok) -> list[str]:
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    model.eval()
    outs = []
    tok.padding_side = "left"
    for i in range(0, len(texts), 8):
        batch = texts[i:i + 8]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                  max_length=1536).to(model.device)
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=EVAL_MAX_TOKENS, do_sample=False,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        dec = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        outs.extend(dec)
    return outs


def stderr_binom(p: float, n: int) -> float:
    return math.sqrt(max(p * (1 - p), 0.0) / n) if n else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.environ.get("OUT_DIR", "/output/baseline"))
    ap.add_argument("--label", default=os.environ.get("LABEL", "baseline"))
    ap.add_argument("--model-path", default=os.environ.get("MODEL_PATH", f"/data/{MODEL_PREFIX}"))
    ap.add_argument("--bench-root", default=os.environ.get("BENCH_ROOT", f"/data/{BENCH_PREFIX}"))
    ap.add_argument("--backend", default=os.environ.get("BACKEND", "auto"),
                    choices=["auto", "vllm", "hf"])
    ap.add_argument("--fewshot", type=int, default=int(os.environ.get("FEWSHOT", "5")))
    ap.add_argument("--limit", type=int, default=int(os.environ.get("LIMIT", "0")) or None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / "eval_status.json"
    started = time.time()
    write_json(status_path, {"label": args.label, "model_path": args.model_path,
                             "status": "running", "fewshot": args.fewshot,
                             "backend": None,
                             "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    try:
        import torch
        from transformers import AutoTokenizer

        log(f"torch {torch.__version__} cuda {torch.version.cuda} "
            f"device {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")
        if not torch.cuda.is_available():
            raise RuntimeError("no CUDA device visible; refusing to run a GPU eval on CPU")

        # ossfs mount -> local disk: tokenizer/model reads over ossfs are network
        # round trips per stat, and vLLM reloads the config several times.
        model_path = stage_model(args.model_path) if str(args.model_path).startswith("/data") \
            else args.model_path
        bench_root = Path(args.bench_root)
        if str(bench_root).startswith("/data"):
            bench_root = Path(stage_dir(str(bench_root), "/tmp/bench"))
        log(f"model {model_path} | bench {bench_root}")

        tok = AutoTokenizer.from_pretrained(model_path)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        results, per_item = {}, {}
        for task in BENCH_TASKS:
            rows = load_task(bench_root, task["name"], task["lang"], args.fewshot)
            if args.limit:
                rows = rows[:args.limit]
            texts = build_chat_prompts(tok, rows, task["lang"])

            completions, backend = None, args.backend
            for attempt in ("vllm", "hf"):
                if args.backend not in ("auto", attempt):
                    continue
                try:
                    t0 = time.time()
                    completions = (generate_vllm(model_path, texts) if attempt == "vllm"
                                   else generate_hf(model_path, texts, tok))
                    backend = attempt
                    log(f"{task['name']}: {len(texts)} items via {attempt} "
                        f"in {time.time() - t0:.0f}s")
                    break
                except Exception as exc:                # noqa: BLE001
                    log(f"{task['name']}: {attempt} backend failed "
                        f"({type(exc).__name__}: {str(exc)[:300]})")
                    if args.backend != "auto":
                        raise
            if completions is None:
                raise RuntimeError(f"both backends failed for {task['name']}")

            correct, unparsed, items = 0, 0, []
            for row, comp in zip(rows, completions):
                got = parse_letter(comp)
                ok = got == row["gold"]
                correct += ok
                unparsed += got is None
                items.append({"qid": row["qid"], "gold": row["gold"], "pred": got,
                              "correct": ok, "completion": comp[:200]})
            n = len(items)
            acc = correct / n if n else 0.0
            results[task["name"]] = {
                "title": task["title"], "lang": task["lang"], "n": n,
                "correct": correct, "acc": round(acc, 6),
                "stderr": round(stderr_binom(acc, n), 6),
                "unparsed": unparsed, "backend": backend, "fewshot": args.fewshot,
            }
            per_item[task["name"]] = items
            log(f"{task['name']}: acc={acc:.4f} ± {stderr_binom(acc, n):.4f} "
                f"({correct}/{n}), unparsed={unparsed}")

        tasks = [t["name"] for t in BENCH_TASKS]
        macro = sum(results[t]["acc"] for t in tasks) / len(tasks)
        n_all = sum(results[t]["n"] for t in tasks)
        c_all = sum(results[t]["correct"] for t in tasks)
        summary = {
            "label": args.label, "model_path": model_path, "status": "ok",
            "backend": results[tasks[0]]["backend"],
            "fewshot": args.fewshot,
            "primary_task": BENCH_PRIMARY,
            "primary_acc": results[BENCH_PRIMARY]["acc"],
            "macro_acc": round(macro, 6),
            "micro_acc": round(c_all / n_all, 6) if n_all else 0.0,
            "n_items": n_all,
            "tasks": results,
            "elapsed_sec": round(time.time() - started, 1),
            "started_at": read_json(status_path, {}).get("started_at"),
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        write_json(out_dir / "results.json", summary)
        write_json(out_dir / "predictions.json", per_item)
        write_json(status_path, summary)
        log(f"SUMMARY {args.label}: primary={results[BENCH_PRIMARY]['acc']:.4f} "
            f"macro={macro:.4f} micro={c_all / n_all:.4f}")
        return 0
    except BaseException as exc:                        # noqa: BLE001
        fail(str(status_path), args.label, exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())