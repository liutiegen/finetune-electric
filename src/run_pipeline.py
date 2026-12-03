#!/usr/bin/env python3
"""Drive baseline -> SFT -> SFT eval -> GRPO -> GRPO eval -> compare in one Pod.

Why one Pod instead of five Jobs: each Job needs its own GPU node to schedule and
a GPU instance bills whether or not a Pod is on it. One container running the
phases sequentially means exactly one GPU node exists for exactly the length of
the sequence, and a mid-way failure stops everything immediately instead of
leaving queued Jobs behind.

Every phase is idempotent w.r.t. what already exists under /output, so a rerun
after a fix costs only the phases that did not finish.

Exit codes: 10 baseline, 11 sft, 12 sft-eval, 13 grpo, 14 grpo-eval, 15 compare.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

SRC = Path("/workspace/src")
if (SRC / "common").is_dir() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from common.config import BENCH_TASKS, MODEL_PREFIX  # noqa: E402
from common.io_utils import log, write_json  # noqa: E402

SRC = Path("/workspace/src")
STATE = Path("/output/pipeline_state.json")
BASE_MODEL = f"/data/{MODEL_PREFIX}"

PHASES = [
    ("baseline", 10, "eval/evaluate.py", {
        "LABEL": "baseline", "OUT_DIR": "/output/baseline",
        "MODEL_PATH": BASE_MODEL,
    }),
    ("sft", 11, "finetune/train_sft.py", {
        "RUN_NAME": "sft_lora", "OUTPUT_DIR": "/output/sft_lora",
        "MODEL_PATH": BASE_MODEL,
        # SFT starts from the base model; the previous run's merged weights must
        # not be picked up, or the second SFT would train on top of the first.
        "MAX_STEPS": os.environ.get("SFT_MAX_STEPS", "-1"),
    }),
    ("sft_eval", 12, "eval/evaluate.py", {
        "LABEL": "sft_finetuned", "OUT_DIR": "/output/sft_finetuned",
        "MODEL_PATH": "/output/sft_lora/merged_model",
    }),
    ("grpo", 13, "finetune/train_grpo.py", {
        "RUN_NAME": "grpo_lora", "OUTPUT_DIR": "/output/grpo_lora",
        # RL continues from the SFT checkpoint: it refines the answer-format
        # behaviour that SFT establishes, using a verifiable reward.
        "MODEL_PATH": "/output/sft_lora/merged_model",
        "MAX_STEPS": os.environ.get("GRPO_MAX_STEPS", "200"),
        "MERGE": "1",
    }),
    ("grpo_eval", 14, "eval/evaluate.py", {
        "LABEL": "grpo_finetuned", "OUT_DIR": "/output/grpo_finetuned",
        "MODEL_PATH": "/output/grpo_lora/merged_model",
    }),
    ("compare", 15, "eval/compare.py", {}),
]


def record(phase: str, status: str, **extra) -> None:
    state = {}
    if STATE.exists():
        try:
            state = json.loads(STATE.read_text())
        except json.JSONDecodeError:
            state = {}
    state.setdefault("phases", {})[phase] = {
        "status": status, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **extra}
    write_json(STATE, state)


def main() -> int:
    only = {p.strip() for p in (os.environ.get("PHASES") or "").split(",") if p.strip()}
    started = time.time()
    record("pipeline", "running",
           started_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           phases_requested=sorted(only) or "all")

    for name, code, script, extra_env in PHASES:
        if only and name not in only:
            log(f"skip {name} (PHASES={sorted(only)})")
            continue
        if name == "compare":
            # compare needs two eval runs; default is baseline vs the last stage
            if only and "compare" in only:
                pass
        env = {**os.environ, **extra_env}
        if name == "compare":
            argv = [sys.executable, str(SRC / script),
                    "--before", "/output/baseline/results.json",
                    "--after", env.get("COMPARE_AFTER", "/output/grpo_finetuned/results.json"),
                    "--compare", "/output/comparison.json",
                    "--check", env.get("COMPARE_CHECK", "/output/sft_finetuned/results.json")]
        else:
            argv = [sys.executable, str(SRC / script)]
        log(f"===== phase {name}: {script} =====")
        log("env: " + json.dumps({k: v for k, v in extra_env.items()}))
        t0 = time.time()
        proc = subprocess.run(argv, env=env, cwd="/workspace")
        elapsed = round(time.time() - t0, 1)
        if proc.returncode != 0:
            record(name, "failed", rc=proc.returncode, elapsed_sec=elapsed)
            record("pipeline", "failed", failed_phase=name, rc=proc.returncode,
                   elapsed_sec=round(time.time() - started, 1))
            log(f"phase {name} FAILED rc={proc.returncode} after {elapsed}s; stopping")
            return code
        record(name, "ok", elapsed_sec=elapsed)
        log(f"phase {name} ok in {elapsed}s")

    # a phase subset must not mark the pipeline complete
    status = "ok" if not only else "partial"
    record("pipeline", status, elapsed_sec=round(time.time() - started, 1),
           phases_run=sorted(only) if only else [p[0] for p in PHASES])
    log(f"pipeline {status} in {round(time.time() - started, 1)}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())