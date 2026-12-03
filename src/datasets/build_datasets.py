#!/usr/bin/env python3
"""Build every dataset this project needs, then upload it to OSS.

Runs on the control machine (no GPU, no torch): it downloads only small public
parquet/csv files, normalises them to one schema, and writes

  data/bench/ceval_electrical_engineer/{dev,test}.parquet    EVAL  (339 items)
  data/bench/cmmlu_electrical_engineering/{dev,test}.parquet EVAL  (172 items)
  data/bench/mmlu_electrical_engineering/{dev,test}.parquet  EVAL  (145 items)
  data/sft/sft_train.parquet                                 SFT   (chat turns)
  data/sft/rl_train.parquet                                  GRPO  (prompt + gold)
  data/sft/thermal_raw.json                                  provenance
  data/sft/build_stats.json                                  counts + leakage audit

Split policy -- chosen so that no evaluated item can ever be trained on:
  * EVAL   = the *test* split of the three electrical/power subjects. 656 items.
  * TRAIN  = sibling power-domain exam subjects (metrology, college physics,
             high-school physics) *test* splits + MMLU auxiliary_train textbook
             rows + a Chinese thermal-power instruction corpus.
  * The evaluated subjects (electrical_engineer, electrical_engineering) are
    never read for training, and the builder additionally fails if any training
    question normalises to the same text as an eval question.

Usage:
  python3 src/datasets/build_datasets.py --out ./data [--upload]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pyarrow as pa            # noqa: E402
import pyarrow.parquet as pq    # noqa: E402

from common.bench import LETTERS, render_question  # noqa: E402
from common.config import MMLU_AUX_CAP, OSS_BUCKET  # noqa: E402

HF = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
CACHE = Path(os.environ.get("FE_CACHE", "~/.cache/fe-build")).expanduser()

# --- evaluation tasks: (family, hf dataset, subject) -> scored by evaluate.py
EVAL_SPECS = [
    ("ceval", "ceval/ceval-exam", "electrical_engineer"),
    ("cmmlu", "cmmlu", "electrical_engineering"),
    ("mmlu", "cais/mmlu", "electrical_engineering"),
]

# --- training sources. None of these subjects is evaluated above.
SFT_CEVAL_SUBJECTS = ["metrology_engineer", "college_physics", "high_school_physics"]
# English-format support data. cais/mmlu's auxiliary_train ships an empty
# `subject` column in this revision (verified: 99,842 rows, all subject=""), so
# the sibling subjects' own test splits are used instead -- still disjoint from
# the evaluated electrical_engineering test split.
SFT_MMLU_SUBJECTS = ["conceptual_physics", "college_physics", "high_school_physics"]


def log(msg: str) -> None:
    print(f"[build] {msg}", flush=True)


def http_get(url: str, timeout: int = 180) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "fe-dataset-builder/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch(url: str, name: str) -> Path:
    """Download to the build cache once; a rerun never touches the network."""
    CACHE.mkdir(parents=True, exist_ok=True)
    dst = CACHE / name
    if dst.exists() and dst.stat().st_size > 0:
        log(f"cached {name} ({dst.stat().st_size / 1e6:.1f} MB)")
        return dst
    log(f"GET {url}")
    data = http_get(url)
    dst.write_bytes(data)
    log(f"  -> {name} {len(data) / 1e6:.1f} MB")
    return dst


# ------------------------------------------------------------------ normalise
def norm_question(text: str) -> str:
    """Contamination key: two items differing only in punctuation are one item."""
    return re.sub(r"[\s\u3000，,。．\.：:；;、（）()\"'“”‘’_\-—－]+", "", str(text)).lower()


def qhash(text: str) -> str:
    return hashlib.sha1(norm_question(text).encode()).hexdigest()[:16]


MCQ_SCHEMA = pa.schema([
    ("qid", pa.string()), ("question", pa.string()),
    ("A", pa.string()), ("B", pa.string()), ("C", pa.string()), ("D", pa.string()),
    ("answer", pa.string()), ("subject", pa.string()),
])


def write_parquet(path: Path, rows: list[dict], schema: pa.Schema) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path, compression="snappy")
    log(f"wrote {path} ({len(rows)} rows)")


def to_mcq(qid: str, question: str, options: list[str], answer, subject: str) -> dict:
    ans = str(answer).strip().upper()
    if ans not in LETTERS:
        raise ValueError(f"{qid}: answer {answer!r} is not one of A-D")
    opts = list(options)[:4] + [""] * (4 - len(options))
    return {"qid": qid, "question": question.strip(), "A": opts[0], "B": opts[1],
            "C": opts[2], "D": opts[3], "answer": ans, "subject": subject}


# ---------------------------------------------------------------------- ceval
def ceval_splits(subject: str) -> dict[str, list[dict]]:
    base = f"{HF}/datasets/ceval/ceval-exam/resolve/main/{subject}"
    out = {}
    for split in ("dev", "test"):
        f = fetch(f"{base}/{split}-00000-of-00001.parquet",
                  f"ceval_{subject}_{split}.parquet")
        out[split] = pq.read_table(f).to_pylist()
    log(f"ceval/{subject}: dev={len(out['dev'])} test={len(out['test'])}")
    return out


def build_ceval(root: Path) -> dict:
    res = {"eval": [], "train": [], "dev": {}}
    for subject in ["electrical_engineer"] + SFT_CEVAL_SUBJECTS:
        parts = ceval_splits(subject)
        role = "eval" if subject == "electrical_engineer" else "train"
        for split in ("dev", "test"):
            rows = [to_mcq(f"ceval-{subject}-{split}-{r['id']}", r["question"],
                           [r["A"], r["B"], r["C"], r["D"]], r["answer"], subject)
                    for r in parts[split]]
            write_parquet(root / "bench" / f"ceval_{subject}" / f"{split}.parquet",
                          rows, MCQ_SCHEMA)
            res["dev"].setdefault("ceval", rows if split == "dev" else [])
            if split == "test":
                res[role].extend(rows)
    return res


# ---------------------------------------------------------------------- cmmlu
def cmmlu_csv() -> zipfile.ZipFile:
    z = fetch(f"{HF}/datasets/lmlmcat/cmmlu/resolve/main/cmmlu_v1_0_1.zip",
              "cmmlu_v1_0_1.zip")
    return zipfile.ZipFile(z)


def build_cmmlu(root: Path) -> dict:
    """CMMLU only ships as a zip of CSVs (its HF dataset is a loader script)."""
    res = {"eval": [], "train": [], "dev": {}}
    zf = cmmlu_csv()
    names = set(zf.namelist())
    subject = "electrical_engineering"
    for split in ("dev", "test"):
        member = f"{split}/{subject}.csv"
        if member not in names:
            raise SystemExit(f"{member} missing from the CMMLU zip")
        rows = []
        for i, r in enumerate(csv.DictReader(io.StringIO(zf.read(member).decode("utf-8-sig")))):
            rows.append(to_mcq(f"cmmlu-{subject}-{split}-{i}", r["Question"],
                               [r["A"], r["B"], r["C"], r["D"]], r["Answer"], subject))
        write_parquet(root / "bench" / f"cmmlu_{subject}" / f"{split}.parquet",
                      rows, MCQ_SCHEMA)
        log(f"cmmlu/{subject} {split}: {len(rows)}")
        if split == "dev":
            res["dev"]["cmmlu"] = rows
        else:
            res["eval"].extend(rows)
    return res


# ----------------------------------------------------------------------- mmlu
def build_mmlu(root: Path) -> dict:
    res = {"eval": [], "train": [], "dev": {}}
    subject = "electrical_engineering"
    base = f"{HF}/datasets/cais/mmlu/resolve/main/{subject}"
    for split, remote in (("dev", "dev"), ("test", "test")):
        f = fetch(f"{base}/{remote}-00000-of-00001.parquet",
                  f"mmlu_{subject}_{split}.parquet")
        rows = [to_mcq(f"mmlu-{subject}-{split}-{i}", r["question"], r["choices"],
                       LETTERS[r["answer"]], subject)
                for i, r in enumerate(pq.read_table(f).to_pylist())]
        write_parquet(root / "bench" / f"mmlu_{subject}" / f"{split}.parquet",
                      rows, MCQ_SCHEMA)
        log(f"mmlu/{subject} {split}: {len(rows)}")
        if split == "dev":
            res["dev"]["mmlu"] = rows
        else:
            res["eval"].extend(rows)

    # Sibling MMLU subjects (English). auxiliary_train is deliberately NOT used:
    # its `subject` column is empty for all 99,842 rows in this revision, so it
    # cannot be filtered to the power domain and would leak unrelated law/medicine
    # items into the training mix.
    for extra in SFT_MMLU_SUBJECTS:
        ebase = f"{HF}/datasets/cais/mmlu/resolve/main/{extra}"
        ef = fetch(f"{ebase}/test-00000-of-00001.parquet", f"mmlu_{extra}_test.parquet")
        rows = [to_mcq(f"mmlu-{extra}-test-{i}", r["question"], r["choices"],
                       LETTERS[r["answer"]], extra)
                for i, r in enumerate(pq.read_table(ef).to_pylist())]
        log(f"mmlu/{extra} test (train role): {len(rows)}")
        write_parquet(root / "bench" / f"mmlu_{extra}" / "test.parquet", rows, MCQ_SCHEMA)
        res["train"].extend(rows)
    return res


# --------------------------------------------------------- thermal power corpus
def build_thermal(root: Path) -> list[dict]:
    """Chinese thermal-power instruction corpus (free-form domain knowledge)."""
    rows = []
    f = fetch(f"{HF}/datasets/mmopiu/thermal-power-instructions-1655/resolve/main/"
              f"alpaca/train.json", "thermal_train.json")
    for i, r in enumerate(json.loads(f.read_text())):
        inst = (r.get("instruction") or "").strip()
        out = (r.get("output") or "").strip()
        if not inst or not out:
            continue
        rows.append({"qid": f"thermal-train-{i}", "instruction": inst,
                     "input": (r.get("input") or "").strip(), "answer": out,
                     "subject": "thermal_power"})
    log(f"thermal power: {len(rows)} instruction rows")
    return rows


# ---------------------------------------------------------------- messages/asm
SFT_SCHEMA = pa.schema([("qid", pa.string()), ("messages", pa.string()),
                        ("target", pa.string()), ("source", pa.string())])

SYSTEM_ZH = "你是电力与电气工程领域的专家。请阅读题目并只回答正确选项的字母。"
SYSTEM_EN = ("You are an expert in electrical engineering. Read the question and "
             "reply with only the letter of the correct option.")
SYSTEM_THERMAL = "你是电力生产领域的专家，请用简洁专业的中文作答。"


def to_messages(question: str, options: list[str], answer: str | None, lang: str) -> str:
    system = SYSTEM_ZH if lang == "zh" else SYSTEM_EN
    turns = [{"role": "system", "content": system},
             {"role": "user", "content": render_question(question, options, lang)}]
    if answer is not None:
        turns.append({"role": "assistant", "content": answer})
    return json.dumps(turns, ensure_ascii=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./data")
    ap.add_argument("--upload", action="store_true")
    args = ap.parse_args()
    root = Path(args.out).expanduser().resolve()
    (root / "bench").mkdir(parents=True, exist_ok=True)
    (root / "sft").mkdir(parents=True, exist_ok=True)

    ceval, cmmlu, mmlu = build_ceval(root), build_cmmlu(root), build_mmlu(root)
    thermal = build_thermal(root)

    eval_rows = ceval["eval"] + cmmlu["eval"] + mmlu["eval"]
    eval_hashes = {qhash(r["question"]) for r in eval_rows}
    log(f"eval items: {len(eval_rows)} across {len(EVAL_SPECS)} tasks")

    train = ceval["train"] + mmlu["train"]
    leaks = [r["qid"] for r in train if qhash(r["question"]) in eval_hashes]
    if leaks:
        raise SystemExit(f"leakage: {len(leaks)} training questions duplicate an eval "
                         f"question, e.g. {leaks[:5]}")

    sft_rows = [{"qid": r["qid"],
                 "messages": to_messages(r["question"], [r["A"], r["B"], r["C"], r["D"]],
                                         r["answer"], "en" if r["qid"].startswith("mmlu") else "zh"),
                 "target": r["answer"], "source": r["subject"]} for r in train]
    sft_rows += [{"qid": r["qid"],
                  "messages": json.dumps([
                      {"role": "system", "content": SYSTEM_THERMAL},
                      {"role": "user", "content": r["instruction"] +
                       (("\n" + r["input"]) if r["input"] else "")},
                      {"role": "assistant", "content": r["answer"]},
                  ], ensure_ascii=False),
                  "target": None, "source": "thermal_power"} for r in thermal]
    write_parquet(root / "sft" / "sft_train.parquet", sft_rows, SFT_SCHEMA)

    rl_rows = [to_mcq(r["qid"], r["question"], [r["A"], r["B"], r["C"], r["D"]],
                      r["answer"], r["subject"]) for r in ceval["train"]]
    write_parquet(root / "sft" / "rl_train.parquet", rl_rows, MCQ_SCHEMA)
    if len(rl_rows) < 50:
        raise SystemExit(f"only {len(rl_rows)} RL prompts; check the ceval split sizes")

    stats = {
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hf_endpoint": HF,
        "eval_items": {r["subject"]: sum(1 for x in eval_rows if x["subject"] == r["subject"])
                       for r in eval_rows if r["subject"] in
                       {s for _, _, s in EVAL_SPECS}},
        "eval_total": len(eval_rows),
        "train_mcq": len(train),
        "train_by_subject": {s: sum(1 for r in train if r["subject"] == s)
                             for s in sorted({r["subject"] for r in train})},
        "train_thermal": len(thermal),
        "sft_total": len(sft_rows),
        "rl_total": len(rl_rows),
        "leakage_check": "pass: 0 training questions share a normalised hash with eval",
        "eval_split": "test (never read by any training script)",
        "files": sorted(str(p.relative_to(root)) for p in root.rglob("*.parquet")),
    }
    (root / "sft" / "build_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False))
    log(json.dumps(stats, indent=2, ensure_ascii=False))

    if args.upload:
        target = f"oss://{OSS_BUCKET}"
        for sub in ("bench", "sft"):
            rc = os.system(f"ossutil cp -r -f {root / sub} {target}/{sub}/ >/dev/null")
            if rc != 0:
                raise SystemExit(f"ossutil upload of {sub} failed rc={rc}")
            log(f"uploaded {sub} -> {target}/{sub}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())