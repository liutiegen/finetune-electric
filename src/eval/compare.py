#!/usr/bin/env python3
"""Compare baseline vs post-training results and state whether each gain is real.

The point of this file is to refuse to over-claim. A 656-item benchmark has a
binomial stderr around 2pp, so a +1.2pp move is noise. Every delta is reported
with a two-proportion z-test and an explicit verdict:
    significant (p<0.05) / not significant / regression.

It also verifies the calibre: same task set, same few-shot count, same number of
items. If the two runs were measured differently the comparison aborts instead of
differencing incomparable numbers.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path


def norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def two_prop_z(c1: int, n1: int, c2: int, n2: int) -> tuple[float, float]:
    """z and two-sided p for p2 - p1 (pooled variance)."""
    if n1 == 0 or n2 == 0:
        return 0.0, 1.0
    p1, p2 = c1 / n1, c2 / n2
    p = (c1 + c2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return 0.0, 1.0
    z = (p2 - p1) / se
    return z, 2 * (1 - norm_cdf(abs(z)))


def verdict(delta: float, p: float) -> str:
    if p < 0.05:
        return "improved (significant)" if delta > 0 else "regressed (significant)"
    return "improved (within noise)" if delta > 0 else (
        "regressed (within noise)" if delta < 0 else "unchanged")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", default="/output/baseline/results.json")
    ap.add_argument("--after", default="/output/finetuned/results.json")
    ap.add_argument("--compare", default="/output/comparison.json")
    ap.add_argument("--check", default=None,
                    help="optional third run (e.g. SFT-only) reported alongside")
    args = ap.parse_args()

    def load(p):
        path = Path(p)
        if not path.exists():
            raise SystemExit(f"missing result file: {p}")
        d = json.loads(path.read_text())
        if d.get("status") != "ok":
            raise SystemExit(f"{p} is not a successful run (status={d.get('status')})")
        return d

    before, after = load(args.before), load(args.after)

    # calibre check: differing task sets or item counts make the delta meaningless
    if set(before["tasks"]) != set(after["tasks"]):
        raise SystemExit(f"task sets differ: {sorted(before['tasks'])} vs {sorted(after['tasks'])}")
    for t in before["tasks"]:
        if before["tasks"][t]["n"] != after["tasks"][t]["n"]:
            raise SystemExit(f"{t}: {before['tasks'][t]['n']} vs {after['tasks'][t]['n']} items")
        if before["tasks"][t]["fewshot"] != after["tasks"][t]["fewshot"]:
            raise SystemExit(f"{t}: differing few-shot counts")

    rows = []
    for t in before["tasks"]:
        b, a = before["tasks"][t], after["tasks"][t]
        z, p = two_prop_z(b["correct"], b["n"], a["correct"], a["n"])
        d = a["acc"] - b["acc"]
        rows.append({
            "task": t, "title": b["title"], "n": a["n"],
            "before_acc": b["acc"], "after_acc": a["acc"],
            "delta_pp": round(d * 100, 2),
            "z": round(z, 3), "p_value": round(p, 4),
            "verdict": verdict(d, p),
        })

    def agg(d, key):
        return d[key]

    out = {
        "before_label": before["label"], "after_label": after["label"],
        "before_model": before["model_path"], "after_model": after["model_path"],
        "primary_task": before["primary_task"],
        "primary": {
            "before": before["primary_acc"], "after": after["primary_acc"],
            "delta_pp": round((after["primary_acc"] - before["primary_acc"]) * 100, 2),
        },
        "macro": {
            "before": before["macro_acc"], "after": after["macro_acc"],
            "delta_pp": round((after["macro_acc"] - before["macro_acc"]) * 100, 2),
        },
        "micro": {
            "before": before["micro_acc"], "after": after["micro_acc"],
            "delta_pp": round((after["micro_acc"] - before["micro_acc"]) * 100, 2),
        },
        "micro_test": {
            **dict(zip(("z", "p_value"),
                       (lambda r: (round(r[0], 3), round(r[1], 4)))(
                           two_prop_z(
                               sum(before["tasks"][t]["correct"] for t in before["tasks"]),
                               before["n_items"],
                               sum(after["tasks"][t]["correct"] for t in after["tasks"]),
                               after["n_items"])))),
        },
        "per_task": rows,
        "n_items": after["n_items"],
        "fewshot": after["fewshot"],
        "calibre_check": "pass: identical task set, item counts and few-shot",
    }
    out["micro_test"]["verdict"] = verdict(
        (after["micro_acc"] - before["micro_acc"]), out["micro_test"]["p_value"])

    if args.check:
        c = load(args.check)
        out["intermediate"] = {
            "label": c["label"],
            "primary_acc": c["primary_acc"], "macro_acc": c["macro_acc"],
            "micro_acc": c["micro_acc"],
        }

    Path(args.compare).parent.mkdir(parents=True, exist_ok=True)
    Path(args.compare).write_text(json.dumps(out, indent=2, ensure_ascii=False))

    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())