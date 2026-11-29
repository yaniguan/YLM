"""Collect runs/*/results.json into one table (mean +- std over seeds).

Output: results.md (and printed)

Run:
  python scripts/07_make_table.py                        # all runs in runs/
  python scripts/07_make_table.py runs_slurm runs        # combine folders
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import glob
import json
import os
from pathlib import Path
import pickle
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.baselines import zero_vector_metrics  # noqa: E402

DEFAULT_ZERO_BASELINE_JSON = REPO_ROOT / "checkpoints" / "v0" / "zero_vector_baseline.json"

NAMES = {
    "minilm": "YLM (Option A) + MiniLM",
    "matscibert": "YLM (Option A) + MatSciBERT",
    "taskid": "Baseline v: task ID instead of text",
    "llm_noaug": "Baseline ii: coordinates as text, Qwen2.5-0.5B",
    "llm_aug": "Baseline ii: same + rotation augmentation",
}


def group_key(args: dict):
    if "llm" in args:
        return ("llm_aug" if args.get("augment") else "llm_noaug"), 1.0
    if args.get("model", "ylm") != "ylm":
        return None
    if args.get("option", "A") != "A":
        return None
    if float(args.get("attn_sup", 0.0) or 0.0) > 0.0:
        return None
    if args.get("legacy_odd_scalars", False):
        return None
    if int(args.get("n_cross_layers", 1) or 1) != 1:
        return None
    return args["text"], float(args.get("train_fraction", 1.0))


def fmt(values, digits):
    values = [v for v in values if v is not None]
    if not values:
        return "-"
    if len(values) == 1:
        return f"{values[0]:.{digits}f}"
    return f"{np.mean(values):.{digits}f} ± {np.std(values):.{digits}f}"


def fmt_sci(values):
    values = [v for v in values if v is not None]
    return f"{np.max(values):.0e}" if values else "-"


def compute_or_load_zero_vector_baseline(
    *,
    labels_path: str | os.PathLike = REPO_ROOT / "data" / "qm9_xtb.pkl",
    questions_path: str | os.PathLike = REPO_ROOT / "data" / "tensorqa_v0.json",
    receipt_path: str | os.PathLike = DEFAULT_ZERO_BASELINE_JSON,
    write_receipt: bool = False,
) -> dict | None:
    """Compute exact TensorQA-v0 zero-vector MAE from unpacked data, or load the committed receipt."""
    lp = Path(labels_path)
    qp = Path(questions_path)
    rp = Path(receipt_path)
    if lp.exists() and qp.exists():
        with open(lp, "rb") as handle:
            labels = pickle.load(handle)
        with open(qp, encoding="utf-8") as handle:
            questions = json.load(handle)
        out: dict = {
            "baseline": "zero_vector",
            "generator": "scripts/07_make_table.py:compute_or_load_zero_vector_baseline",
            "units": {"dipole": "e*bohr", "force": "hartree/bohr"},
            "eval_rotations": 32,
            "eval_seed": 0,
            "splits": {},
        }
        for split in ("test", "test_heldout"):
            dip_t = np.asarray(
                [labels[int(q["mol"])]["dipole"] for q in questions if q["split"] == split and q["task"] == "dipole"],
                dtype=np.float64,
            )
            frc_t = np.asarray(
                [
                    labels[int(q["mol"])]["forces"][int(q["atom"])]
                    for q in questions
                    if q["split"] == split and q["task"] == "force"
                ],
                dtype=np.float64,
            )
            out["splits"][split] = {
                "dipole": zero_vector_metrics(dip_t, n_rot=32, seed=0),
                "force": zero_vector_metrics(frc_t, n_rot=32, seed=0),
            }
        if write_receipt:
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        return out
    if rp.exists():
        return json.loads(rp.read_text(encoding="utf-8"))
    return None


def build_table(
    folders: list[str],
    out_path: str = "results.md",
    *,
    labels_path: str | os.PathLike = REPO_ROOT / "data" / "qm9_xtb.pkl",
    questions_path: str | os.PathLike = REPO_ROOT / "data" / "tensorqa_v0.json",
    zero_baseline_json: str | os.PathLike = DEFAULT_ZERO_BASELINE_JSON,
    write_zero_baseline: bool = False,
) -> str:
    by_seed: dict[tuple, dict[int, dict]] = defaultdict(dict)
    unseeded: dict[tuple, list[dict]] = defaultdict(list)
    for folder in folders:
        for path in sorted(glob.glob(f"{folder}/*/results.json")):
            with open(path, encoding="utf-8") as handle:
                r = json.load(handle)
            key = group_key(r["args"])
            if key is None:
                continue
            if "seed" in r["args"] and r["args"]["seed"] is not None:
                by_seed[key][int(r["args"]["seed"])] = r
            else:
                unseeded[key].append(r)
    groups = defaultdict(list)
    for key in set(by_seed) | set(unseeded):
        groups[key] = [by_seed[key][s] for s in sorted(by_seed[key])] + unseeded[key]

    zero_ref = compute_or_load_zero_vector_baseline(
        labels_path=labels_path,
        questions_path=questions_path,
        receipt_path=zero_baseline_json,
        write_receipt=write_zero_baseline,
    )

    lines = [
        "# Results: TensorQA-v0",
        "",
        "Mean ± std over seeds. 32 random rotations per test question (8 for the LLM baseline).",
        "MAE units: dipole e·bohr, force hartree/bohr. eq_err = max over test questions of ||f(Rx) - R f(x)|| / ||f(x)||.",
        "Zero-vector row reports exact unrotated target MAE (`mean(|target|)`, cosine `undefined`); averaged over the 32 random rotations (`seed=0`), `mean_R(|R target|)` is `0.612` (`dipole`) and `0.0425` (`force`).",
        "",
    ]
    for split in ["test", "test_heldout"]:
        title = "Test (wordings seen in training)" if split == "test" else "Test, held-out wordings"
        lines += [
            f"## {title}",
            "",
            "| Model | data | seeds | dipole MAE | dipole cos | force MAE | force cos | atom acc | dipole MAE, orig. frame | eq_err |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        order = ["minilm", "matscibert", "taskid", "llm_noaug", "llm_aug"]
        for key in sorted(groups, key=lambda k: (order.index(k[0]) if k[0] in order else 99, -k[1])):
            rs = [r[split] for r in groups[key] if split in r]
            if not rs:
                continue
            d = [r["dipole"] for r in rs]
            f = [r["force"] for r in rs]
            lines.append(
                "| "
                + " | ".join([
                    NAMES.get(key[0], key[0]),
                    f"{key[1]:.0%}",
                    str(len(rs)),
                    fmt([x["mae"] for x in d], 3),
                    fmt([x["cosine"] for x in d], 3),
                    fmt([x["mae"] for x in f], 4),
                    fmt([x["cosine"] for x in f], 3),
                    fmt([x.get("atom_acc") for x in f], 3),
                    fmt([x.get("mae_orig_frame") for x in d], 3),
                    fmt_sci([max(x["eq_err_max"] or 0, y["eq_err_max"] or 0) for x, y in zip(d, f)]),
                ])
                + " |"
            )
        if zero_ref is not None and split in zero_ref.get("splits", {}):
            zd = zero_ref["splits"][split]["dipole"]
            zf = zero_ref["splits"][split]["force"]
            lines.append(
                "| "
                + " | ".join([
                    "Zero vector (always 0)",
                    "-",
                    "-",
                    f"{zd['mae_orig_frame']:.3f}",
                    zd["cosine_status"],
                    f"{zf['mae_orig_frame']:.5f}",
                    zf["cosine_status"],
                    "-",
                    f"{zd['mae_orig_frame']:.3f}",
                    "0e+00",
                ])
                + " |"
            )
        lines.append("")
    text = "\n".join(lines)
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(text + "\n")
    return text


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Build TensorQA-v0 results.md table.")
    parser.add_argument("folders", nargs="*", default=["runs"], help="Run folders containing */results.json")
    parser.add_argument("--out", default="results.md", help="Markdown file to write")
    parser.add_argument("--labels", default=str(REPO_ROOT / "data" / "qm9_xtb.pkl"))
    parser.add_argument("--questions", default=str(REPO_ROOT / "data" / "tensorqa_v0.json"))
    parser.add_argument("--zero-baseline-json", default=str(DEFAULT_ZERO_BASELINE_JSON))
    parser.add_argument("--write-zero-baseline", action="store_true")
    args = parser.parse_args(argv)
    text = build_table(
        args.folders or ["runs"],
        out_path=args.out,
        labels_path=args.labels,
        questions_path=args.questions,
        zero_baseline_json=args.zero_baseline_json,
        write_zero_baseline=args.write_zero_baseline,
    )
    print(text)


if __name__ == "__main__":
    main()
