"""M1 (#64): Run open candidate teachers and 1-8B students on LAB-Bench & BioProBench test."""
from __future__ import annotations

import argparse
import gc
import json
import subprocess
import time
from pathlib import Path
from typing import Optional

import torch

from lab.hf_runner import evaluate_model_on_suite, load_hf_causal_lm

REPO_ROOT = Path(__file__).resolve().parents[1]


def _fmt_ms(d: dict) -> str:
    return f"{100.0 * d['mean']:.1f} ± {100.0 * d['std']:.1f}%"


def build_markdown_table(summary: dict, results_rel_dir: str = "lab/results/m1") -> str:
    lines = [
        "# M1 Baseline Results: Open Teachers & 1–8B Students on Protocol Reasoning (`#64`)",
        "",
        f"- **Date**: `{summary['date']}` | **Git commit**: `{summary['git_commit']}` | **GPU**: `{summary['device_name']}`",
        f"- **Config**: [`lab/configs/m1_baselines.json`](../configs/m1_baselines.json) | **Seeds**: `{summary['seeds']}`",
        f"- **Benchmarks**: LAB-Bench (`ProtocolQA` `n=108`, `CloningScenarios` `n=33`, `SeqQA` `n=600`; eval-only `CC-BY-SA-4.0`) and BioProBench `test` (`PQA` `n=200`, `ORD` `n=200`, `ERR` `n=200`; `CC-BY-NC-4.0` research-only), exported and verified with [`lab/protocol_qa.py`](../protocol_qa.py).",
        "",
        "| Role | Model | Seeds | LAB-Bench ProtocolQA | CloningScenarios | SeqQA | LAB-Bench Overall (Prec / Cov) | BioProBench PQA | ORD (Exact / Tau) | ERR (Detect / Repair) | `lab/protocol_qa.py` Overall | Results JSON |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for entry in summary["models"]:
        slug = entry["slug"]
        lb = entry["metrics"]["labbench"]
        bp = entry["metrics"]["bioprobench"]
        pqa_all = entry["metrics"]["protocol_qa_overall_accuracy"]
        rel_link = f"[`{slug}.json`](m1/{slug}.json)"
        lines.append(
            "| "
            + " | ".join([
                entry["role"],
                f"`{entry['id']}` ({entry['params_b']}B)",
                str(len(summary["seeds"])),
                _fmt_ms(lb["ProtocolQA"]["accuracy"]),
                _fmt_ms(lb["CloningScenarios"]["accuracy"]),
                _fmt_ms(lb["SeqQA"]["accuracy"]),
                f"{_fmt_ms(lb['overall']['accuracy'])} ({100*lb['overall']['precision']['mean']:.1f}% / {100*lb['overall']['coverage']['mean']:.1f}%)",
                _fmt_ms(bp["PQA_accuracy"]),
                f"{_fmt_ms(bp['ORD_exact'])} / {bp['ORD_kendall_tau']['mean']:.3f}",
                f"{_fmt_ms(bp['ERR_detect'])} / {bp['ERR_repair']['mean']:.3f}",
                _fmt_ms(pqa_all),
                rel_link,
            ])
            + " |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Run M1 protocol-QA baselines (#64).")
    ap.add_argument("--config", default=str(REPO_ROOT / "lab" / "configs" / "m1_baselines.json"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "lab" / "results" / "m1"))
    ap.add_argument("--md-out", default=str(REPO_ROOT / "lab" / "results" / "m1_baselines.md"))
    ap.add_argument("--scratch-preds-dir", default="runs/m1_preds", help="Git-ignored directory for raw JSONL predictions")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir = Path(args.scratch_preds_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)

    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    seeds = cfg["seeds"]
    dec = cfg["decoding"]
    lb_cfg = cfg["labbench"]
    bp_cfg = cfg["bioprobench"]

    all_models = [
        *[{"role": "teacher", **m} for m in cfg["teachers"]],
        *[{"role": "student", **m} for m in cfg["students"]],
    ]
    model_entries = []
    for spec in all_models:
        slug = spec["slug"]
        per_model_json = out_dir / f"{slug}.json"
        if per_model_json.exists():
            print(f"[M1] Reusing existing {per_model_json}", flush=True)
            model_entries.append(json.loads(per_model_json.read_text(encoding="utf-8")))
            continue

        t0 = time.time()
        print(f"[M1] Evaluating {spec['role']} {spec['id']} across seeds {seeds}...", flush=True)
        model, tok = load_hf_causal_lm(spec["id"], device=args.device, dtype=dtype)
        metrics = evaluate_model_on_suite(
            model,
            tok,
            seeds=seeds,
            labbench_families=lb_cfg["families"],
            labbench_limit_per_subset=lb_cfg.get("limit_per_subset"),
            biopro_items_per_task=bp_cfg["items_per_task"],
            batch_size=dec["batch_size"],
            max_new_tokens=dec["max_new_tokens"],
            export_dir=scratch_dir,
            slug=slug,
        )
        del model, tok
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

        entry = {
            "role": spec["role"],
            "id": spec["id"],
            "slug": slug,
            "params_b": spec["params_b"],
            "license": spec["license"],
            "wall_seconds": round(time.time() - t0, 2),
            "metrics": metrics,
        }
        per_model_json.write_text(json.dumps(entry, indent=2) + "\n", encoding="utf-8")
        model_entries.append(entry)
        print(
            f"[M1] Done {spec['id']} in {entry['wall_seconds']}s | "
            f"LAB-Bench={100*metrics['labbench']['overall']['accuracy']['mean']:.1f}% | "
            f"PQA={100*metrics['bioprobench']['PQA_accuracy']['mean']:.1f}%",
            flush=True,
        )

    git_hash = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    dev_name = torch.cuda.get_device_name(0) if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu"
    summary = {
        "issue": "#64",
        "milestone": "M1",
        "date": time.strftime("%Y-%m-%d"),
        "git_commit": git_hash,
        "device_name": dev_name,
        "config_path": "lab/configs/m1_baselines.json",
        "seeds": seeds,
        "models": model_entries,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    md_text = build_markdown_table(summary)
    Path(args.md_out).write_text(md_text, encoding="utf-8")
    print(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
