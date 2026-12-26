"""Train and evaluate a compact generative YLMCausalLM (<vec>) checkpoint on official TensorQA-v0.

Mounts the 60-epoch QM9 xTB equivariant Encoder from checkpoints/v0/ylm_minilm_s0.pt into
YLMCausalLM (mode="xattnA" | "xattnB" | "xattnC", vec_readout=True) and trains the causal decoder +
IrrepsAdapter + <vec> readout head to autoregressively emit text answers containing <vec>
together with exact O(3)-equivariant 3D dipole (Debye) and atom-force (eV/A) vectors.

By default, every seed evaluates on the frozen, seed-invariant item IDs in
`checkpoints/generative_v0/eval_ids.json` (issue #142). Pass `--legacy-seed-eval-split` only when
reproducing legacy per-seed evaluation subsets.

Outputs:
  <out_dir>/{model.pt, config.json, results.json}
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import glob as glob_mod
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import platform
import random
import socket
import sys
from typing import Mapping, Sequence
import warnings

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import src  # noqa: E402, F401
from e3nn import o3  # noqa: E402
from src.baselines import zero_vector_metrics  # noqa: E402
from src.profiling import Profiler  # noqa: E402
from src.provenance import file_sha256  # noqa: E402
from src.tasks.common import (  # noqa: E402
    Example,
    Seg,
    collate,
    decode_with_vectors,
    load_run,
    model_inputs,
    save_run_model,
)
from src.tasks.tokenizer import VEC_TOKEN, get_tokenizer  # noqa: E402
from src.toolkit.ingest import AU_DIPOLE_TO_DEBYE, AU_FORCE_TO_EV_ANG  # noqa: E402
from src.ylm_lm import YLMCausalLM, YLMConfig  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVAL_IDS_PATH = REPO_ROOT / "checkpoints/generative_v0/eval_ids.json"


def split_zero_vector_summary(eval_examples: list[Example]) -> dict[str, dict]:
    dip_targets = [ex.meta["vec_targets"][0] for ex in eval_examples if ex.meta["task"] == "dipole"]
    frc_targets = [ex.meta["vec_targets"][0] for ex in eval_examples if ex.meta["task"] == "force"]
    return {
        "dipole": zero_vector_metrics(dip_targets),
        "force": zero_vector_metrics(frc_targets),
    }


def _question_to_example(labels, q: dict, gid: int) -> Example | None:
    lab = labels[int(q["mol"])]
    geom = {
        "Z": np.asarray(lab["numbers"], dtype=np.int64),
        "pos": np.asarray(lab["pos"], dtype=np.float64),
    }
    if q["task"] == "dipole":
        atom = -1
        vec_phys = np.asarray(lab["dipole"], dtype=np.float64) * AU_DIPOLE_TO_DEBYE
        if not np.isfinite(vec_phys).all() or np.linalg.norm(vec_phys) < 0.05:
            return None
        ans = f" -> dipole {VEC_TOKEN} Debye"
    else:
        atom = int(q["atom"])
        vec_phys = np.asarray(lab["forces"][atom], dtype=np.float64) * AU_FORCE_TO_EV_ANG
        if not np.isfinite(vec_phys).all() or np.linalg.norm(vec_phys) < 0.05:
            return None
        sym = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F"}.get(int(lab["numbers"][atom]), "X")
        ans = f" -> force ({sym}) {VEC_TOKEN} eV/A"

    return Example(
        segs=[Seg(q["question"]), Seg(ans, "answer")],
        geom=geom,
        meta={
            "qid": int(gid),
            "vec_targets": [vec_phys.tolist()],
            "task": q["task"],
            "atom": atom,
            "question": q["question"],
        },
    )


def make_examples(labels, questions, split: str, limit: int, seed: int = 0) -> list[Example]:
    rng = random.Random(seed)
    dip_qs = [(gid, q) for gid, q in enumerate(questions) if q["split"] == split and q["task"] == "dipole"]
    frc_qs = [(gid, q) for gid, q in enumerate(questions) if q["split"] == split and q["task"] == "force"]
    rng.shuffle(dip_qs)
    rng.shuffle(frc_qs)
    half = limit // 2
    selected = dip_qs[:half] + frc_qs[: limit - half]
    rng.shuffle(selected)

    examples = []
    for gid, q in selected:
        ex = _question_to_example(labels, q, gid)
        if ex is not None:
            examples.append(ex)
    return examples


def make_examples_from_ids(labels, questions, ids: Sequence[int]) -> list[Example]:
    """Construct evaluation examples in the exact order of global question indices `ids`."""
    examples = []
    for gid in ids:
        idx = int(gid)
        if idx < 0 or idx >= len(questions):
            raise ValueError(f"Question index {idx} out of range for questions of length {len(questions)}")
        ex = _question_to_example(labels, questions[idx], idx)
        if ex is None:
            raise ValueError(f"Fixed eval question id {idx} was filtered out by target-norm/finite check")
        examples.append(ex)
    return examples


def eval_ids_sha256(splits: Mapping[str, Sequence[int]]) -> str:
    canonical = {k: [int(i) for i in v] for k, v in splits.items()}
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def load_fixed_eval_ids(path: Path, questions_path: str) -> tuple[dict[str, list[int]], str]:
    """Load and verify a frozen eval_ids.json file against the questions file SHA-256."""
    if not path.exists():
        raise SystemExit(f"Eval IDs file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("id_space") != "global":
        raise SystemExit(f"Unsupported eval_ids id_space={payload.get('id_space')!r} in {path}; expected 'global'")
    splits = payload.get("splits")
    if not isinstance(splits, dict) or "test" not in splits or "test_heldout" not in splits:
        raise SystemExit(f"eval_ids.json at {path} must contain splits.test and splits.test_heldout")

    expected_q_sha = payload.get("questions_sha256")
    actual_q_sha = file_sha256(questions_path)
    if expected_q_sha and actual_q_sha != expected_q_sha:
        raise SystemExit(
            f"questions_sha256 mismatch for {questions_path}: expected {expected_q_sha}, got {actual_q_sha}"
        )

    norm_splits = {
        "test": [int(i) for i in splits["test"]],
        "test_heldout": [int(i) for i in splits["test_heldout"]],
    }
    computed_sha = eval_ids_sha256(norm_splits)
    expected_ids_sha = payload.get("ids_sha256")
    if expected_ids_sha and computed_sha != expected_ids_sha:
        raise SystemExit(
            f"ids_sha256 mismatch in {path}: expected {expected_ids_sha}, computed {computed_sha}"
        )
    return norm_splits, computed_sha


def build_eval_sets(
    labels,
    qs,
    *,
    seed: int,
    test_size: int,
    questions_path: str,
    eval_ids_path: str | Path | None = None,
    legacy: bool = False,
) -> tuple[list[Example], list[Example], dict]:
    """Build (test_ex, held_ex, eval_meta) using fixed eval IDs by default or legacy seed offsets."""
    if legacy:
        test_ex = make_examples(labels, qs, "test", test_size, seed=seed + 2)
        held_ex = make_examples(labels, qs, "test_heldout", test_size, seed=seed + 3)
        used_splits = {
            "test": [int(ex.meta["qid"]) for ex in test_ex],
            "test_heldout": [int(ex.meta["qid"]) for ex in held_ex],
        }
        meta = {
            "eval_split_mode": "legacy_seed_offset",
            "eval_ids_path": None,
            "eval_ids_sha256": eval_ids_sha256(used_splits),
            "n_eval": {"test": len(test_ex), "test_heldout": len(held_ex)},
        }
        return test_ex, held_ex, meta

    explicit = eval_ids_path is not None and str(eval_ids_path) != ""
    target_path = Path(eval_ids_path) if explicit else DEFAULT_EVAL_IDS_PATH
    if not target_path.exists():
        if explicit:
            raise SystemExit(f"Explicit --eval-ids-path does not exist: {target_path}")
        warnings.warn(
            f"Default eval_ids.json not found at {target_path}; falling back to legacy seed-offset eval splits.",
            RuntimeWarning,
            stacklevel=2,
        )
        return build_eval_sets(
            labels, qs, seed=seed, test_size=test_size, questions_path=questions_path, eval_ids_path=None, legacy=True
        )

    splits, ids_sha = load_fixed_eval_ids(target_path, questions_path)
    test_ex = make_examples_from_ids(labels, qs, splits["test"])
    held_ex = make_examples_from_ids(labels, qs, splits["test_heldout"])
    meta = {
        "eval_split_mode": "fixed_ids",
        "eval_ids_path": str(target_path).replace("\\", "/"),
        "eval_ids_sha256": ids_sha,
        "n_eval": {"test": len(test_ex), "test_heldout": len(held_ex)},
    }
    return test_ex, held_ex, meta


def validate_matched_budget_comparison(
    runs_by_arm: Mapping[str, Sequence[Mapping]],
    keys: Sequence[str] = ("train_size", "epochs", "batch_size", "lr"),
) -> dict:
    """Validate that compared generative arms share identical training budgets, seed sets, and fixed eval IDs."""
    if not runs_by_arm:
        raise ValueError("No arms provided for matched-budget validation")

    ref_budget: dict[str, object] = {}
    ref_eval_sha: str | None = None
    ref_seeds: list[int] | None = None
    arm_names = list(runs_by_arm.keys())

    for arm, runs in runs_by_arm.items():
        if not runs:
            raise ValueError(f"Arm {arm!r} has no runs")
        seeds = sorted(int(r["seed"]) for r in runs if "seed" in r)
        if len(seeds) != len(runs):
            raise ValueError(f"Arm {arm!r} has runs missing 'seed'")
        if ref_seeds is None:
            ref_seeds = seeds
        elif seeds != ref_seeds:
            raise ValueError(f"Seed set mismatch for arm {arm!r}: {seeds} != reference {ref_seeds}")

        for run in runs:
            seed = run["seed"]
            mode = run.get("eval_split_mode")
            sha = run.get("eval_ids_sha256")
            if mode != "fixed_ids" or not sha:
                raise ValueError(
                    f"Arm {arm!r} seed {seed} did not use fixed_ids evaluation (eval_split_mode={mode!r}, "
                    f"eval_ids_sha256={sha!r}); re-run with --eval-only on checkpoints/generative_v0/eval_ids.json"
                )
            if ref_eval_sha is None:
                ref_eval_sha = str(sha)
            elif str(sha) != ref_eval_sha:
                raise ValueError(
                    f"eval_ids_sha256 mismatch for arm {arm!r} seed {seed}: {sha} != reference {ref_eval_sha}"
                )
            for k in keys:
                if k not in run or run[k] is None:
                    raise ValueError(f"Arm {arm!r} seed {seed} is missing required budget key {k!r}")
                val = run[k]
                if k not in ref_budget:
                    ref_budget[k] = val
                elif val != ref_budget[k]:
                    raise ValueError(
                        f"Budget mismatch on {k!r} for arm {arm!r} seed {seed}: {val!r} != reference {ref_budget[k]!r}"
                    )

    return {
        "matched": True,
        "arms": arm_names,
        "seeds": ref_seeds,
        "eval_ids_sha256": ref_eval_sha,
        **ref_budget,
    }


@torch.no_grad()
def evaluate_generative(model: YLMCausalLM, tok, eval_examples: list[Example], device: str = "cpu", max_new: int = 30) -> dict:
    model.eval()
    prompts = [Example([Seg(ex.meta["question"])], ex.geom) for ex in eval_examples]
    decoded = decode_with_vectors(model, tok, prompts, max_new=max_new, batch_size=64, device=device)

    vec_rate = 0
    atom_hits = []
    by_task = {"dipole": {"cos": [], "mae": []}, "force": {"cos": [], "mae": []}}
    for ex, dec in zip(eval_examples, decoded):
        tgt = np.asarray(ex.meta["vec_targets"][0], dtype=np.float64)
        if dec["vectors"]:
            vec_rate += 1
            pred = np.asarray(dec["vectors"][0], dtype=np.float64)
        else:
            pred = np.zeros(3, dtype=np.float64)
        if ex.meta["task"] == "force" and ex.meta.get("atom", -1) >= 0:
            ap = dec.get("atom_preds", [])
            atom_hits.append(float(bool(ap) and int(ap[0]) == int(ex.meta["atom"])))
        cos = float(np.dot(pred, tgt) / max(np.linalg.norm(pred) * np.linalg.norm(tgt), 1e-12))
        mae = float(np.abs(pred - tgt).mean())
        by_task[ex.meta["task"]]["cos"].append(cos)
        by_task[ex.meta["task"]]["mae"].append(mae)

    # Verify exact O(3) rotation + reflection equivariance of autoregressive <vec> output
    rot_errs, ref_errs = [], []
    sub = eval_examples[:16]
    p_base = [Example([Seg(ex.meta["question"])], ex.geom) for ex in sub]
    d_base = decode_with_vectors(model, tok, p_base, max_new=max_new, batch_size=16, device=device)
    for _ in range(2):
        R = o3.rand_matrix().numpy().astype(np.float64)
        for sign, bucket in ((1.0, rot_errs), (-1.0, ref_errs)):
            Q = sign * R
            p_rot = [
                Example([Seg(ex.meta["question"])], {"Z": ex.geom["Z"], "pos": ex.geom["pos"] @ Q.T})
                for ex in sub
            ]
            d_rot = decode_with_vectors(model, tok, p_rot, max_new=max_new, batch_size=16, device=device)
            for b0, br in zip(d_base, d_rot):
                if b0["vectors"] and br["vectors"]:
                    v0 = np.asarray(b0["vectors"][0], dtype=np.float64)
                    vr = np.asarray(br["vectors"][0], dtype=np.float64)
                    if np.linalg.norm(v0) > 1e-4:
                        bucket.append(float(np.linalg.norm(vr - v0 @ Q.T) / np.linalg.norm(v0)))

    zv = split_zero_vector_summary(eval_examples)
    return {
        "n_eval": len(eval_examples),
        "vec_emission_rate": round(vec_rate / max(len(eval_examples), 1), 4),
        "dipole": {
            "cosine": round(float(np.mean(by_task["dipole"]["cos"])), 4),
            "mae_debye": round(float(np.mean(by_task["dipole"]["mae"])), 4),
            "zero_vector_mae_debye": round(float(zv["dipole"]["mae"]), 4),
            "zero_vector_cosine": zv["dipole"]["cosine_status"],
            "n": len(by_task["dipole"]["cos"]),
        },
        "force": {
            "cosine": round(float(np.mean(by_task["force"]["cos"])), 4),
            "mae_ev_ang": round(float(np.mean(by_task["force"]["mae"])), 4),
            "atom_acc": round(float(np.mean(atom_hits)), 4) if atom_hits else None,
            "zero_vector_mae_ev_ang": round(float(zv["force"]["mae"]), 4),
            "zero_vector_cosine": zv["force"]["cosine_status"],
            "n": len(by_task["force"]["cos"]),
        },
        "zero_vector": {
            "dipole": {
                "mae_debye": round(float(zv["dipole"]["mae"]), 4),
                "cosine": zv["dipole"]["cosine_status"],
                "n": int(zv["dipole"]["n"]),
            },
            "force": {
                "mae_ev_ang": round(float(zv["force"]["mae"]), 4),
                "cosine": zv["force"]["cosine_status"],
                "n": int(zv["force"]["n"]),
            },
        },
        "o3_equivariance": {
            "mean_rotation_rel_err": float(np.mean(rot_errs)) if rot_errs else None,
            "mean_reflection_rel_err": float(np.mean(ref_errs)) if ref_errs else None,
        },
        "sample_generations": [
            {"question": eval_examples[i].meta["question"], "generated": decoded[i]["text"]}
            for i in range(min(4, len(eval_examples)))
        ],
    }


def update_zero_vector_artifacts(
    labels: list[dict],
    qs: list[dict],
    out_dir: Path,
    test_size: int = 200,
    seed: int = 0,
    *,
    questions_path: str = "",
    eval_ids_path: str | Path | None = None,
    legacy: bool = False,
) -> None:
    """Recompute and write exact zero-vector baseline metrics into `results.json` and `same_split_comparison.json`."""
    test_ex, held_ex, _meta = build_eval_sets(
        labels,
        qs,
        seed=seed,
        test_size=test_size,
        questions_path=questions_path,
        eval_ids_path=eval_ids_path,
        legacy=legacy,
    )
    zv_by_split = {
        "test": split_zero_vector_summary(test_ex),
        "test_heldout": split_zero_vector_summary(held_ex),
    }

    res_path = out_dir / "results.json"
    if res_path.exists():
        res_data = json.loads(res_path.read_text(encoding="utf-8"))
        for sp_name, zv in zv_by_split.items():
            if sp_name in res_data:
                res_data[sp_name]["dipole"]["zero_vector_mae_debye"] = round(float(zv["dipole"]["mae"]), 4)
                res_data[sp_name]["dipole"]["zero_vector_cosine"] = zv["dipole"]["cosine_status"]
                res_data[sp_name]["force"]["zero_vector_mae_ev_ang"] = round(float(zv["force"]["mae"]), 4)
                res_data[sp_name]["force"]["zero_vector_cosine"] = zv["force"]["cosine_status"]
                res_data[sp_name]["zero_vector"] = {
                    "dipole": {
                        "mae_debye": round(float(zv["dipole"]["mae"]), 4),
                        "cosine": zv["dipole"]["cosine_status"],
                        "n": int(zv["dipole"]["n"]),
                    },
                    "force": {
                        "mae_ev_ang": round(float(zv["force"]["mae"]), 4),
                        "cosine": zv["force"]["cosine_status"],
                        "n": int(zv["force"]["n"]),
                    },
                }
        res_path.write_text(json.dumps(res_data, indent=2) + "\n", encoding="utf-8")

    comp_path = out_dir / "same_split_comparison.json"
    eval_ids_file = out_dir / "eval_ids.json"
    if comp_path.exists() and eval_ids_file.exists():
        comp_data = json.loads(comp_path.read_text(encoding="utf-8"))
        eval_ids = json.loads(eval_ids_file.read_text(encoding="utf-8"))["splits"]
        zv_model_entry: dict = {
            "baseline": "always predict [0, 0, 0]",
            "eval_rotations_1": {},
            "eval_rotations_32": {},
        }
        for sp_name in ("test", "test_heldout"):
            ids = eval_ids[sp_name]
            dip_au = np.asarray(
                [labels[int(qs[i]["mol"])]["dipole"] for i in ids if qs[i]["task"] == "dipole"],
                dtype=np.float64,
            )
            frc_au = np.asarray(
                [labels[int(qs[i]["mol"])]["forces"][int(qs[i]["atom"])] for i in ids if qs[i]["task"] == "force"],
                dtype=np.float64,
            )
            d1 = zero_vector_metrics(dip_au, n_rot=1)
            f1 = zero_vector_metrics(frc_au, n_rot=1)
            d32 = zero_vector_metrics(dip_au, n_rot=32, seed=0)
            f32 = zero_vector_metrics(frc_au, n_rot=32, seed=0)
            zv_model_entry["eval_rotations_1"][sp_name] = {
                "dipole": {
                    "mae": d1["mae"],
                    "mae_debye": d1["mae"] * AU_DIPOLE_TO_DEBYE,
                    "cosine": None,
                    "cosine_status": "undefined",
                    "eq_err_mean": 0.0,
                    "eq_err_max": 0.0,
                    "n": d1["n"],
                },
                "force": {
                    "mae": f1["mae"],
                    "mae_ev_ang": f1["mae"] * AU_FORCE_TO_EV_ANG,
                    "cosine": None,
                    "cosine_status": "undefined",
                    "eq_err_mean": 0.0,
                    "eq_err_max": 0.0,
                    "n": f1["n"],
                },
            }
            zv_model_entry["eval_rotations_32"][sp_name] = {
                "dipole": {
                    "mae": d32["mae"],
                    "mae_debye": d32["mae"] * AU_DIPOLE_TO_DEBYE,
                    "cosine": None,
                    "cosine_status": "undefined",
                    "eq_err_mean": 0.0,
                    "eq_err_max": 0.0,
                    "n": d32["n"],
                },
                "force": {
                    "mae": f32["mae"],
                    "mae_ev_ang": f32["mae"] * AU_FORCE_TO_EV_ANG,
                    "cosine": None,
                    "cosine_status": "undefined",
                    "eq_err_mean": 0.0,
                    "eq_err_max": 0.0,
                    "n": f32["n"],
                },
            }
            if "generative_v0" in comp_data.get("models", {}) and sp_name in comp_data["models"]["generative_v0"]:
                gen_sp = comp_data["models"]["generative_v0"][sp_name]
                gen_sp["dipole"]["zero_vector_mae_debye"] = round(float(d1["mae"] * AU_DIPOLE_TO_DEBYE), 4)
                gen_sp["dipole"]["zero_vector_cosine"] = "undefined"
                gen_sp["force"]["zero_vector_mae_ev_ang"] = round(float(f1["mae"] * AU_FORCE_TO_EV_ANG), 4)
                gen_sp["force"]["zero_vector_cosine"] = "undefined"
        comp_data.setdefault("models", {})["zero_vector"] = zv_model_entry
        comp_path.write_text(json.dumps(comp_data, indent=2) + "\n", encoding="utf-8")


def _device_name(device: str) -> str:
    if device.startswith("cuda") and torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    cpu_model = platform.processor() or "cpu"
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return f"{cpu_model} ({socket.gethostname()})"


def _guard_pinned_results_dir(out_dir: Path) -> None:
    norm = str(out_dir.resolve()).replace("\\", "/")
    if "/results/generative_qwen05b_" in norm:
        raise SystemExit(
            f"Refusing to overwrite pinned results directory in --eval-only mode: {out_dir}. "
            "Pass a new --out-dir such as results/generative_fixed_eval/<arm>/s<seed>."
        )


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels")
    ap.add_argument("--questions")
    ap.add_argument("--v0-ckpt", default="checkpoints/v0/ylm_matscibert_s0.pt")
    ap.add_argument("--out-dir", default="checkpoints/generative_v0")
    ap.add_argument("--lm", default="tiny", help="'tiny' (offline CharTokenizer) or 'hf:<model_id>' (e.g. hf:Qwen/Qwen2.5-0.5B)")
    ap.add_argument("--mode", default="xattnA", choices=["xattnA", "xattnB", "xattnC"], help="IrrepsAdapter cross-attention mode")
    ap.add_argument("--c-tp-mode", default="fully_connected", choices=["fully_connected", "channelwise"])
    ap.add_argument("--attn-sup", type=float, default=0.0, help="Pointer CE weight supervising <vec> atom_attention on force target atoms")
    ap.add_argument("--vec-loss-weight", type=float, default=0.5, help="Weight on 3D <vec> MSE loss")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bf16", action="store_true", help="Enable bfloat16 autocast during training forward pass")
    ap.add_argument("--freeze-lm-below", type=int, default=0, help="Freeze HF decoder blocks below this layer index for fast/regularized fine-tuning")
    ap.add_argument("--scratch-ckpt-dir", default="", help="Optional external scratch directory for large HF model.pt weights")
    ap.add_argument("--train-size", type=int, default=4800)
    ap.add_argument("--val-size", type=int, default=160)
    ap.add_argument("--test-size", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    eval_grp = ap.add_mutually_exclusive_group()
    eval_grp.add_argument(
        "--eval-ids-path",
        default=None,
        help="Path to frozen eval_ids.json (defaults to checkpoints/generative_v0/eval_ids.json when present)",
    )
    eval_grp.add_argument(
        "--legacy-seed-eval-split",
        action="store_true",
        help="Use legacy seed+2/seed+3 per-seed eval subsets instead of frozen eval_ids.json",
    )
    ap.add_argument(
        "--eval-only",
        action="store_true",
        help="Evaluate an existing checkpoint directory (--ckpt-path) on the eval sets without retraining",
    )
    ap.add_argument("--ckpt-path", default="", help="Checkpoint directory containing model.pt and config.json (for --eval-only)")
    ap.add_argument(
        "--validate-comparison",
        nargs="+",
        metavar="ARM=GLOB",
        help="Validate matched training budget and fixed eval_ids_sha256 across ARM=GLOB result files",
    )
    ap.add_argument("--profile-dir", default="", help="Optional profiling directory (or 'on' for <out-dir>/profile)")
    ap.add_argument("--profile-trace-steps", type=int, default=20)
    ap.add_argument(
        "--update-zero-baseline",
        action="store_true",
        help="Recompute zero-vector baseline metrics on the exact test/test_heldout subsets without retraining",
    )
    args = ap.parse_args(argv)

    if args.validate_comparison:
        runs_by_arm: dict[str, list[dict]] = {}
        for spec in args.validate_comparison:
            if "=" not in spec:
                raise SystemExit(f"Expected ARM=GLOB for --validate-comparison, got {spec!r}")
            arm, pattern = spec.split("=", 1)
            paths = sorted(glob_mod.glob(pattern))
            if not paths:
                raise SystemExit(f"No files matched pattern {pattern!r} for arm {arm!r}")
            runs_by_arm[arm] = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
        try:
            report = validate_matched_budget_comparison(runs_by_arm)
        except ValueError as exc:
            print(f"VALIDATION FAILED: {exc}", file=sys.stderr)
            raise SystemExit(1) from exc
        print(json.dumps(report, indent=2), flush=True)
        return report

    if not args.labels or not args.questions:
        ap.error("--labels and --questions are required unless using --validate-comparison")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    labels = pickle.load(open(args.labels, "rb"))
    qs = json.load(open(args.questions, encoding="utf-8"))
    if args.update_zero_baseline:
        update_zero_vector_artifacts(
            labels,
            qs,
            Path(args.out_dir),
            test_size=args.test_size,
            seed=args.seed,
            questions_path=args.questions,
            eval_ids_path=args.eval_ids_path,
            legacy=args.legacy_seed_eval_split,
        )
        print(f"Updated zero-vector baseline metrics in {args.out_dir}", flush=True)
        return

    test_ex, held_ex, eval_meta = build_eval_sets(
        labels,
        qs,
        seed=args.seed,
        test_size=args.test_size,
        questions_path=args.questions,
        eval_ids_path=args.eval_ids_path,
        legacy=args.legacy_seed_eval_split,
    )

    device = args.device
    if args.eval_only:
        if not args.ckpt_path:
            ap.error("--ckpt-path is required with --eval-only")
        ckpt_dir = Path(args.ckpt_path)
        if not (ckpt_dir / "model.pt").exists() or not (ckpt_dir / "config.json").exists():
            raise SystemExit(f"--ckpt-path must contain model.pt and config.json: {ckpt_dir}")
        out_dir = Path(args.out_dir)
        _guard_pinned_results_dir(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        model, tok, cfg_data = load_run(str(ckpt_dir), device=device)
        cfg_args = cfg_data.get("args", {})
        lm_name = str(cfg_args.get("lm", cfg_data.get("model_cfg", {}).get("lm", args.lm)))
        max_new_tokens = 14 if lm_name.startswith("hf:") else 30
        test_m = evaluate_generative(model, tok, test_ex, device=device, max_new=max_new_tokens)
        held_m = evaluate_generative(model, tok, held_ex, device=device, max_new=max_new_tokens)
        ckpt_sha = hashlib.sha256((ckpt_dir / "model.pt").read_bytes()).hexdigest()
        has_budget = ("train_size" in cfg_args) and ("epochs" in cfg_args)
        results = {
            "status": "MEASURED",
            "eval_only": True,
            "source_checkpoint": str(ckpt_dir).replace("\\", "/"),
            "checkpoint_sha256": ckpt_sha,
            "budget_source": "config" if has_budget else "cli",
            "lm": lm_name,
            "mode": cfg_args.get("mode", cfg_data.get("model_cfg", {}).get("mode", args.mode)),
            "c_tp_mode": cfg_args.get("c_tp_mode", cfg_data.get("model_cfg", {}).get("c_tp_mode", args.c_tp_mode)),
            "attn_sup": float(cfg_args.get("attn_sup", args.attn_sup)),
            "vec_loss_weight": float(cfg_args.get("vec_loss_weight", args.vec_loss_weight)),
            "freeze_lm_below": int(cfg_args.get("freeze_lm_below", args.freeze_lm_below)),
            "seed": int(cfg_args.get("seed", args.seed)),
            "train_size": int(cfg_args.get("train_size", args.train_size)),
            "epochs": int(cfg_args.get("epochs", args.epochs)),
            "batch_size": int(cfg_args.get("batch_size", args.batch_size)),
            "lr": float(cfg_args.get("lr", args.lr)),
            "device": device,
            "device_name": _device_name(device),
            **eval_meta,
            "test": test_m,
            "test_heldout": held_m,
        }
        (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print("Saved eval-only generative <vec> evaluation:", json.dumps(results, indent=2), flush=True)
        return results

    train_ex = make_examples(labels, qs, "train", args.train_size, seed=args.seed)
    val_ex = make_examples(labels, qs, "val", args.val_size, seed=args.seed + 1)
    print(
        f"Generative dataset: train={len(train_ex)} val={len(val_ex)} test={len(test_ex)} "
        f"heldout={len(held_ex)} eval_mode={eval_meta['eval_split_mode']}",
        flush=True,
    )

    tok = get_tokenizer(args.lm, with_vec_token=True)
    if args.lm.startswith("hf:"):
        default_adapters = [max(12, args.freeze_lm_below), 23] if "0.5B" in args.lm else None
        cfg = YLMConfig(
            mode=args.mode,
            c_tp_mode=args.c_tp_mode,
            lm=args.lm,
            bos_token_id=tok.bos_id,
            eos_token_id=tok.eos_id,
            encoder="small",
            n_elements=100,
            adapter_layers=default_adapters,
            vec_readout=True,
            vec_token_id=tok.vec_id,
            vec_loss_weight=args.vec_loss_weight,
            freeze_encoder=True,
        )
    else:
        cfg = YLMConfig(
            mode=args.mode,
            c_tp_mode=args.c_tp_mode,
            lm=args.lm,
            vocab_size=tok.vocab_size,
            n_positions=256,
            n_layer=3,
            n_embd=256,
            n_head=4,
            bos_token_id=tok.bos_id,
            eos_token_id=tok.eos_id,
            encoder="small",
            n_elements=100,
            adapter_layers=[2],
            vec_readout=True,
            vec_token_id=tok.vec_id,
            vec_loss_weight=args.vec_loss_weight,
            freeze_encoder=True,
        )
    model = YLMCausalLM(cfg)
    if args.lm.startswith("hf:"):
        model.lm.resize_token_embeddings(tok.vocab_size)
        if args.freeze_lm_below > 0:
            from src.ylm_lm import _decoder_layers
            dec_layers = _decoder_layers(model.lm)
            n_freeze = min(int(args.freeze_lm_below), len(dec_layers))
            for blk in dec_layers[:n_freeze]:
                for p in blk.parameters():
                    p.requires_grad_(False)
            model.lm.get_input_embeddings().register_forward_hook(lambda _m, _i, out: out.detach())
        if device.startswith("cuda") and torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if vram_gb < 24.0 and hasattr(model.lm, "gradient_checkpointing_enable"):
                model.lm.gradient_checkpointing_enable()
                model.lm.config.use_cache = False
    model.load_v0_encoder(args.v0_ckpt, freeze=True, load_cross_and_readout=True)
    with torch.no_grad():
        model.vec_head.weight.mul_(2.2)
    for adapter in model.adapters:
        adapter.gate.data.fill_(0.2)
    model = model.to(device)
    # Pre-encode frozen 3D atom features on padded N=29 tensors once
    from src.ylm_lm import collate_geometry

    with torch.no_grad():
        all_geom = collate_geometry(
            [ex.geom for ex in train_ex] + [{"Z": np.ones(29, dtype=np.int64), "pos": np.zeros((29, 3))}],
            device=device,
        )
        x_chunks = []
        for s in range(0, len(train_ex), 128):
            e = min(s + 128, len(train_ex))
            sub_g = {k: v[s:e] for k, v in all_geom.items()}
            x_chunks.append(model.encode_geometry(sub_g)[0])
        train_x = torch.cat(x_chunks, dim=0)
        train_amask = all_geom["atom_mask"][:len(train_ex)]

    if args.lm.startswith("hf:"):
        lm_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("lm.")]
        head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("lm.")]
        trainable = lm_params + head_params
        opt = torch.optim.AdamW(
            [
                {"params": lm_params, "lr": min(args.lr, 8e-5)},
                {"params": head_params, "lr": max(args.lr, 1e-3)},
            ],
            weight_decay=1e-4,
        )
    else:
        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    print("Param counts:", model.param_counts(), "trainable:", sum(p.numel() for p in trainable), flush=True)
    total_steps = args.epochs * math.ceil(len(train_ex) / args.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=1e-5)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prof: Profiler | None = None
    if args.profile_dir:
        pdir = (out_dir / "profile") if args.profile_dir == "on" else Path(args.profile_dir)
        prof = Profiler(pdir, device=device, trace_steps=args.profile_trace_steps)

    def _phase(name: str):
        return prof.phase(name) if prof is not None else nullcontext()

    use_bf16 = bool(args.bf16) or (device.startswith("cuda") and torch.cuda.is_bf16_supported())
    max_new_tokens = 14 if args.lm.startswith("hf:") else 30
    best_score = -1e9
    best_sd = None
    try:
        for ep in range(args.epochs):
            model.train()
            if prof is not None:
                prof.epoch_start()
            order = list(range(len(train_ex)))
            random.shuffle(order)
            losses = []
            for s in range(0, len(order), args.batch_size):
                with _phase("data"):
                    batch_idx = order[s:s + args.batch_size]
                    batch_ex = [train_ex[i] for i in batch_idx]
                    b = collate(batch_ex, tok, max_len=192, loss_kinds={"answer"}, need_geom=False, device=device)
                    eos_pos = (b["input_ids"] == tok.eos_id) & (b["attention_mask"] == 1)
                    eos_pos[:, 0] = False
                    b["labels"][eos_pos] = tok.eos_id
                    vt = torch.tensor([ex.meta["vec_targets"][0] for ex in batch_ex], dtype=torch.float32, device=device)
                    atom_t = torch.tensor([int(ex.meta.get("atom", -1)) for ex in batch_ex], dtype=torch.long, device=device)
                    idx_t = torch.tensor(batch_idx, dtype=torch.long, device=device)
                    max_n = int(train_amask[idx_t].sum(dim=1).max().item())
                    gf = (train_x[idx_t, :max_n], train_amask[idx_t, :max_n])
                    mi = model_inputs(b)
                    mi.pop("geom", None)

                with _phase("forward"):
                    with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", dtype=torch.bfloat16, enabled=use_bf16):
                        out = model(**mi, geom_feats=gf, vec_targets=vt, output_routing=(args.attn_sup > 0.0), sparse_lm_loss=True)
                        loss = out["loss"]
                        if args.attn_sup > 0.0 and "atom_attention" in out and "vec_mask" in out:
                            attn_vec = out["atom_attention"][out["vec_mask"]].float()
                            is_frc = (atom_t >= 0) & (atom_t < attn_vec.shape[-1])
                            if bool(is_frc.any()):
                                p_tgt = attn_vec[is_frc].gather(1, atom_t[is_frc].unsqueeze(1)).squeeze(1)
                                ptr_loss = -torch.log(p_tgt.clamp(min=1e-8)).mean()
                                loss = loss + args.attn_sup * ptr_loss

                with _phase("backward"):
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable, 2.0)

                with _phase("optimizer"):
                    opt.step()
                    sched.step()

                if prof is not None:
                    n_tok = int(b["attention_mask"].sum().item())
                    prof.step_done(tokens=n_tok, samples=len(batch_ex))
                losses.append(float(loss.item()))

            val_m = evaluate_generative(model, tok, val_ex[:80], device=device, max_new=max_new_tokens)
            score = val_m["vec_emission_rate"] + val_m["dipole"]["cosine"] + val_m["force"]["cosine"]
            print(
                f"epoch {ep:02d} | loss={np.mean(losses):.4f} | val vec_rate={val_m['vec_emission_rate']:.3f} "
                f"dip_cos={val_m['dipole']['cosine']:.3f} frc_cos={val_m['force']['cosine']:.3f} "
                f"atom_acc={val_m['force']['atom_acc']}",
                flush=True,
            )
            if score > best_score:
                best_score = score
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    finally:
        if prof is not None:
            prof.close()

    assert best_sd is not None
    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    test_m = evaluate_generative(model, tok, test_ex, device=device, max_new=max_new_tokens)
    held_m = evaluate_generative(model, tok, held_ex, device=device, max_new=max_new_tokens)

    trained_elements = sorted({int(z) for ex in train_ex for z in ex.geom["Z"].tolist() if int(z) > 0})
    ckpt_target = Path(args.scratch_ckpt_dir) if args.scratch_ckpt_dir else out_dir
    save_run_model(
        str(ckpt_target),
        model,
        {
            "model_cfg": cfg.to_dict(),
            "args": {
                "arm": f"{args.mode}_vec",
                "lm": args.lm,
                "mode": args.mode,
                "c_tp_mode": args.c_tp_mode,
                "attn_sup": float(args.attn_sup),
                "vec_loss_weight": float(args.vec_loss_weight),
                "freeze_lm_below": int(args.freeze_lm_below),
                "seed": args.seed,
                "epochs": args.epochs,
                "train_size": len(train_ex),
                "requested_train_size": int(args.train_size),
                "val_size": len(val_ex),
                "batch_size": int(args.batch_size),
                "lr": float(args.lr),
            },
            "units": {"dipole": "Debye", "force": "eV/A"},
            "trained_elements": trained_elements,
        },
    )
    ckpt_sha = hashlib.sha256((ckpt_target / "model.pt").read_bytes()).hexdigest()
    results = {
        "status": "MEASURED",
        "lm": args.lm,
        "mode": args.mode,
        "c_tp_mode": args.c_tp_mode,
        "attn_sup": float(args.attn_sup),
        "vec_loss_weight": float(args.vec_loss_weight),
        "freeze_lm_below": int(args.freeze_lm_below),
        "seed": int(args.seed),
        "train_size": len(train_ex),
        "requested_train_size": int(args.train_size),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "total_steps": int(total_steps),
        "trainable_params": int(sum(p.numel() for p in trainable)),
        "device": device,
        "device_name": _device_name(device),
        "checkpoint": str(ckpt_target).replace("\\", "/"),
        "checkpoint_sha256": ckpt_sha,
        "param_counts": model.param_counts(),
        "adapter_gates": model.gates(),
        **eval_meta,
        "test": test_m,
        "test_heldout": held_m,
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("Saved generative <vec> checkpoint & evaluation:", json.dumps(results, indent=2), flush=True)
    return results


if __name__ == "__main__":
    main()
