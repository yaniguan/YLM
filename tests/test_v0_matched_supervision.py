"""Tests for matched pointer supervision parity in Wave-2 v0 comparison (issue #140)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import pickle

import numpy as np
import pytest
import torch
from e3nn import o3

from src.attn_supervision import attention_supervision_loss

REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "v0_equivariant_68", REPO_ROOT / "scripts" / "68_v0_equivariant_comparison.py"
)
MOD = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MOD)


def test_arm_catalog_supervision_parity():
    for arm in ("equillm_minilm_attn0p1", "equillm_matscibert_attn0p1", "ylm_optC_cw_minilm"):
        assert arm in MOD.ARM_CATALOG
    assert MOD.ARM_CATALOG["equillm_minilm_attn0p1"]["attn_sup"] == 0.1
    assert MOD.ARM_CATALOG["equillm_minilm_attn0p1"]["text"] == "minilm"
    assert MOD.ARM_CATALOG["equillm_matscibert_attn0p1"]["attn_sup"] == 0.1
    assert MOD.ARM_CATALOG["equillm_matscibert_attn0p1"]["text"] == "matscibert"
    assert MOD.ARM_CATALOG["ylm_optC_cw_minilm"]["attn_sup"] == 0.0
    assert MOD.ARM_CATALOG["ylm_optC_cw_minilm"]["text"] == "minilm"
    for arm_name, spec in MOD.ARM_CATALOG.items():
        assert "attn_sup" in spec, f"{arm_name} missing explicit attn_sup"
    for ylm_arm, base_arm in MOD.MATCHED_PAIRS:
        MOD.assert_matched_supervision(ylm_arm, base_arm)


def test_equillm_receives_pointer_gradient_when_attn_sup_positive():
    torch.manual_seed(0)
    irreps = o3.Irreps("8x0e + 2x0o + 4x1o + 2x1e + 2x2e")
    spec_sup = MOD.ARM_CATALOG["equillm_minilm_attn0p1"]
    spec_plain = MOD.ARM_CATALOG["equillm_minilm"]
    mdl = MOD.build_arm_model(spec_sup, text_dim=32, irreps_out=irreps, tiny=True)

    B, N, T = 4, 6, 8
    x = torch.randn(B, N, irreps.dim)
    pos = torch.randn(B, N, 3)
    am = torch.ones(B, N, dtype=torch.bool)
    am[:, -1] = False
    tx = torch.randn(B, T, 32)
    tm = torch.ones(B, T, dtype=torch.bool)
    tk = torch.ones(B, dtype=torch.long)  # force task
    at = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    tgt = torch.randn(B, 3)

    y, attn = mdl(x, pos, am, tx, tm, tk)
    assert attn is not None and attn.shape == (B, N)
    loss_sup = MOD.compute_arm_loss(spec_sup, y, attn, tgt, at, tk, am)
    loss_plain = MOD.compute_arm_loss(spec_plain, y, attn, tgt, at, tk, am)
    expected_delta = 0.1 * attention_supervision_loss(attn, at, tk, am)
    assert torch.allclose(loss_sup - loss_plain, expected_delta, atol=1e-6)

    mdl.zero_grad()
    ptr_only = 0.1 * attention_supervision_loss(attn, at, tk, am)
    ptr_only.backward()
    grad = mdl.atom_score.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and float(grad.abs().sum().item()) > 0.0


def test_compute_arm_loss_rejects_missing_attn():
    y = torch.zeros(2, 3)
    tgt = torch.zeros(2, 3)
    at = torch.zeros(2, dtype=torch.long)
    tk = torch.ones(2, dtype=torch.long)
    am = torch.ones(2, 4, dtype=torch.bool)
    with pytest.raises(ValueError, match="attn=None"):
        MOD.compute_arm_loss({"attn_sup": 0.1}, y, None, tgt, at, tk, am)


def test_matched_pair_check_catches_mismatch():
    with pytest.raises(ValueError, match="attn_sup"):
        MOD.assert_matched_supervision("ylm_optC_cw_attn0p1_minilm", "equillm_minilm")
    with pytest.raises(ValueError, match="text"):
        MOD.assert_matched_supervision("ylm_optC_cw_attn0p1_minilm", "equillm_matscibert_attn0p1")


def _fake_run(arm: str, seed: int, *, epochs: int = 25, attn_sup: float | None = None, frc_mae: float = 0.01) -> dict:
    spec = dict(MOD.ARM_CATALOG[arm])
    if attn_sup is not None:
        spec["attn_sup"] = attn_sup
    split_block = {
        "dipole": {"mae": 0.02, "cosine": 0.9, "eq_err_mean": 1e-6, "eq_err_max": 2e-6, "atom_acc": None},
        "force": {"mae": frc_mae, "cosine": 0.95, "eq_err_mean": 1e-6, "eq_err_max": 2e-6, "atom_acc": 0.99},
    }
    return {
        "status": "MEASURED",
        "arm": arm,
        "spec": spec,
        "seed": seed,
        "trainable_params": 1000,
        "encoder_mode": "frozen",
        "epochs": epochs,
        "eval_rotations": 4,
        "test": split_block,
        "test_o3": split_block,
        "test_heldout": split_block,
        "test_heldout_o3": split_block,
    }


def test_summarize_flags_epoch_and_seed_mismatch_and_stale_spec(tmp_path):
    # Case 1: matched pair succeeds
    d_ok = tmp_path / "ok"
    for s in (0, 1):
        for arm, mae in (("ylm_optC_cw_attn0p1_minilm", 0.006), ("equillm_minilm_attn0p1", 0.007)):
            p = d_ok / f"{arm}_s{s}" / "results.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(_fake_run(arm, s, epochs=25, frc_mae=mae)), encoding="utf-8")
    s_ok = MOD.summarize_directory(d_ok)
    assert len(s_ok["matched_pairs"]) == 1 and s_ok["unmatched_pairs"] == []
    assert abs(s_ok["matched_pairs"][0]["delta_test_force_mae"] - (-0.001)) < 1e-6

    # Case 2: epoch mismatch and seed mismatch go to unmatched_pairs
    d_bad = tmp_path / "bad"
    for s in (0, 1):
        p = d_bad / f"ylm_optC_cw_attn0p1_minilm_s{s}" / "results.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(_fake_run("ylm_optC_cw_attn0p1_minilm", s, epochs=25)), encoding="utf-8")
    p = d_bad / "equillm_minilm_attn0p1_s0" / "results.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(_fake_run("equillm_minilm_attn0p1", 0, epochs=30)), encoding="utf-8")
    s_bad = MOD.summarize_directory(d_bad)
    assert s_bad["matched_pairs"] == []
    assert len(s_bad["unmatched_pairs"]) == 1
    reasons = " ".join(s_bad["unmatched_pairs"][0]["reasons"])
    assert "seed sets differ" in reasons and "epochs differs" in reasons

    # Case 3: stale spec.attn_sup raises ValueError
    d_stale = tmp_path / "stale"
    p = d_stale / "equillm_minilm_attn0p1_s0" / "results.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(_fake_run("equillm_minilm_attn0p1", 0, attn_sup=0.0)), encoding="utf-8")
    with pytest.raises(ValueError, match="attn_sup"):
        MOD.summarize_directory(d_stale)


def test_tiny_matched_supervision_pipeline_smoke_with_profiling(tmp_path):
    rng = np.random.default_rng(7)
    labels = []
    questions = []
    for m in range(12):
        n_at = 5
        labels.append({
            "numbers": [6, 8, 1, 1, 1],
            "pos": rng.normal(size=(n_at, 3)).astype(np.float32),
            "dipole": rng.normal(size=(3,)).astype(np.float32),
            "forces": rng.normal(size=(n_at, 3)).astype(np.float32),
        })
        sp = ["train", "train", "val", "test", "test_heldout"][m % 5]
        if m < 4:
            sp = "train"
        questions.append({"mol": m, "split": sp, "task": "dipole", "atom": -1, "question": f"dipole of mol {m}"})
        questions.append({"mol": m, "split": sp, "task": "force", "atom": 0, "question": f"force on atom 0 of mol {m}"})
    lp = tmp_path / "labels.pkl"
    qp = tmp_path / "questions.json"
    lp.write_bytes(pickle.dumps(labels))
    qp.write_text(json.dumps(questions), encoding="utf-8")
    out_dir = tmp_path / "out"
    summary = MOD.run_comparison([
        "--labels", str(lp),
        "--questions", str(qp),
        "--text-dir", str(tmp_path),
        "--arms", "equillm_minilm_attn0p1", "ylm_optC_cw_attn0p1_minilm",
        "--seeds", "0",
        "--epochs", "1",
        "--eval-rotations", "2",
        "--tiny",
        "--device", "cpu",
        "--out-dir", str(out_dir),
        "--profile-dir", "on",
        "--profile-trace-steps", "1",
    ])
    assert len(summary["matched_pairs"]) == 1
    assert summary["unmatched_pairs"] == []
    assert (out_dir / "equillm_minilm_attn0p1_s0" / "profile" / "summary.json").exists()
    assert (out_dir / "equillm_minilm_attn0p1_s0" / "profile" / "trace.json").exists()
