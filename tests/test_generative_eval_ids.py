"""Tests for frozen seed-invariant eval IDs and matched-budget validation in generative YLM (issue #142)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import pickle

import numpy as np
import pytest

from src.provenance import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC65 = importlib.util.spec_from_file_location("gen_ylm_65", REPO_ROOT / "scripts" / "65_train_generative_ylm.py")
MOD = importlib.util.module_from_spec(SPEC65)
assert SPEC65.loader is not None
SPEC65.loader.exec_module(MOD)


def _make_synthetic_dataset(tmp_path: Path, n_mols: int = 30, eval_limit: int = 12):
    rng = np.random.default_rng(42)
    labels = []
    questions = []
    for m in range(n_mols):
        n_at = 4
        # Ensure dipole and forces have norm well above 0.05 in physical units
        dip = rng.uniform(0.5, 1.5, size=(3,)).astype(np.float64)
        frc = rng.uniform(0.05, 0.2, size=(n_at, 3)).astype(np.float64)
        labels.append({
            "numbers": [6, 8, 1, 1],
            "pos": rng.normal(size=(n_at, 3)).astype(np.float64),
            "dipole": dip,
            "forces": frc,
        })
    for m in range(n_mols):
        for sp in ("train", "val", "test", "test_heldout"):
            questions.append({"mol": m, "split": sp, "task": "dipole", "atom": -1, "question": f"dipole {sp} m{m}"})
            questions.append({"mol": m, "split": sp, "task": "force", "atom": 0, "question": f"force {sp} m{m} a0"})
    lp = tmp_path / "labels.pkl"
    qp = tmp_path / "questions.json"
    lp.write_bytes(pickle.dumps(labels))
    qp.write_text(json.dumps(questions), encoding="utf-8")

    # Build a valid fixed eval_ids.json from seed=0 (test=seed+2, heldout=seed+3)
    t0 = MOD.make_examples(labels, questions, "test", eval_limit, seed=2)
    h0 = MOD.make_examples(labels, questions, "test_heldout", eval_limit, seed=3)
    splits = {"test": [ex.meta["qid"] for ex in t0], "test_heldout": [ex.meta["qid"] for ex in h0]}
    eval_ids = {
        "id_space": "global",
        "questions_sha256": file_sha256(qp),
        "ids_sha256": MOD.eval_ids_sha256(splits),
        "splits": splits,
    }
    ep = tmp_path / "eval_ids.json"
    ep.write_text(json.dumps(eval_ids, indent=2), encoding="utf-8")
    return labels, questions, lp, qp, ep


def test_fixed_ids_identical_across_seeds_and_legacy_differs(tmp_path):
    labels, qs, _lp, qp, ep = _make_synthetic_dataset(tmp_path)
    qids_by_seed = {}
    shas_by_seed = {}
    for seed in (0, 1, 2):
        te, he, meta = MOD.build_eval_sets(
            labels, qs, seed=seed, test_size=12, questions_path=str(qp), eval_ids_path=str(ep), legacy=False
        )
        assert meta["eval_split_mode"] == "fixed_ids"
        qids_by_seed[seed] = ([ex.meta["qid"] for ex in te], [ex.meta["qid"] for ex in he])
        shas_by_seed[seed] = meta["eval_ids_sha256"]
    assert qids_by_seed[0] == qids_by_seed[1] == qids_by_seed[2]
    assert shas_by_seed[0] == shas_by_seed[1] == shas_by_seed[2]

    # Legacy mode shifts test/heldout with seed+2 / seed+3 so seed 0 != seed 1
    te0, he0, m0 = MOD.build_eval_sets(labels, qs, seed=0, test_size=12, questions_path=str(qp), legacy=True)
    te1, _he1, m1 = MOD.build_eval_sets(labels, qs, seed=1, test_size=12, questions_path=str(qp), legacy=True)
    assert m0["eval_split_mode"] == "legacy_seed_offset"
    assert [ex.meta["qid"] for ex in te0] != [ex.meta["qid"] for ex in te1]
    # Legacy bug: seed 0's test_heldout (seed+3=3) equals seed 1's test (seed+2=3) modulo split filter
    assert m0["eval_ids_sha256"] != m1["eval_ids_sha256"]


def test_committed_eval_ids_integrity():
    p = MOD.DEFAULT_EVAL_IDS_PATH
    assert p.exists(), f"Missing committed eval_ids.json at {p}"
    payload = json.loads(p.read_text(encoding="utf-8"))
    assert payload["id_space"] == "global"
    assert len(payload["splits"]["test"]) == 200
    assert len(payload["splits"]["test_heldout"]) == 200
    assert MOD.eval_ids_sha256(payload["splits"]) == payload["ids_sha256"]


def test_eval_ids_questions_sha_mismatch_exits(tmp_path):
    _labels, _qs, _lp, qp, ep = _make_synthetic_dataset(tmp_path)
    bad_q = tmp_path / "other_questions.json"
    bad_q.write_text("[]", encoding="utf-8")
    with pytest.raises(SystemExit, match="questions_sha256 mismatch"):
        MOD.load_fixed_eval_ids(ep, str(bad_q))


def test_validate_matched_budget_comparison():
    def _run(seed, *, train_size=12000, epochs=7, batch_size=32, lr=2e-3, mode="fixed_ids", sha="abc123"):
        return {
            "seed": seed,
            "train_size": train_size,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "eval_split_mode": mode,
            "eval_ids_sha256": sha,
        }

    ok = MOD.validate_matched_budget_comparison({
        "xattnA": [_run(0), _run(1), _run(2)],
        "xattnC_attn0": [_run(0), _run(1), _run(2)],
    })
    assert ok["matched"] is True and ok["train_size"] == 12000 and ok["epochs"] == 7

    with pytest.raises(ValueError, match="train_size"):
        MOD.validate_matched_budget_comparison({
            "xattnA": [_run(0, train_size=4800)],
            "xattnC": [_run(0, train_size=12000)],
        })

    with pytest.raises(ValueError, match="epochs"):
        MOD.validate_matched_budget_comparison({
            "xattnA": [_run(0, epochs=5)],
            "xattnC": [_run(0, epochs=7)],
        })

    with pytest.raises(ValueError, match="eval_ids_sha256"):
        MOD.validate_matched_budget_comparison({
            "xattnA": [_run(0, sha="aaa")],
            "xattnC": [_run(0, sha="bbb")],
        })

    with pytest.raises(ValueError, match="--eval-only"):
        MOD.validate_matched_budget_comparison({
            "xattnA": [_run(0, mode="legacy_seed_offset", sha=None)],
        })

    with pytest.raises(ValueError, match="Seed set mismatch"):
        MOD.validate_matched_budget_comparison({
            "xattnA": [_run(0), _run(1)],
            "xattnC": [_run(0)],
        })


def test_eval_ids_path_and_legacy_mutually_exclusive(tmp_path):
    _labels, _qs, lp, qp, ep = _make_synthetic_dataset(tmp_path)
    with pytest.raises(SystemExit) as exc:
        MOD.main([
            "--labels", str(lp),
            "--questions", str(qp),
            "--eval-ids-path", str(ep),
            "--legacy-seed-eval-split",
        ])
    assert exc.value.code == 2


def test_eval_only_roundtrip_and_profiling(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    v0_ckpt = REPO_ROOT / "checkpoints" / "v0" / "ylm_matscibert_s0.pt"
    if not v0_ckpt.exists():
        pytest.skip("v0 encoder checkpoint not present")
    # Cap decode length to keep the real CPU roundtrip fast while exercising model, save/load, and eval_ids.
    orig_decode = MOD.decode_with_vectors
    monkeypatch.setattr(MOD, "decode_with_vectors", lambda m, t, p, max_new=2, **kw: orig_decode(m, t, p, max_new=2, **kw))
    _labels, _qs, lp, qp, ep = _make_synthetic_dataset(tmp_path, n_mols=8, eval_limit=4)
    train_out = tmp_path / "train_run"
    res_train = MOD.main([
        "--labels", str(lp),
        "--questions", str(qp),
        "--v0-ckpt", str(v0_ckpt),
        "--out-dir", str(train_out),
        "--lm", "tiny",
        "--mode", "xattnA",
        "--train-size", "4",
        "--val-size", "2",
        "--test-size", "4",
        "--epochs", "1",
        "--batch-size", "4",
        "--seed", "0",
        "--device", "cpu",
        "--eval-ids-path", str(ep),
        "--profile-dir", "on",
        "--profile-trace-steps", "1",
    ])
    assert res_train["eval_split_mode"] == "fixed_ids"
    assert (train_out / "profile" / "summary.json").exists()

    eval_out = tmp_path / "eval_only_run"
    res_eval = MOD.main([
        "--labels", str(lp),
        "--questions", str(qp),
        "--out-dir", str(eval_out),
        "--eval-only",
        "--ckpt-path", str(train_out),
        "--device", "cpu",
        "--eval-ids-path", str(ep),
    ])
    assert res_eval["eval_only"] is True
    assert res_eval["eval_ids_sha256"] == res_train["eval_ids_sha256"]
    assert res_eval["checkpoint_sha256"] == res_train["checkpoint_sha256"]
    assert res_eval["train_size"] == res_train["train_size"]
    assert res_eval["epochs"] == res_train["epochs"]
