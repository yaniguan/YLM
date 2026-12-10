"""Tests for the Geo2Seq-style canonical frame, serializer and text-only baseline script (issue #137)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import pickle

import numpy as np
import pytest

from src.geo2seq import (
    canonical_frame,
    canonical_ranks,
    format_vector_answer,
    frame_equivariance_check,
    parse_geo2seq,
    parse_vector_answer,
    random_o3_matrices,
    rotate_back,
    serialize_geo2seq,
    vector_to_local,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("geo2seq_72", REPO_ROOT / "scripts" / "72_geo2seq_text_baseline.py")
MOD = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MOD)
ANG = 1.0 / 0.529177210903


def _ethanol_bohr():
    z = [6, 6, 8, 1, 1, 1, 1, 1, 1]
    pos = np.array([
        [-1.17, -0.39, 0.00], [0.17, 0.33, 0.00], [1.19, -0.65, 0.00], [-1.29, -1.03, 0.88],
        [-1.29, -1.03, -0.88], [-2.00, 0.32, 0.00], [0.25, 0.97, 0.89], [0.25, 0.97, -0.89], [2.04, -0.20, 0.10],
    ])
    return z, pos * ANG


def _hcn_bohr():
    return [1, 6, 7], np.array([[-1.07, 0.0, 0.0], [0.0, 0.0, 0.0], [1.16, 0.0, 0.0]]) * ANG


def test_frame_is_exactly_o3_equivariant_and_serialization_invariant():
    z, pos = _ethanol_bohr()
    ranks = canonical_ranks(z, pos)
    s0, f0 = serialize_geo2seq(z, pos, 2, ranks)
    assert not f0.degenerate and not f0.planar
    assert np.allclose(f0.axes.T @ f0.axes, np.eye(3), atol=1e-12)
    v = np.array([0.4, -1.2, 0.7])
    for Q in random_o3_matrices(40, seed=3):
        s1, f1 = serialize_geo2seq(z, pos @ Q.T, 2, ranks)
        assert s1 == s0
        np.testing.assert_allclose(f1.axes, Q @ f0.axes, atol=1e-12)
        np.testing.assert_allclose(rotate_back(v, f1), Q @ rotate_back(v, f0), atol=1e-12)


def test_roundtrip_parse_and_answer_format():
    z, pos = _ethanol_bohr()
    s, fr = serialize_geo2seq(z, pos, 1)
    zs, xyz, q = parse_geo2seq(s)
    assert [z[i] for i in fr.order] == zs and fr.order[q] == 1
    rebuilt = np.empty_like(pos)
    rebuilt[fr.order] = xyz @ fr.axes.T + fr.origin
    # 2-decimal r (Angstrom) and angles bound the reconstruction error
    assert np.abs(rebuilt - pos).max() < 0.05
    f = np.array([0.123, -1.987, 0.004])
    txt = format_vector_answer(vector_to_local(f, fr))
    back = rotate_back(parse_vector_answer(txt), fr)
    assert np.abs(back - f).max() < 0.01
    assert parse_vector_answer("no numbers here") is None
    assert format_vector_answer(np.array([-0.0001, 0.0, 1.0])) == "0.00 0.00 1.00"


def test_degenerate_and_planar_flags():
    z, pos = _hcn_bohr()
    assert canonical_frame(z, pos, 2).degenerate
    # Planar formaldehyde: rotations and reflections both exact for the in-plane rotate-back
    zf = [6, 8, 1, 1]
    pf = np.array([[0, 0, 0], [1.21, 0, 0], [-0.58, 0.94, 0], [-0.58, -0.94, 0]], dtype=float) * ANG
    chk = frame_equivariance_check(zf, pf, 1, n_transforms=20, seed=0)
    assert chk["planar"] and not chk["degenerate"]
    assert chk["vec_rel_err"] < 1e-10
    chk3 = frame_equivariance_check(*_ethanol_bohr(), 0, n_transforms=20, seed=1)
    assert chk3["vec_rel_err"] < 1e-10 and chk3["string_match"] == 1.0


def test_frame_check_mode_writes_json(tmp_path):
    res = MOD.main(["--frame-check", "--n-transforms", "4", "--out-dir", str(tmp_path)])
    saved = json.loads((tmp_path / "frame_check.json").read_text())
    assert saved["n_query_pairs"] == res["n_query_pairs"] > 0
    assert saved["non_degenerate_non_planar"]["max_vec_rel_err"] < 1e-10


@pytest.mark.filterwarnings("ignore")
def test_tiny_lm_finetune_smoke(tmp_path):
    rng = np.random.default_rng(0)
    labels, questions = [], []
    z0, p0 = _ethanol_bohr()
    for m in range(12):
        Q = random_o3_matrices(1, seed=m)[0]
        labels.append({"numbers": z0, "pos": p0 @ Q.T, "forces": rng.normal(scale=0.02, size=(len(z0), 3)), "dipole": rng.normal(size=3)})
        split = "train" if m < 8 else ("val" if m < 9 else ("test" if m < 11 else "test_heldout"))
        for a in (0, 2):
            questions.append({"mol": m, "atom": a, "task": "force", "split": split, "question": f"What is the force on atom {a}?"})
        questions.append({"mol": m, "atom": -1, "task": "dipole", "split": split, "question": "What is the dipole?"})
    lp, qp, ep = tmp_path / "labels.pkl", tmp_path / "q.json", tmp_path / "ids.json"
    lp.write_bytes(pickle.dumps(labels))
    qp.write_text(json.dumps(questions))
    ids = {sp: [i for i, q in enumerate(questions) if q["split"] == sp] for sp in ("test", "test_heldout")}
    ep.write_text(json.dumps({"splits": ids}))
    out = MOD.main([
        "--labels", str(lp), "--questions", str(qp), "--eval-ids", str(ep), "--lm", "tiny",
        "--train-size", "16", "--val-size", "2", "--epochs", "1", "--batch-size", "8", "--lr", "1e-3",
        "--max-new", "6", "--eq-items", "2", "--device", "cpu", "--out-dir", str(tmp_path / "out"),
    ])
    assert (tmp_path / "out" / "s0" / "results.json").exists()
    for sp, n_force in (("test", 4), ("test_heldout", 2)):
        assert out[sp]["all"]["n"] == n_force  # dipole IDs are skipped
        assert 0.0 <= out[sp]["parse_rate"] <= 1.0
        assert out[sp]["o3_equivariance"]["prompt_identical_rate"] == 1.0
