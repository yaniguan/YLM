"""Unit tests for Wave-2 ChemSemanticQA functional-group perception and O(3) heads."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import pickle

import numpy as np
import torch
from e3nn import o3

REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "chem_sem_67", REPO_ROOT / "scripts" / "67_chem_semantic_benchmark.py"
)
MOD = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MOD)
ANG = MOD.ANG_TO_BOHR


def _formaldehyde_bohr():
    # H2C=O: C(0), O(1) at 1.21 A, H(2), H(3)
    z = [6, 8, 1, 1]
    pos_ang = np.array([
        [0.00, 0.00, 0.00],
        [1.21, 0.00, 0.00],
        [-0.58, 0.94, 0.00],
        [-0.58, -0.94, 0.00],
    ])
    return z, pos_ang * ANG


def _acetonitrile_bohr():
    # CH3-C#N: C_sp3(0), C_sp(1), N_sp(2) at 1.15 A, 3xH
    z = [6, 6, 7, 1, 1, 1]
    pos_ang = np.array([
        [-1.46, 0.00, 0.00],
        [0.00, 0.00, 0.00],
        [1.15, 0.00, 0.00],
        [-1.84, 1.02, 0.00],
        [-1.84, -0.51, 0.88],
        [-1.84, -0.51, -0.88],
    ])
    return z, pos_ang * ANG


def _oxirane_bohr():
    # Epoxide C2H4O 3-membered ring
    z = [8, 6, 6, 1, 1, 1, 1]
    pos_ang = np.array([
        [0.00, 0.82, 0.00],
        [-0.73, -0.42, 0.00],
        [0.73, -0.42, 0.00],
        [-1.26, -0.68, 0.91],
        [-1.26, -0.68, -0.91],
        [1.26, -0.68, 0.91],
        [1.26, -0.68, -0.91],
    ])
    return z, pos_ang * ANG


def test_perceive_unique_chem_roles_is_o3_invariant_and_accurate():
    R = -o3.rand_matrix().numpy().astype(np.float64)

    z_co, p_co = _formaldehyde_bohr()
    r_co = MOD.perceive_unique_chem_roles(z_co, p_co @ R.T)
    assert r_co["carbonyl_C"] == 0 and r_co["carbonyl_O"] == 1

    z_cn, p_cn = _acetonitrile_bohr()
    r_cn = MOD.perceive_unique_chem_roles(z_cn, p_cn @ R.T)
    assert r_cn["nitrile_C"] == 1 and r_cn["nitrile_N"] == 2

    z_ep, p_ep = _oxirane_bohr()
    r_ep = MOD.perceive_unique_chem_roles(z_ep, p_ep @ R.T)
    assert r_ep["epoxide_O"] == 0 and "ether_O" not in r_ep


def test_ylm_optC_ctx_and_prog_ctx_exact_o3_equivariance_and_smoke_pipeline(tmp_path):
    atom_irreps = o3.Irreps("8x0e + 4x1o + 2x2e")
    torch.manual_seed(7)
    optc = MOD.YLMOptCCtxHead(text_dim=32, atom_irreps=atom_irreps, d=32, cross_irreps="4x0e + 4x1o + 2x2e").eval()
    prog = MOD.YLMProgCtxHead(text_dim=32, atom_irreps=atom_irreps, d=32).eval()

    x = atom_irreps.randn(2, 6, -1)
    pos = torch.randn(2, 6, 3)
    amask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.bool)
    pos = pos * amask[..., None]
    x = x * amask[..., None]
    tx = torch.randn(2, 8, 32)
    tmask = torch.ones(2, 8, dtype=torch.bool)

    Q = -o3.rand_matrix()
    D = atom_irreps.D_from_matrix(Q)
    for head in (optc, prog):
        y0, _ = head(x, pos, amask, tx, tmask)
        yr, _ = head(x @ D.T, pos @ Q.T, amask, tx, tmask)
        torch.testing.assert_close(yr, y0 @ Q.T, atol=1e-5, rtol=1e-5)

    # End-to-end smoke run on synthetic pickle
    mols = []
    for k in range(20):
        z, p = (_formaldehyde_bohr(), _acetonitrile_bohr(), _oxirane_bohr())[k % 3]
        rng = np.random.default_rng(k)
        f = rng.normal(scale=0.05, size=(len(z), 3))
        mols.append({"numbers": z, "pos": p, "forces": f})
    pkl_p = tmp_path / "mini_xtb.pkl"
    with pkl_p.open("wb") as fh:
        pickle.dump(mols, fh)
    out_json = tmp_path / "res.json"
    out_md = tmp_path / "res.md"
    res = MOD.run_benchmark([
        "--labels", str(pkl_p),
        "--text-encoder", "hash",
        "--data-seeds", "0",
        "--seeds", "0",
        "--epochs", "2",
        "--eval-rotations", "4",
        "--supervision", "matched",
        "--out", str(out_json),
        "--md-out", str(out_md),
    ])
    assert res["matched"]["interfaces"]["rule_v0"]["chem_ood_single"]["parse_rate"] == 0.0
    assert res["matched"]["interfaces"]["rule_syn"]["chem_ood_single"]["parse_rate"] == 0.0
    assert res["matched"]["interfaces"]["ylm_optC_ctx"]["chem_ood_single"]["eq_err_mean"] < 1e-4


def test_v0_equivariant_comparison_smoke_pipeline(tmp_path):
    import json
    spec68 = importlib.util.spec_from_file_location(
        "v0_eq_68", REPO_ROOT / "scripts" / "68_v0_equivariant_comparison.py"
    )
    mod68 = importlib.util.module_from_spec(spec68)
    assert spec68.loader is not None
    spec68.loader.exec_module(mod68)

    mols = []
    qs = []
    for m_i in range(8):
        z, p = (_formaldehyde_bohr(), _acetonitrile_bohr())[m_i % 2]
        rng = np.random.default_rng(100 + m_i)
        mols.append({
            "numbers": z,
            "pos": p,
            "dipole": rng.normal(scale=0.5, size=3),
            "forces": rng.normal(scale=0.05, size=(len(z), 3)),
        })
        sp = ("train", "train", "val", "test", "test_heldout", "train", "val", "test")[m_i]
        qs.append({"mol": m_i, "split": sp, "task": "dipole", "atom": 0, "question": "What is the dipole?"})
        qs.append({"mol": m_i, "split": sp, "task": "force", "atom": 1, "question": "What is the force on O?"})
    # Ensure test_heldout also has an entry
    qs.append({"mol": 7, "split": "test_heldout", "task": "force", "atom": 1, "question": "Force on O atom?"})

    pkl_p = tmp_path / "qm9_xtb.pkl"
    with pkl_p.open("wb") as fh:
        pickle.dump(mols, fh)
    q_p = tmp_path / "tensorqa_v0.json"
    q_p.write_text(json.dumps(qs), encoding="utf-8")
    out_d = tmp_path / "v0_cmp"

    summary = mod68.run_comparison([
        "--labels", str(pkl_p),
        "--questions", str(q_p),
        "--text-dir", str(tmp_path),
        "--arms", "frame_avg_minilm", "equillm_minilm", "ylm_optC_cw_k2_attn0p1_matscibert",
        "--seeds", "0",
        "--epochs", "2",
        "--frame-avg-epochs", "2",
        "--eval-rotations", "4",
        "--tiny",
        "--device", "cpu",
        "--out-dir", str(out_d),
    ])
    assert set(summary["arms"]) == {"frame_avg_minilm", "equillm_minilm", "ylm_optC_cw_k2_attn0p1_matscibert"}
    assert summary["arms"]["ylm_optC_cw_k2_attn0p1_matscibert"]["test"]["eq_err_mean"] < 1e-4


def test_committed_wave2_measured_artifacts_integrity():
    import json

    chem = json.loads((REPO_ROOT / "results" / "chem_semantic_qa" / "results.json").read_text(encoding="utf-8"))
    assert chem["status"] == "MEASURED"
    for mode in ("matched", "output_only"):
        blk = chem[mode]["interfaces"]
        assert blk["rule_v0"]["chem_ood_single"]["parse_rate"] == 0.0
        assert blk["rule_syn"]["chem_ood_single"]["parse_rate"] == 0.0
        assert blk["ylm_optC_ctx"]["chem_ood_single"]["cosine_mean"] > blk["equillm_ctx"]["chem_ood_single"]["cosine_mean"]
        assert blk["ylm_optC_ctx"]["chem_ood_single"]["cosine_mean"] > blk["ylm_prog_ctx"]["chem_ood_single"]["cosine_mean"]
        assert blk["ylm_optC_ctx"]["chem_ood_single"]["eq_err_mean"] < 1e-4

    qoptc = json.loads((REPO_ROOT / "results" / "generative_qwen05b_optC_sup" / "summary.json").read_text(encoding="utf-8"))
    assert qoptc["status"] == "MEASURED"
    assert qoptc["seeds"] == [0, 1, 2]
    assert qoptc["test"]["force_atom_acc"]["mean"] == 1.0
    assert qoptc["test"]["force_cosine"]["mean"] > 0.94
    assert qoptc["test_heldout"]["force_cosine"]["mean"] > 0.93

    v0cmp = json.loads((REPO_ROOT / "results" / "v0_equivariant_comparison" / "summary.json").read_text(encoding="utf-8"))
    assert v0cmp["status"] == "MEASURED"
    assert len(v0cmp["arms"]) == 7
    for arm_entry in v0cmp["arms"].values():
        assert arm_entry["n_seeds"] == 3
    assert v0cmp["arms"]["ylm_optC_cw_attn0p1_minilm"]["test"]["force_mae"]["mean"] < v0cmp["arms"]["equillm_minilm"]["test"]["force_mae"]["mean"]
    assert v0cmp["arms"]["ylm_optC_cw_attn0p1_minilm"]["test"]["force_mae"]["mean"] < v0cmp["arms"]["frame_avg_minilm"]["test"]["force_mae"]["mean"]


