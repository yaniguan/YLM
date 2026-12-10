"""Tests for ChemSemanticQA contrastive pre-alignment phrases, InfoNCE loss and run script (issue #138)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import pickle
import random

import numpy as np
import torch

from src.chem_prealign import (
    atom_infonce_loss,
    describe,
    rdkit_atom_properties,
    sample_prealign_phrases,
    task_role_phrases,
    vocabulary_leaks,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("chem_prealign_73", REPO_ROOT / "scripts" / "73_chem_prealign.py")
MOD = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MOD)
CS = MOD.CS
ANG = CS.ANG_TO_BOHR


def _mols():
    form = ([6, 8, 1, 1], np.array([[0, 0, 0], [1.21, 0, 0], [-0.58, 0.94, 0], [-0.58, -0.94, 0]], dtype=float))
    acn = ([6, 6, 7, 1, 1, 1], np.array([
        [-1.46, 0, 0], [0, 0, 0], [1.15, 0, 0], [-1.84, 1.02, 0], [-1.84, -0.51, 0.88], [-1.84, -0.51, -0.88]]))
    oxi = ([8, 6, 6, 1, 1, 1, 1], np.array([
        [0, 0.82, 0], [-0.73, -0.42, 0], [0.73, -0.42, 0], [-1.26, -0.68, 0.91],
        [-1.26, -0.68, -0.91], [1.26, -0.68, 0.91], [1.26, -0.68, -0.91]]))
    return [(z, p * ANG) for z, p in (form, acn, oxi)]


def test_rdkit_properties_and_phrases_match_their_positives():
    (zf, pf), (za, pa), (zo, po) = _mols()
    props_f = rdkit_atom_properties(zf, pf)
    assert props_f[0].geometry == "planar" and props_f[1].z == 8 and props_f[0].n_h == 2
    props_o = rdkit_atom_properties(zo, po)
    assert props_o[0].ring_size == 3 and props_o[3].ring_size == 0
    assert describe(props_o[1], ["ring", "hydrogens"]) == "the carbon atom carrying 2 hydrogens, inside a 3-atom loop"
    rng = random.Random(0)
    for z, p in _mols():
        props = rdkit_atom_properties(z, p)
        for phrase, pos in sample_prealign_phrases(props, rng, n_phrases=8):
            assert pos and all(props[j].z == props[pos[0]].z for j in pos)
            assert phrase.startswith("the ")


def test_disjoint_phrases_do_not_leak_task_vocabulary_but_role_phrases_do():
    templates = MOD.all_template_texts()
    rng = random.Random(1)
    phrases = []
    for z, p in _mols():
        props = rdkit_atom_properties(z, p)
        phrases += [ph for ph, _ in sample_prealign_phrases(props, rng, n_phrases=40, max_kinds=5)]
    assert vocabulary_leaks(phrases, templates) == set()
    z, p = _mols()[0]
    roles = CS.perceive_unique_chem_roles(z, p)
    role_ph = task_role_phrases(roles, CS.SINGLE_TRAIN_TEMPLATES, rng)
    assert role_ph and vocabulary_leaks([ph for ph, _ in role_ph], templates)
    # Held-out terms are caught by the audit
    assert vocabulary_leaks(["the sp2 oxygen atom in a ring"], templates) == {"sp2", "ring"}


def test_atom_infonce_loss_prefers_positive_atoms_and_ignores_padding():
    logits = torch.tensor([[2.0, 0.0, 0.0, float("-inf")], [0.0, 0.0, 3.0, 0.0]])
    log_attn = torch.log_softmax(logits, dim=-1)
    good = torch.tensor([[True, False, False, False], [False, False, True, False]])
    bad = torch.tensor([[False, True, False, False], [True, False, False, False]])
    assert float(atom_infonce_loss(log_attn, good)) < float(atom_infonce_loss(log_attn, bad))
    both = torch.tensor([[True, True, True, False], [True, True, True, True]])
    assert abs(float(atom_infonce_loss(log_attn, both))) < 1e-6
    lg = torch.zeros(1, 3, requires_grad=True)
    atom_infonce_loss(torch.log_softmax(lg, -1), torch.tensor([[True, False, False]])).backward()
    assert lg.grad[0, 0] < 0 < lg.grad[0, 1]


def test_prealign_script_smoke_with_exact_o3_equivariance(tmp_path):
    mols = []
    for k in range(24):
        z, p = _mols()[k % 3]
        rng = np.random.default_rng(k)
        mols.append({"numbers": z, "pos": p + rng.normal(scale=0.02, size=p.shape), "forces": rng.normal(scale=0.05, size=(len(z), 3))})
    lp = tmp_path / "mini.pkl"
    lp.write_bytes(pickle.dumps(mols))
    out = MOD.run([
        "--labels", str(lp), "--text-encoder", "hash", "--data-seeds", "0", "--seeds", "0",
        "--prealign-epochs", "1", "--phrases-per-mol", "3", "--epochs", "1", "--batch-size", "32",
        "--eval-rotations", "4", "--device", "cpu",
        "--out", str(tmp_path / "res.json"), "--md-out", str(tmp_path / "res.md"),
    ])
    saved = json.loads((tmp_path / "res.json").read_text())
    assert saved["status"] == "MEASURED" and set(saved["arms"]) == {"none", "disjoint", "task_roles"}
    assert saved["phrase_audit"]["disjoint_ds0"]["shared_words"] == []
    assert saved["phrase_audit"]["task_roles_ds0"]["shared_words"]
    for arm in ("none", "disjoint", "task_roles"):
        for sp in CS.EVAL_SPLITS:
            assert saved["arms"][arm][sp]["eq_err_mean"] < 1e-4
    # Matched compute: the no-pre-alignment arm gets at least as many optimizer steps
    assert saved["arms"]["none"]["total_steps_mean"] >= saved["arms"]["disjoint"]["total_steps_mean"] - 1
    assert "chem_ood_single_cos_delta" in out["disjoint_vs_none"]
