"""Tests for ChemSemanticQA contrastive pre-alignment phrases, InfoNCE loss and leakage audits (issues #138, #141)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import pickle
import random

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
import torch

from src.chem_prealign import (
    atom_infonce_loss,
    audit_phrase_role_overlap,
    describe,
    leak_report,
    matches,
    rdkit_atom_properties,
    sample_prealign_phrases,
    sample_strict_prealign_phrases,
    synonym_leaks,
    task_role_phrases,
    template_vocabulary,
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


def _embed_smiles(smiles: str, seed: int = 0) -> tuple[list[int], np.ndarray]:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    assert AllChem.EmbedMolecule(mol, params) == 0
    AllChem.MMFFOptimizeMolecule(mol)
    conf = mol.GetConformer()
    nums = [a.GetAtomicNum() for a in mol.GetAtoms()]
    pos_ang = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(mol.GetNumAtoms())], dtype=float)
    return nums, pos_ang * ANG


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


def test_legacy_disjoint_has_synonym_leaks_and_planar_oxygen_flagged_on_multi_oxygen_mol():
    templates = MOD.all_template_texts()
    # Issue #141 regression: molecule with multiple oxygens (OCC(=O)CO: carbonyl O + hydroxyl O)
    z, p = _embed_smiles("OCC(=O)CO", seed=0)
    props = rdkit_atom_properties(z, p)
    roles = CS.perceive_unique_chem_roles(z, p)
    assert "carbonyl_O" in roles
    carb_o = roles["carbonyl_O"]
    phrase = describe(props[carb_o], ["geometry"])
    assert phrase == "the planar oxygen atom"
    pos = [j for j, pr in enumerate(props) if matches(pr, props[carb_o], ["geometry"])]
    assert pos == [carb_o]

    # Exact-word check misses it, but synonym_leaks and atom-set audit both flag it
    assert vocabulary_leaks([phrase], templates) == set()
    syn = synonym_leaks([phrase], templates)
    assert r"\bplanar\b" in syn and "sp2" in syn[r"\bplanar\b"]
    rep = leak_report([phrase], templates)
    assert rep["shared_words"] == [] and rep["synonym_hits"]
    audit = audit_phrase_role_overlap([(0, phrase, pos)], {0: roles})
    assert audit["exact_role_positive_rate"] == 1.0
    assert audit["exact_role_counts"].get("carbonyl_O") == 1

    # Also verify legacy sampler hits planar, digonal, and loop synonyms on the 3 fixtures
    rng = random.Random(2)
    phrases = []
    for zm, pm in _mols():
        phrases += [ph for ph, _ in sample_prealign_phrases(rdkit_atom_properties(zm, pm), rng, n_phrases=40, max_kinds=5)]
    all_syn = synonym_leaks(phrases, templates)
    assert r"\bplanar\b" in all_syn
    assert r"\bdigonal\b" in all_syn
    assert r"\bloop\b" in all_syn


def test_synonym_leaks_examples():
    templates = MOD.all_template_texts()
    hits = synonym_leaks(["the planar oxygen atom with 1 neighbours"], templates)
    assert r"\bplanar\b" in hits and "sp2" in hits[r"\bplanar\b"]
    assert r"\b1 neighbours\b" in hits and "monovalent" in hits[r"\b1 neighbours\b"]
    assert synonym_leaks(["the oxygen atom"], templates) == {}


def test_audit_phrase_role_overlap():
    (zf, pf), (za, pa), _ = _mols()
    roles_f = CS.perceive_unique_chem_roles(zf, pf)
    roles_a = CS.perceive_unique_chem_roles(za, pa)
    carb_o = roles_f["carbonyl_O"]
    a1 = audit_phrase_role_overlap([(0, "x", [carb_o])], {0: roles_f})
    assert a1["exact_role_positive_rate"] == 1.0 and a1["contains_role_rate"] == 1.0
    nit_c = roles_a["nitrile_C"]
    other_c = 0 if nit_c != 0 else 1
    a2 = audit_phrase_role_overlap([(1, "x", [nit_c, other_c])], {1: roles_a})
    assert a2["exact_role_positive_rate"] == 0.0 and a2["contains_role_rate"] == 1.0


def test_strict_sampler_zero_exact_role_and_zero_synonyms():
    templates = MOD.all_template_texts()
    vocab = template_vocabulary(templates)
    rng = random.Random(3)
    items = []
    roles_by_mol = {}
    for m_id, (z, p) in enumerate(_mols()):
        props = rdkit_atom_properties(z, p)
        roles = CS.perceive_unique_chem_roles(z, p)
        roles_by_mol[m_id] = roles
        pairs = sample_strict_prealign_phrases(props, roles.values(), vocab, rng, n_phrases=12, max_kinds=2)
        if m_id == 0:
            # Formaldehyde has only 2 heavy atoms and both are unique roles
            assert pairs == []
        else:
            assert len(pairs) > 0
        for ph, pos in pairs:
            assert pos and all(props[j].z == props[pos[0]].z for j in pos)
            items.append((m_id, ph, pos))
    assert items
    assert vocabulary_leaks([ph for _, ph, _ in items], templates) == set()
    assert synonym_leaks([ph for _, ph, _ in items], templates) == {}
    audit = audit_phrase_role_overlap(items, roles_by_mol)
    assert audit["exact_role_positive_rate"] == 0.0


def test_guard_rejects_strict_with_synonym_or_role_pinning():
    with pytest.raises(SystemExit, match="synonyms"):
        MOD.check_phrase_leaks(
            "disjoint_strict",
            {"n_phrases": 5, "shared_words": [], "synonym_hits": {r"\bplanar\b": ["sp2"]}, "exact_role_positive_rate": 0.0},
        )
    with pytest.raises(SystemExit, match="exact_role_positive_rate"):
        MOD.check_phrase_leaks(
            "disjoint_strict",
            {"n_phrases": 5, "shared_words": [], "synonym_hits": {}, "exact_role_positive_rate": 0.1},
        )
    # Legacy disjoint logs synonym hits without exiting so both arms can be reported side by side
    MOD.check_phrase_leaks(
        "disjoint",
        {"n_phrases": 5, "shared_words": [], "synonym_hits": {r"\bplanar\b": ["sp2"]}, "exact_role_positive_rate": 0.3},
    )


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
        "--profile-dir", "on", "--profile-trace-steps", "1",
    ])
    saved = json.loads((tmp_path / "res.json").read_text())
    assert saved["status"] == "MEASURED" and set(saved["arms"]) == {"none", "disjoint", "disjoint_strict", "task_roles"}
    assert saved["phrase_audit"]["disjoint_ds0"]["shared_words"] == []
    assert saved["phrase_audit"]["disjoint_strict_ds0"]["shared_words"] == []
    assert saved["phrase_audit"]["disjoint_strict_ds0"]["synonym_hits"] == {}
    assert saved["phrase_audit"]["disjoint_strict_ds0"]["exact_role_positive_rate"] == 0.0
    assert saved["phrase_audit"]["task_roles_ds0"]["shared_words"]
    assert saved["phrase_audit"]["task_roles_ds0"]["exact_role_positive_rate"] == 1.0
    for arm in ("none", "disjoint", "disjoint_strict", "task_roles"):
        for sp in CS.EVAL_SPLITS:
            assert saved["arms"][arm][sp]["eq_err_mean"] < 1e-4
    # Matched compute: the no-pre-alignment arm gets at least as many optimizer steps
    assert saved["arms"]["none"]["total_steps_mean"] >= saved["arms"]["disjoint"]["total_steps_mean"] - 1
    assert "chem_ood_single_cos_delta" in out["disjoint_vs_none"]
    assert "chem_ood_single_cos_delta" in out["disjoint_strict_vs_none"]
    assert (tmp_path / "profile" / "ds0_ms0_disjoint_strict" / "summary.json").exists()
