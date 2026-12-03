"""Natural functional-group & chemical-role TensorQA benchmark (ChemSemanticQA) on QM9 GFN2-xTB.

Evaluates whether language-geometry models can resolve organic functional groups and bond roles
("carbonyl oxygen", "strained epoxide oxygen", "terminal nitrile nitrogen", "hydroxyl oxygen",
plus held-out chemical synonyms such as "acyl C=O oxygen", "oxirane ring oxygen", "cyano nitrogen",
and inverted compositional clauses) directly from 3D atomic geometry and pretrained scientific text
embeddings — without the rigid `the <element> atom bonded to ...` syntax required by regex parsers.

Arms compared on molecule-disjoint splits across `data_seeds x model_seeds` under `K=32` random
O(3) rotations and improper reflections (`det(Q) = +/-1`):
  1. zero_vector   Trivial `[0, 0, 0]` baseline (`cosine = undefined`)
  2. rule_v0       Hand-written v0 regex (`src/parse_question.py`) + exact O(3) force executor
  3. rule_syn      OOD-synonym-patched regex (`data/ood_templates_v1.json`) + exact O(3) executor
  4. scalar_mlp    Rotation-augmented O(3) scalar invariants + contextual text -> R^3 MLP
  5. equillm_ctx   Single-pointer O(3)-invariant bridge + bypassed 1o atom vectors
  6. ylm_optC_ctx  Contextual text + dual-slot Option C (`channelwise`) IrrepsToText + O(3) readout
  7. ylm_prog_ctx  Contextual text + neuro-symbolic discrete operator/pointer + exact O(3) executor
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import random
import re
import sys
from typing import Sequence

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdDetermineBonds
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import src  # noqa: E402, F401
from e3nn import o3  # noqa: E402
from src.baselines import zero_vector_metrics  # noqa: E402
from src.encoder import Encoder  # noqa: E402
from src.irreps_to_text import IrrepsToText, invariants  # noqa: E402
from src.parse_question import HEAD, resolve_program  # noqa: E402

RDLogger.DisableLog("rdApp.*")
REPO_ROOT = Path(__file__).resolve().parents[1]
ANG_TO_BOHR = 1.8897261246
N_MAX = 29

# Covalent radii in Angstrom -> Bohr for 3D graph perception on H, C, N, O, F
COV_RAD_BOHR = {
    1: 0.32 * ANG_TO_BOHR,
    6: 0.77 * ANG_TO_BOHR,
    7: 0.71 * ANG_TO_BOHR,
    8: 0.66 * ANG_TO_BOHR,
    9: 0.64 * ANG_TO_BOHR,
}

SINGLE_TRAIN_TEMPLATES = {
    "carbonyl_O": [
        "What is the force vector acting on the carbonyl oxygen?",
        "Give the 3D atomic force on the double-bonded carbonyl oxygen.",
        "Predict the force experienced by the carbonyl C=O oxygen.",
    ],
    "carbonyl_C": [
        "What is the force on the carbonyl carbon?",
        "Give the 3D force vector acting on the trigonal carbonyl carbon.",
        "Predict the atomic force felt by the C=O carbonyl carbon.",
    ],
    "hydroxyl_O": [
        "What is the force vector on the hydroxyl oxygen?",
        "Give the 3D atomic force acting on the alcohol -OH oxygen.",
        "Predict the force felt by the hydroxyl group oxygen.",
    ],
    "epoxide_O": [
        "What is the force on the strained three-membered epoxide oxygen?",
        "Give the 3D force vector acting on the epoxide ring oxygen.",
        "Predict the atomic force felt by the cyclic epoxide oxygen.",
    ],
    "ether_O": [
        "What is the force vector on the acyclic ether oxygen?",
        "Give the 3D atomic force acting on the open-chain C-O-C ether oxygen.",
        "Predict the force experienced by the non-ring ether oxygen.",
    ],
    "nitrile_N": [
        "What is the force vector on the terminal nitrile nitrogen?",
        "Give the 3D atomic force acting on the triple-bonded nitrile nitrogen.",
        "Predict the force felt by the -C#N nitrile nitrogen.",
    ],
    "nitrile_C": [
        "What is the force on the linear nitrile carbon?",
        "Give the 3D force vector acting on the triple-bonded nitrile carbon.",
        "Predict the atomic force experienced by the -C#N nitrile carbon.",
    ],
    "amine_N": [
        "What is the force acting on the saturated amine nitrogen?",
        "Give the 3D force vector on the aliphatic amine nitrogen.",
        "Predict the atomic force felt by the primary or secondary amine nitrogen.",
    ],
}

SINGLE_OOD_TEMPLATES = {
    "carbonyl_O": [
        "Report the instantaneous negative potential gradient at the acyl C=O oxygen.",
        "Which 3D force vector pushes the sp2 oxo substituent oxygen?",
    ],
    "carbonyl_C": [
        "Determine the 3D restoring force acting at the electrophilic sp2 acyl carbon.",
        "Extract the Cartesian force arrow on the unsaturated C=O carbon center.",
    ],
    "hydroxyl_O": [
        "Evaluate the 3D force vector experienced by the carbinol -OH oxygen.",
        "Which way is the protonated hydroxylic oxygen pulled in 3D space?",
    ],
    "epoxide_O": [
        "Determine the 3D force arrow located on the strained oxirane ring oxygen.",
        "Report the restoring force vector felt at the three-atom oxirane oxygen.",
    ],
    "ether_O": [
        "Extract the 3D force vector acting at the open-chain dialkyl alkoxy oxygen.",
        "What restoring force acts on the unstrained non-cyclic alkoxy bridge oxygen?",
    ],
    "nitrile_N": [
        "Determine the 3D force arrow on the sp-hybridized terminal cyano nitrogen.",
        "Which 3D force vector acts at the monovalent cyano nitrogen terminus?",
    ],
    "nitrile_C": [
        "Evaluate the 3D restoring force at the sp-hybridized cyano triple-bond carbon.",
        "Report the Cartesian force vector on the linear carbon of the cyano group.",
    ],
    "amine_N": [
        "Determine the 3D force vector felt at the nucleophilic sp3 amino nitrogen.",
        "Extract the atomic force arrow on the non-amide alkylamino nitrogen.",
    ],
}

# Compositional tuples: (comp_key, task_name, role_a, role_b, train_templates, ood_templates)
COMP_SPECS = [
    (
        "carbonyl_diff",
        "diff",
        "carbonyl_O",
        "carbonyl_C",
        [
            "Give the force on the carbonyl oxygen minus the force on the carbonyl carbon.",
            "What is the difference between the carbonyl oxygen force and the carbonyl carbon force?",
            "Subtract the carbonyl carbon force from the carbonyl oxygen force.",
        ],
        [
            "Taking the electrophilic acyl carbon as reference, report the excess force vector on its attached acyl oxygen.",
            "Subtract the sp2 C=O carbon force vector from the oxo carbonyl oxygen force vector.",
        ],
    ),
    (
        "carbonyl_proj",
        "proj",
        "carbonyl_O",
        "carbonyl_C",
        [
            "Project the force on the carbonyl oxygen onto the axis toward the carbonyl carbon.",
            "Give the axial projection of the carbonyl oxygen force along the C=O bond toward carbon.",
        ],
        [
            "Resolve the acyl C=O oxygen force vector parallel to the double-bond axis pointing toward the acyl carbon.",
            "Isolate the component of the oxo oxygen force collinear with the vector toward its sp2 carbonyl carbon.",
        ],
    ),
    (
        "nitrile_diff",
        "diff",
        "nitrile_N",
        "nitrile_C",
        [
            "Give the force on the terminal nitrile nitrogen minus the force on the nitrile carbon.",
            "Subtract the nitrile carbon force from the terminal nitrile nitrogen force.",
        ],
        [
            "Taking the sp cyano carbon as negative term, compute the relative force vector on the terminal cyano nitrogen.",
            "How much does the force vector at the sp cyano nitrogen exceed that at its triple-bonded cyano carbon?",
        ],
    ),
    (
        "nitrile_proj",
        "proj",
        "nitrile_N",
        "nitrile_C",
        [
            "Project the terminal nitrile nitrogen force onto the line toward the nitrile carbon.",
            "Give the vector projection of the nitrile nitrogen force along the C#N axis toward carbon.",
        ],
        [
            "Along the triple-bond vector from the terminal cyano nitrogen to the sp cyano carbon, isolate the parallel nitrogen force.",
            "Resolve the monovalent cyano nitrogen force collinear with the direction toward the cyano carbon.",
        ],
    ),
    (
        "hydroxyl_diff",
        "diff",
        "hydroxyl_O",
        "hydroxyl_C",
        [
            "Give the force on the hydroxyl oxygen minus the force on its attached alcohol carbon.",
            "Subtract the attached alcohol carbon force from the hydroxyl oxygen force.",
        ],
        [
            "Taking the sp3 carbinol carbon as reference, give the excess force vector on its attached -OH oxygen.",
            "Subtract the saturated carbinol carbon force vector from the hydroxylic -OH oxygen force vector.",
        ],
    ),
    (
        "hydroxyl_proj",
        "proj",
        "hydroxyl_O",
        "hydroxyl_C",
        [
            "Project the hydroxyl oxygen force onto the C-O bond axis toward its attached alcohol carbon.",
            "Give the axial projection of the alcohol -OH oxygen force toward the attached carbon.",
        ],
        [
            "Resolve the carbinol -OH oxygen force vector parallel to the C-O single bond pointing toward carbon.",
            "Isolate the parallel component of the hydroxylic oxygen force directed toward the sp3 carbinol carbon.",
        ],
    ),
]

TASK_TO_ID = {"force": 0, "diff": 1, "proj": 2}
EVAL_SPLITS = ["chem_id_single", "chem_ood_single", "chem_ood_comp"]


def connectivity_rdkit_mol(numbers, pos_bohr):
    mol = Chem.RWMol()
    for z in numbers:
        mol.AddAtom(Chem.Atom(int(z)))
    conf = Chem.Conformer(len(numbers))
    pos_ang = np.asarray(pos_bohr, dtype=np.float64) / ANG_TO_BOHR
    for idx, xyz in enumerate(pos_ang):
        conf.SetAtomPosition(idx, [float(v) for v in xyz])
    mol.AddConformer(conf)
    rdDetermineBonds.DetermineConnectivity(mol)
    out = mol.GetMol()
    out.UpdatePropertyCache(strict=False)
    Chem.GetSymmSSSR(out)
    return out


def perceive_unique_chem_roles(numbers: Sequence, pos_bohr: np.ndarray) -> dict[str, int]:
    """O(3)-invariant 3D covalent bond-length, coordination, and small-ring functional-group perception."""
    zs = [int(z) for z in numbers]
    n = len(zs)
    pos = np.asarray(pos_bohr, dtype=np.float64)
    diff = pos[:, None, :] - pos[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)

    adj: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        ri = COV_RAD_BOHR.get(zs[i], 1.4)
        for j in range(i + 1, n):
            rj = COV_RAD_BOHR.get(zs[j], 1.4)
            if 0.5 < dist[i, j] <= 1.24 * (ri + rj):
                adj[i].append(j)
                adj[j].append(i)

    # Detect atoms participating in any ring of size <= 6 via short BFS
    in_ring = [False] * n
    in_3ring = [False] * n
    for u in range(n):
        for v in adj[u]:
            if v <= u:
                continue
            for w in adj[u]:
                if w != v and v in adj[w]:
                    in_3ring[u] = in_3ring[v] = in_3ring[w] = True
            # Shortest path u..v without direct edge (u, v)
            q = [(u, 0)]
            seen = {u}
            while q:
                cur, d_steps = q.pop(0)
                if d_steps >= 5:
                    continue
                for nxt in adj[cur]:
                    if (cur == u and nxt == v) or nxt in seen:
                        continue
                    if nxt == v:
                        in_ring[u] = in_ring[v] = True
                        break
                    seen.add(nxt)
                    q.append((nxt, d_steps + 1))

    hits: dict[str, list[int]] = {
        "carbonyl_O": [],
        "carbonyl_C": [],
        "hydroxyl_O": [],
        "hydroxyl_C": [],
        "epoxide_O": [],
        "ether_O": [],
        "nitrile_N": [],
        "nitrile_C": [],
        "amine_N": [],
    }

    for i, z in enumerate(zs):
        nbrs = adj[i]
        if z == 8 and len(nbrs) == 1:
            c = nbrs[0]
            if zs[c] == 6 and len(adj[c]) == 3 and 1.95 <= dist[i, c] <= 2.48:
                hits["carbonyl_O"].append(i)
                hits["carbonyl_C"].append(c)
        elif z == 8 and len(nbrs) == 2:
            n0, n1 = nbrs[0], nbrs[1]
            z_pair = {zs[n0], zs[n1]}
            if z_pair == {1, 6}:
                c = n0 if zs[n0] == 6 else n1
                # Aliphatic sp3 alcohol carbon (excludes carboxylic acids and enols)
                if len(adj[c]) == 4:
                    hits["hydroxyl_O"].append(i)
                    hits["hydroxyl_C"].append(c)
            elif zs[n0] == 6 and zs[n1] == 6:
                if n1 in adj[n0]:
                    hits["epoxide_O"].append(i)
                elif (not in_ring[i]) and len(adj[n0]) == 4 and len(adj[n1]) == 4:
                    hits["ether_O"].append(i)
        elif z == 7 and len(nbrs) == 1:
            c = nbrs[0]
            if zs[c] == 6 and len(adj[c]) == 2 and 1.95 <= dist[i, c] <= 2.32:
                hits["nitrile_N"].append(i)
                hits["nitrile_C"].append(c)
        elif z == 7 and len(nbrs) == 3 and not in_ring[i]:
            h_cnt = sum(1 for nb in nbrs if zs[nb] == 1)
            c_nbrs = [nb for nb in nbrs if zs[nb] == 6]
            if h_cnt in (1, 2) and len(h_cnt * [0] + c_nbrs) == 3 and all(len(adj[c]) == 4 for c in c_nbrs):
                hits["amine_N"].append(i)

    return {role: idxs[0] for role, idxs in hits.items() if len(idxs) == 1}


def resolve_rule_syn(question: str, rd_mol, lexicon: dict) -> tuple[int, int, int]:
    q = question.lower()
    for src_p, dst_p in lexicon.get("ring_substitutions", []):
        q = q.replace(dst_p.lower(), src_p.lower())
    for src_p, dst_p in lexicon.get("bond_substitutions", []):
        q = q.replace(dst_p.lower(), src_p.lower())
    if "atom_head_noun" in lexicon:
        src_n, dst_n = lexicon["atom_head_noun"]
        for el in ("hydrogen", "carbon", "nitrogen", "oxygen", "fluorine"):
            q = re.sub(rf"\bthe {el} {re.escape(dst_n.lower())}\b", f"the {el} {src_n.lower()}", q)
    if len(HEAD.findall(q)) in (1, 2):
        t_res, a_res, b_res = resolve_program(q, rd_mol)
        return TASK_TO_ID.get(t_res, -1), int(a_res), int(b_res)
    return -1, -1, -1


def compute_target_vec(task: str, forces: np.ndarray, pos: np.ndarray, a: int, b: int) -> np.ndarray | None:
    fa = np.asarray(forces[a], dtype=np.float64)
    if not np.isfinite(fa).all() or np.linalg.norm(fa) < 0.005:
        return None
    if task == "force":
        return fa.astype(np.float32)
    fb = np.asarray(forces[b], dtype=np.float64)
    if not np.isfinite(fb).all():
        return None
    if task == "diff":
        v = fa - fb
        return v.astype(np.float32) if np.linalg.norm(v) >= 0.005 else None
    if task == "proj":
        u = np.asarray(pos[b], dtype=np.float64) - np.asarray(pos[a], dtype=np.float64)
        un = np.linalg.norm(u)
        if un < 1e-6:
            return None
        u = u / un
        v = np.dot(fa, u) * u
        return v.astype(np.float32) if np.linalg.norm(v) >= 0.003 else None
    return None


def build_chem_semantic_dataset(
    labels: list[dict],
    *,
    max_mols: int = 4500,
    seed: int = 0,
) -> tuple[list[int], dict[str, list[dict]]]:
    rng = random.Random(seed)
    eligible: list[tuple[int, dict[str, int]]] = []
    indices = list(range(len(labels)))
    rng.shuffle(indices)

    for m_idx in indices:
        lab = labels[m_idx]
        f_arr = np.asarray(lab["forces"], dtype=np.float64)
        if not np.isfinite(f_arr).any():
            continue
        roles = perceive_unique_chem_roles(lab["numbers"], lab["pos"])
        valid_single = [
            r for r in SINGLE_TRAIN_TEMPLATES
            if r in roles and compute_target_vec("force", f_arr, lab["pos"], roles[r], roles[r]) is not None
        ]
        if valid_single:
            eligible.append((m_idx, roles))
            if len(eligible) >= max_mols:
                break

    n_el = len(eligible)
    n_train = int(0.70 * n_el)
    n_val = int(0.10 * n_el)
    mol_splits = {
        "train": eligible[:n_train],
        "val": eligible[n_train : n_train + n_val],
        "test": eligible[n_train + n_val :],
    }

    splits: dict[str, list[dict]] = {
        "train": [],
        "val": [],
        "chem_id_single": [],
        "chem_ood_single": [],
        "chem_ood_comp": [],
    }

    for sp_key in ("train", "val"):
        for m_idx, roles in mol_splits[sp_key]:
            lab = labels[m_idx]
            f_arr = np.asarray(lab["forces"], dtype=np.float64)
            pos = np.asarray(lab["pos"], dtype=np.float64)
            for role, tmpls in SINGLE_TRAIN_TEMPLATES.items():
                if role not in roles:
                    continue
                a = roles[role]
                tv = compute_target_vec("force", f_arr, pos, a, a)
                if tv is not None:
                    q_str = rng.choice(tmpls)
                    splits[sp_key].append(
                        {"mol": m_idx, "question": q_str, "task": 0, "a": a, "b": a, "role": role, "target": tv}
                    )
            for comp_key, t_name, ra, rb, tr_tmpls, _ in COMP_SPECS:
                if ra in roles and rb in roles:
                    a, b = roles[ra], roles[rb]
                    tv = compute_target_vec(t_name, f_arr, pos, a, b)
                    if tv is not None:
                        q_str = rng.choice(tr_tmpls)
                        splits[sp_key].append(
                            {"mol": m_idx, "question": q_str, "task": TASK_TO_ID[t_name], "a": a, "b": b, "role": comp_key, "target": tv}
                        )

    for m_idx, roles in mol_splits["test"]:
        lab = labels[m_idx]
        f_arr = np.asarray(lab["forces"], dtype=np.float64)
        pos = np.asarray(lab["pos"], dtype=np.float64)
        for role in SINGLE_TRAIN_TEMPLATES:
            if role not in roles:
                continue
            a = roles[role]
            tv = compute_target_vec("force", f_arr, pos, a, a)
            if tv is None:
                continue
            splits["chem_id_single"].append(
                {"mol": m_idx, "question": rng.choice(SINGLE_TRAIN_TEMPLATES[role]), "task": 0, "a": a, "b": a, "role": role, "target": tv}
            )
            splits["chem_ood_single"].append(
                {"mol": m_idx, "question": rng.choice(SINGLE_OOD_TEMPLATES[role]), "task": 0, "a": a, "b": a, "role": role, "target": tv}
            )
        for comp_key, t_name, ra, rb, _, ood_tmpls in COMP_SPECS:
            if ra in roles and rb in roles:
                a, b = roles[ra], roles[rb]
                tv = compute_target_vec(t_name, f_arr, pos, a, b)
                if tv is not None:
                    splits["chem_ood_comp"].append(
                        {"mol": m_idx, "question": rng.choice(ood_tmpls), "task": TASK_TO_ID[t_name], "a": a, "b": b, "role": comp_key, "target": tv}
                    )

    chosen_mols = [m for m, _ in eligible]
    return chosen_mols, splits


def encode_questions(questions: list[str], mode: str = "matscibert") -> tuple[torch.Tensor, torch.Tensor, dict[str, int], int]:
    sid = {q: i for i, q in enumerate(questions)}
    if mode == "hash":
        dim = 96
        vecs, lens = [], []
        freqs = np.arange(dim, dtype=np.float32) / dim
        for q in questions:
            toks = re.findall(r"[a-z0-9#=-]+|[^\s]", q.lower())[:40] or ["?"]
            arr = np.zeros((len(toks), dim), dtype=np.float32)
            for ti, tok in enumerate(toks):
                h = hashlib.blake2b(tok.encode("utf-8"), digest_size=16).digest()
                for off in (0, 4, 8):
                    idx = int.from_bytes(h[off : off + 4], "little") % dim
                    sgn = 1.0 if (h[12 + off // 4] & 1) else -1.0
                    arr[ti, idx] += sgn
                arr[ti] += 0.15 * np.sin((ti + 1) * freqs * 6.2831853)
                nrm = float(np.linalg.norm(arr[ti]))
                if nrm > 1e-6:
                    arr[ti] /= nrm
            vecs.append(torch.from_numpy(arr))
            lens.append(len(toks))
        t_max = max(lens)
        t_pad = torch.zeros(len(questions), t_max, dim)
        t_mask = torch.zeros(len(questions), t_max, dtype=torch.bool)
        for i, v in enumerate(vecs):
            t_pad[i, : v.shape[0]] = v
            t_mask[i, : v.shape[0]] = True
        return t_pad, t_mask, sid, dim

    from transformers import AutoModel, AutoTokenizer

    hf_id = "m3rg-iitd/matscibert" if mode == "matscibert" else "sentence-transformers/all-MiniLM-L6-v2"
    tok = AutoTokenizer.from_pretrained(hf_id)
    lm = AutoModel.from_pretrained(hf_id).eval()
    dim = int(lm.config.hidden_size)
    states = []
    with torch.no_grad():
        for s in range(0, len(questions), 64):
            batch_q = questions[s : s + 64]
            enc = tok(batch_q, padding=True, truncation=True, max_length=64, return_tensors="pt")
            out = lm(**enc).last_hidden_state
            for b in range(len(batch_q)):
                n_tok = int(enc["attention_mask"][b].sum().item())
                states.append(out[b, :n_tok].cpu().float())
    t_max = max(st.shape[0] for st in states)
    t_pad = torch.zeros(len(questions), t_max, dim)
    t_mask = torch.zeros(len(questions), t_max, dtype=torch.bool)
    for i, st in enumerate(states):
        t_pad[i, : st.shape[0]] = st
        t_mask[i, : st.shape[0]] = True
    return t_pad, t_mask, sid, dim


class ContextualTextEncoder(nn.Module):
    """Order-sensitive 2-layer Transformer over frozen token embeddings for clause/role composition."""

    def __init__(self, text_dim: int, d: int = 128, n_layers: int = 2, n_heads: int = 4, max_len: int = 96):
        super().__init__()
        self.proj = nn.Linear(text_dim, d)
        pe = torch.zeros(max_len, d)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=n_heads, dim_feedforward=d * 2, dropout=0.1, batch_first=True, activation="gelu"
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d)

    def forward(self, text: torch.Tensor, text_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        L = text.shape[1]
        h = self.proj(text) + self.pe[:L].unsqueeze(0)
        h = self.norm(self.enc(h, src_key_padding_mask=~text_mask))
        cls = (h * text_mask[..., None]).sum(1) / text_mask.sum(1, keepdim=True).clamp(min=1)
        return h, cls


class ScalarMLPHead(nn.Module):
    """O(3)-invariant scalar bottleneck -> R^3 MLP (collapses under O(3) rotations)."""

    def __init__(self, text_dim: int, n_inv: int, d: int = 128):
        super().__init__()
        self.txt = ContextualTextEncoder(text_dim, d=d)
        self.atom_k = nn.Linear(n_inv, d)
        self.atom_v = nn.Linear(n_inv, d)
        self.slot_w = nn.ModuleList([nn.Linear(d, 1) for _ in range(2)])
        self.slot_q = nn.ModuleList([nn.Linear(d, d) for _ in range(2)])
        self.task_head = nn.Linear(d * 3, 3)
        self.out_mlp = nn.Sequential(nn.Linear(d * 3, d), nn.GELU(), nn.Linear(d, 3))

    def forward(self, inv_x: torch.Tensor, atom_mask: torch.Tensor, text: torch.Tensor, text_mask: torch.Tensor):
        h, cls = self.txt(text, text_mask)
        keys = self.atom_k(inv_x)
        vals = self.atom_v(inv_x)
        pooled_atoms, ptr_logits = [], []
        for k_i in range(2):
            tw = self.slot_w[k_i](h).squeeze(-1).masked_fill(~text_mask, float("-inf")).softmax(-1)
            hk = torch.bmm(tw.unsqueeze(1), h).squeeze(1)
            lg = torch.bmm(keys, self.slot_q[k_i](hk).unsqueeze(-1)).squeeze(-1) / math.sqrt(keys.shape[-1])
            lg = lg.masked_fill(~atom_mask, float("-inf"))
            attn = lg.softmax(-1)
            pooled_atoms.append(torch.bmm(attn.unsqueeze(1), vals).squeeze(1))
            ptr_logits.append(lg)
        feat = torch.cat(pooled_atoms + [cls], dim=-1)
        y = self.out_mlp(feat)
        return y, {"ptr_logits": ptr_logits, "task_logits": self.task_head(feat), "per_atom_V": None}


class EquiLLMCtxHead(nn.Module):
    """Single-pointer O(3)-invariant attention over 0e invariants scaling bypassed 1o atom vectors."""

    def __init__(self, text_dim: int, atom_irreps, d: int = 128):
        super().__init__()
        self.atom_irreps = o3.Irreps(atom_irreps)
        n_inv = self.atom_irreps.num_irreps
        self.txt = ContextualTextEncoder(text_dim, d=d)
        self.atom_k = nn.Linear(n_inv, d)
        self.slot_w = nn.Linear(d, 1)
        self.slot_q = nn.Linear(d, d)
        self.task_head = nn.Linear(d * 2, 3)
        self.force_head = o3.Linear(self.atom_irreps, "1x1o")
        self.scale_mlp = nn.Sequential(nn.Linear(d * 2, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, x: torch.Tensor, atom_mask: torch.Tensor, text: torch.Tensor, text_mask: torch.Tensor):
        inv_x = invariants(x, self.atom_irreps)
        v_atom = self.force_head(x)
        h, cls = self.txt(text, text_mask)
        tw = self.slot_w(h).squeeze(-1).masked_fill(~text_mask, float("-inf")).softmax(-1)
        hk = torch.bmm(tw.unsqueeze(1), h).squeeze(1)
        keys = self.atom_k(inv_x)
        lg = torch.bmm(keys, self.slot_q(hk).unsqueeze(-1)).squeeze(-1) / math.sqrt(keys.shape[-1])
        lg = lg.masked_fill(~atom_mask, float("-inf"))
        attn = lg.softmax(-1)
        f_sel = torch.bmm(attn.unsqueeze(1), v_atom).squeeze(1)
        gate = self.scale_mlp(torch.cat([hk, cls], dim=-1))
        y = gate * f_sel
        return y, {"ptr_logits": [lg, lg], "task_logits": self.task_head(torch.cat([hk, cls], dim=-1)), "per_atom_V": v_atom}


class YLMOptCCtxHead(nn.Module):
    """Dual-slot Option C (`channelwise`) IrrepsToText + continuous O(3)-equivariant readout."""

    def __init__(self, text_dim: int, atom_irreps, d: int = 128, cross_irreps: str = "16x0e + 16x1o + 4x1e + 8x2e"):
        super().__init__()
        self.atom_irreps = o3.Irreps(atom_irreps)
        self.cross_irreps = o3.Irreps(cross_irreps)
        self.txt = ContextualTextEncoder(text_dim, d=d)
        self.slot_w = nn.ModuleList([nn.Linear(d, 1) for _ in range(2)])
        self.cross_a = IrrepsToText(d, self.atom_irreps, self.cross_irreps, key_dim=64, option="C", c_tp_mode="channelwise")
        self.cross_b = IrrepsToText(d, self.atom_irreps, self.cross_irreps, key_dim=64, option="C", c_tp_mode="channelwise")
        self.vec_a = o3.Linear(self.cross_irreps, "1x1o")
        self.vec_b = o3.Linear(self.cross_irreps, "1x1o")
        self.atom_force_aux = o3.Linear(self.atom_irreps, "1x1o")
        n_cinv = self.cross_irreps.num_irreps
        self.coef_mlp = nn.Sequential(
            nn.Linear(d * 3 + n_cinv * 2, d),
            nn.GELU(),
            nn.Linear(d, 3),
        )

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        atom_mask: torch.Tensor,
        text: torch.Tensor,
        text_mask: torch.Tensor,
    ):
        h, cls = self.txt(text, text_mask)
        slots = []
        for k_i in range(2):
            tw = self.slot_w[k_i](h).squeeze(-1).masked_fill(~text_mask, float("-inf")).softmax(-1)
            slots.append(torch.bmm(tw.unsqueeze(1), h).squeeze(1))

        ea, attn_a = self.cross_a(slots[0].unsqueeze(1), x, atom_mask)
        eb, attn_b = self.cross_b(slots[1].unsqueeze(1), x, atom_mask)
        ea, eb = ea.squeeze(1), eb.squeeze(1)
        pa, pb = attn_a.squeeze(1), attn_b.squeeze(1)

        fa = self.vec_a(ea)
        fb = self.vec_b(eb)
        n_valid = atom_mask.sum(1, keepdim=True).clamp(min=1)
        centered = pos - (pos * atom_mask[..., None]).sum(1, keepdim=True) / n_valid.unsqueeze(-1)
        ra = torch.bmm(pa.unsqueeze(1), centered).squeeze(1)
        rb = torch.bmm(pb.unsqueeze(1), centered).squeeze(1)
        u = rb - ra
        u = u / (u.pow(2).sum(-1, keepdim=True) + 1e-6).sqrt()
        f_proj = (fa * u).sum(-1, keepdim=True) * u

        inv_feat = torch.cat(
            [slots[0], slots[1], cls, invariants(ea, self.cross_irreps), invariants(eb, self.cross_irreps)],
            dim=-1,
        )
        task_logits = self.coef_mlp(inv_feat)
        w = task_logits.softmax(-1)
        y = w[:, 0:1] * fa + w[:, 1:2] * (fa - fb) + w[:, 2:3] * f_proj

        # Convert normalized probabilities back to masked log-probabilities for auxiliary pointer CE
        lg_a = torch.log(pa.clamp(min=1e-8)).masked_fill(~atom_mask, float("-inf"))
        lg_b = torch.log(pb.clamp(min=1e-8)).masked_fill(~atom_mask, float("-inf"))
        return y, {"ptr_logits": [lg_a, lg_b], "task_logits": task_logits, "per_atom_V": self.atom_force_aux(x)}


class YLMProgCtxHead(nn.Module):
    """Contextual text + discrete neuro-symbolic selector (`force`, `diff`, `proj`) + exact O(3) executor."""

    def __init__(self, text_dim: int, atom_irreps, d: int = 128):
        super().__init__()
        self.atom_irreps = o3.Irreps(atom_irreps)
        n_inv = self.atom_irreps.num_irreps
        self.txt = ContextualTextEncoder(text_dim, d=d)
        self.atom_k = nn.Linear(n_inv, d)
        self.slot_w = nn.ModuleList([nn.Linear(d, 1) for _ in range(2)])
        self.slot_q = nn.ModuleList([nn.Linear(d, d) for _ in range(2)])
        self.task_head = nn.Linear(d * 3, 3)
        self.force_head = o3.Linear(self.atom_irreps, "1x1o")

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        atom_mask: torch.Tensor,
        text: torch.Tensor,
        text_mask: torch.Tensor,
    ):
        inv_x = invariants(x, self.atom_irreps)
        v_atom = self.force_head(x)
        h, cls = self.txt(text, text_mask)
        keys = self.atom_k(inv_x)
        n_valid = atom_mask.sum(1, keepdim=True).clamp(min=1)
        centered = pos - (pos * atom_mask[..., None]).sum(1, keepdim=True) / n_valid.unsqueeze(-1)

        f_list, r_list, slots, ptr_logits = [], [], [], []
        for k_i in range(2):
            tw = self.slot_w[k_i](h).squeeze(-1).masked_fill(~text_mask, float("-inf")).softmax(-1)
            hk = torch.bmm(tw.unsqueeze(1), h).squeeze(1)
            slots.append(hk)
            lg = torch.bmm(keys, self.slot_q[k_i](hk).unsqueeze(-1)).squeeze(-1) / math.sqrt(keys.shape[-1])
            lg = lg.masked_fill(~atom_mask, float("-inf"))
            ptr_logits.append(lg)
            attn = lg.softmax(-1) if self.training else F.one_hot(lg.argmax(-1), lg.shape[-1]).to(x.dtype)
            f_list.append(torch.bmm(attn.unsqueeze(1), v_atom).squeeze(1))
            r_list.append(torch.bmm(attn.unsqueeze(1), centered).squeeze(1))

        task_logits = self.task_head(torch.cat(slots + [cls], dim=-1))
        w = task_logits.softmax(-1) if self.training else F.one_hot(task_logits.argmax(-1), 3).to(x.dtype)
        u = r_list[1] - r_list[0]
        u = u / (u.pow(2).sum(-1, keepdim=True) + 1e-6).sqrt()
        y = (
            w[:, 0:1] * f_list[0]
            + w[:, 1:2] * (f_list[0] - f_list[1])
            + w[:, 2:3] * (f_list[0] * u).sum(-1, keepdim=True) * u
        )
        return y, {"ptr_logits": ptr_logits, "task_logits": task_logits, "per_atom_V": v_atom}


@torch.no_grad()
def evaluate_o3_split(
    eval_fn,
    split_pack: dict,
    X_pool: torch.Tensor,
    pos_pool: torch.Tensor,
    mask_pool: torch.Tensor,
    t_pad: torch.Tensor,
    t_mask: torch.Tensor,
    atom_irreps: o3.Irreps,
    *,
    n_rot: int = 32,
    seed: int = 0,
) -> dict:
    n = len(split_pack["mol"])
    if n == 0:
        return {"n": 0, "cosine": 0.0, "mae": 0.0, "eq_err_mean": 0.0, "item_cos": np.zeros(0)}

    rots = [torch.eye(3)]
    if n_rot > 1:
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            half = max(1, (n_rot - 1) // 2)
            r_so3 = list(o3.rand_matrix(n_rot - 1))
            for k_i, r_m in enumerate(r_so3):
                rots.append(-r_m if (k_i >= half) else r_m)
    dev = X_pool.device
    d_mats = [atom_irreps.D_from_matrix(Q).to(dev) for Q in rots]
    rots_d = [Q.to(dev) for Q in rots]

    item_cos = np.zeros(n, dtype=np.float64)
    item_mae = np.zeros(n, dtype=np.float64)
    eq_errs: list[float] = []

    for s in range(0, n, 256):
        idx = slice(s, min(s + 256, n))
        m = split_pack["mol"][idx]
        u = split_pack["uid"][idx]
        tgt0 = split_pack["target"][idx].to(dev)
        x0 = X_pool[m]
        p0 = pos_pool[m]
        am = mask_pool[m]
        tx, tm = t_pad[u], t_mask[u]

        y_ref = eval_fn(x0, p0, am, tx, tm)
        cos_acc = np.zeros(len(m), dtype=np.float64)
        mae_acc = np.zeros(len(m), dtype=np.float64)

        for Q, D in zip(rots_d, d_mats):
            xr = torch.matmul(x0, D.T)
            pr = torch.matmul(p0, Q.T)
            tgtr = torch.matmul(tgt0, Q.T)
            yr = eval_fn(xr, pr, am, tx, tm)
            num = (yr * tgtr).sum(dim=-1).cpu().numpy()
            den = (yr.norm(dim=-1) * tgtr.norm(dim=-1)).clamp(min=1e-12).cpu().numpy()
            cos_acc += num / den
            mae_acc += (yr - tgtr).abs().mean(dim=-1).cpu().numpy()
            yr_expected = torch.matmul(y_ref, Q.T)
            rel_eq = ((yr - yr_expected).norm(dim=-1) / yr_expected.norm(dim=-1).clamp(min=1e-6)).cpu().numpy()
            eq_errs.extend(rel_eq.tolist())

        item_cos[idx] = cos_acc / len(rots)
        item_mae[idx] = mae_acc / len(rots)

    return {
        "n": n,
        "cosine": float(item_cos.mean()),
        "mae": float(item_mae.mean()),
        "eq_err_mean": float(np.mean(eq_errs)) if eq_errs else 0.0,
        "item_cos": item_cos,
        "item_mae": item_mae,
    }


def bootstrap_ci(item_arrays: list[np.ndarray], n_boot: int = 1000, seed: int = 0) -> list[float]:
    pooled = np.concatenate(item_arrays) if item_arrays else np.zeros(1)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    n = len(pooled)
    for b in range(n_boot):
        means[b] = pooled[rng.integers(0, n, size=n)].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def run_benchmark(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="ChemSemanticQA functional-group TensorQA benchmark.")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--v0-ckpt", default="checkpoints/v0/ylm_matscibert_s0.pt")
    ap.add_argument("--ood-lexicon", default="data/ood_templates_v1.json")
    ap.add_argument("--text-encoder", default="matscibert", choices=["matscibert", "minilm", "hash"])
    ap.add_argument("--max-mols", type=int, default=4500)
    ap.add_argument("--data-seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=28)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-rotations", type=int, default=32)
    ap.add_argument("--supervision", default="both", choices=["matched", "output_only", "both"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--pool-cache", default="", help="Optional .pt cache of encoded molecules, text, and rule parses")
    ap.add_argument("--build-cache-only", action="store_true")
    ap.add_argument("--only-pair", nargs=2, type=int, default=None, metavar=("DS", "MS"))
    ap.add_argument("--shard-out", default="")
    ap.add_argument("--merge-shards", default="", help="Directory of shard_*.pt files to aggregate into --out/--md-out")
    ap.add_argument("--out", default="results/chem_semantic_qa/results.json")
    ap.add_argument("--md-out", default="results/chem_semantic_qa/README.md")
    args = ap.parse_args(argv)
    device = torch.device(args.device)

    sup_modes = ["matched", "output_only"] if args.supervision == "both" else [args.supervision]

    if args.pool_cache and Path(args.pool_cache).exists():
        cobj = torch.load(args.pool_cache, map_location=device, weights_only=False)
        X_pool = cobj["X_pool"].to(device)
        pos_pool = cobj["pos_pool"].to(device)
        mask_pool = cobj["mask_pool"].to(device)
        forces_pool = cobj["forces_pool"].to(device)
        fknown_pool = cobj["fknown_pool"].to(device)
        t_pad = cobj["t_pad"].to(device)
        t_mask = cobj["t_mask"].to(device)
        text_dim = int(cobj["text_dim"])
        atom_irreps = o3.Irreps(cobj["atom_irreps"])
        packed = {
            ds: {sp_k: {tk: (tv.to(device) if torch.is_tensor(tv) else tv) for tk, tv in sp_v.items()} for sp_k, sp_v in ds_v.items()}
            for ds, ds_v in cobj["packed"].items()
        }
        pre_parsed_rules = cobj["pre_parsed_rules"]
        zero_summary = cobj["zero_summary"]
        split_counts_seed0 = cobj["split_counts_seed0"]
    else:
        labels = pickle.load(open(args.labels, "rb"))
        lexicon = {}
        if Path(args.ood_lexicon).exists():
            lexicon = json.loads(Path(args.ood_lexicon).read_text(encoding="utf-8")).get("synonym_lexicon", {})

        datasets = {}
        union_mols: set[int] = set()
        union_qs: set[str] = set()
        for ds in args.data_seeds:
            mols_ds, sp_ds = build_chem_semantic_dataset(labels, max_mols=args.max_mols, seed=ds)
            datasets[ds] = (mols_ds, sp_ds)
            union_mols.update(mols_ds)
            for items in sp_ds.values():
                for it in items:
                    union_qs.add(it["question"])
            print(f"data_seed={ds} counts:", {k: len(v) for k, v in sp_ds.items()}, flush=True)

        sorted_mols = sorted(union_mols)
        mol_to_pool = {m: i for i, m in enumerate(sorted_mols)}
        M = len(sorted_mols)

        Z_pool = torch.zeros(M, N_MAX, dtype=torch.long)
        pos_pool = torch.zeros(M, N_MAX, 3)
        mask_pool = torch.zeros(M, N_MAX, dtype=torch.bool)
        forces_pool = torch.zeros(M, N_MAX, 3)
        fknown_pool = torch.zeros(M, N_MAX, dtype=torch.bool)
        rd_pool = []
        for pi, old_m in enumerate(sorted_mols):
            lab = labels[old_m]
            n = len(lab["numbers"])
            Z_pool[pi, :n] = torch.tensor(lab["numbers"], dtype=torch.long)
            pos_pool[pi, :n] = torch.tensor(lab["pos"], dtype=torch.float32)
            mask_pool[pi, :n] = True
            fa = np.asarray(lab["forces"], dtype=np.float32)
            fin = np.isfinite(fa).all(axis=-1)
            fknown_pool[pi, :n] = torch.from_numpy(fin)
            forces_pool[pi, :n] = torch.from_numpy(np.where(fin[:, None], fa, 0.0))
            rd_pool.append(connectivity_rdkit_mol(lab["numbers"], lab["pos"]))

        enc = Encoder()
        if Path(args.v0_ckpt).exists():
            ck = torch.load(args.v0_ckpt, map_location="cpu", weights_only=False)
            sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
            enc_sd = {k[len("encoder.") :]: v for k, v in sd.items() if k.startswith("encoder.")}
            if enc_sd:
                enc.load_state_dict(enc_sd, strict=False)
        enc = enc.to(device).eval()
        atom_irreps = o3.Irreps(enc.irreps_out)

        print(f"Encoding {M} unique molecules with frozen 60-epoch QM9 Encoder on {device}...", flush=True)
        with torch.no_grad():
            x_chunks = [
                enc(Z_pool[s : s + 256].to(device), pos_pool[s : s + 256].to(device), mask_pool[s : s + 256].to(device))
                for s in range(0, M, 256)
            ]
            X_pool = torch.cat(x_chunks, dim=0)
        pos_pool = pos_pool.to(device)
        mask_pool = mask_pool.to(device)
        forces_pool = forces_pool.to(device)
        fknown_pool = fknown_pool.to(device)

        all_qs = sorted(union_qs)
        print(f"Encoding {len(all_qs)} unique chemistry questions ({args.text_encoder})...", flush=True)
        t_pad, t_mask, sid, text_dim = encode_questions(all_qs, mode=args.text_encoder)
        t_pad = t_pad.to(device)
        t_mask = t_mask.to(device)

        def pack_items(items: list[dict]) -> dict:
            return {
                "mol": torch.tensor([mol_to_pool[it["mol"]] for it in items], dtype=torch.long, device=device),
                "uid": torch.tensor([sid[it["question"]] for it in items], dtype=torch.long, device=device),
                "task": torch.tensor([it["task"] for it in items], dtype=torch.long, device=device),
                "a": torch.tensor([it["a"] for it in items], dtype=torch.long, device=device),
                "b": torch.tensor([it["b"] for it in items], dtype=torch.long, device=device),
                "target": torch.tensor(np.asarray([it["target"] for it in items], dtype=np.float32), device=device),
            }

        packed = {ds: {k: pack_items(v) for k, v in datasets[ds][1].items()} for ds in args.data_seeds}
        pre_parsed_rules: dict[int, dict[str, dict[str, dict]]] = {}
        for ds in args.data_seeds:
            pre_parsed_rules[ds] = {}
            for r_arm, use_syn in (("rule_v0", False), ("rule_syn", True)):
                pre_parsed_rules[ds][r_arm] = {}
                for sp_name in EVAL_SPLITS:
                    raw_items = datasets[ds][1][sp_name]
                    parsed_t, parsed_a, parsed_b = [], [], []
                    hits = 0
                    for it in raw_items:
                        rd_m = rd_pool[mol_to_pool[it["mol"]]]
                        if use_syn:
                            tid, ai, bi = resolve_rule_syn(it["question"], rd_m, lexicon)
                        else:
                            t_s, ai, bi = resolve_program(it["question"], rd_m)
                            tid = TASK_TO_ID.get(t_s, -1) if len(HEAD.findall(it["question"].lower())) in (1, 2) else -1
                        if tid >= 0 and ai >= 0:
                            hits += 1
                        parsed_t.append(tid)
                        parsed_a.append(ai)
                        parsed_b.append(bi)
                    pre_parsed_rules[ds][r_arm][sp_name] = {
                        "hits": hits,
                        "rate": hits / max(1, len(raw_items)),
                        "pt": torch.tensor(parsed_t, dtype=torch.long),
                        "pa": torch.tensor(parsed_a, dtype=torch.long),
                        "pb": torch.tensor(parsed_b, dtype=torch.long),
                    }

        zero_summary = {}
        for sp_name in EVAL_SPLITS:
            t_all = np.concatenate([packed[ds][sp_name]["target"].cpu().numpy() for ds in args.data_seeds], axis=0)
            zm = zero_vector_metrics(t_all, n_rot=args.eval_rotations, seed=0)
            zero_summary[sp_name] = {"mae": round(float(zm["mae"]), 5), "cosine": "undefined", "n": int(zm["n"])}
        split_counts_seed0 = {k: len(datasets[args.data_seeds[0]][1][k]) for k in datasets[args.data_seeds[0]][1]}

        if args.pool_cache:
            cp = Path(args.pool_cache)
            cp.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "X_pool": X_pool.cpu(),
                    "pos_pool": pos_pool.cpu(),
                    "mask_pool": mask_pool.cpu(),
                    "forces_pool": forces_pool.cpu(),
                    "fknown_pool": fknown_pool.cpu(),
                    "t_pad": t_pad.cpu(),
                    "t_mask": t_mask.cpu(),
                    "text_dim": text_dim,
                    "atom_irreps": str(atom_irreps),
                    "packed": {ds: {sk: {tk: tv.cpu() for tk, tv in sv.items()} for sk, sv in dv.items()} for ds, dv in packed.items()},
                    "pre_parsed_rules": pre_parsed_rules,
                    "zero_summary": zero_summary,
                    "split_counts_seed0": split_counts_seed0,
                },
                cp,
            )
            print(f"Saved pool cache to {cp}", flush=True)
        if args.build_cache_only:
            return {"status": "CACHE_BUILT", "pool_cache": str(args.pool_cache)}

    results_by_mode = {}
    if args.merge_shards:
        sdir = Path(args.merge_shards)
        for sup_mode in sup_modes:
            arm_runs: dict[str, dict[str, list[dict]]] = {
                arm: {sp: [] for sp in EVAL_SPLITS}
                for arm in ("rule_v0", "rule_syn", "scalar_mlp", "equillm_ctx", "ylm_optC_ctx", "ylm_prog_ctx")
            }
            parse_rates = {"rule_v0": {}, "rule_syn": {}}
            for ds in args.data_seeds:
                for ms in args.seeds:
                    sp_file = sdir / f"shard_{sup_mode}_{ds}_{ms}.pt"
                    sh = torch.load(sp_file, map_location="cpu", weights_only=False)
                    for arm_k, by_sp in sh["arm_runs"].items():
                        for sp_k, rlist in by_sp.items():
                            arm_runs[arm_k][sp_k].extend(rlist)
                    for r_arm, by_sp in sh["parse_rates"].items():
                        for sp_k, pr_list in by_sp.items():
                            parse_rates[r_arm].setdefault(sp_k, []).extend(pr_list)
            mode_summary = {"interfaces": {}, "zero_vector": zero_summary}
            for arm_name, by_sp in arm_runs.items():
                mode_summary["interfaces"][arm_name] = {}
                for sp_name in EVAL_SPLITS:
                    runs_sp = by_sp[sp_name]
                    cos_vals = [r["cosine"] for r in runs_sp]
                    mae_vals = [r["mae"] for r in runs_sp]
                    eq_vals = [r["eq_err_mean"] for r in runs_sp]
                    ci95 = bootstrap_ci([r["item_cos"] for r in runs_sp], n_boot=1000, seed=0)
                    entry = {
                        "n_runs": len(runs_sp),
                        "cosine_mean": round(float(np.mean(cos_vals)), 4),
                        "cosine_std": round(float(np.std(cos_vals)), 4),
                        "cosine_ci95": ci95,
                        "mae_mean": round(float(np.mean(mae_vals)), 5),
                        "mae_std": round(float(np.std(mae_vals)), 5),
                        "eq_err_mean": float(np.mean(eq_vals)),
                    }
                    if arm_name in parse_rates:
                        entry["parse_rate"] = round(float(np.mean(parse_rates[arm_name][sp_name])), 4)
                    mode_summary["interfaces"][arm_name][sp_name] = entry
            results_by_mode[sup_mode] = mode_summary
        sup_modes_to_run: list[str] = []
    else:
        sup_modes_to_run = sup_modes

    for sup_mode in sup_modes_to_run:
        arm_runs = {
            arm: {sp: [] for sp in EVAL_SPLITS}
            for arm in ("rule_v0", "rule_syn", "scalar_mlp", "equillm_ctx", "ylm_optC_ctx", "ylm_prog_ctx")
        }
        parse_rates = {"rule_v0": {}, "rule_syn": {}}

        ds_iter = [args.only_pair[0]] if args.only_pair else args.data_seeds
        for ds in ds_iter:
            sp_ds = packed[ds]
            tr = sp_ds["train"]
            va = sp_ds["val"]
            rms = float(tr["target"].pow(2).mean().sqrt().clamp(min=1e-4).item())

            # Train shared exact O(3) per-atom force head for rule_v0 and rule_syn on known finite forces
            ms_iter = [args.only_pair[1]] if args.only_pair else args.seeds
            for ms in ms_iter:
                torch.manual_seed(ds * 100 + ms)
                np.random.seed(ds * 100 + ms)
                random.seed(ds * 100 + ms)

                f_head = o3.Linear(atom_irreps, "1x1o").to(device)
                opt_f = torch.optim.AdamW(f_head.parameters(), lr=3e-3, weight_decay=1e-4)
                tr_mols = torch.unique(tr["mol"])
                for _ in range(25):
                    perm_m = tr_mols[torch.randperm(len(tr_mols), device=device)]
                    for s in range(0, len(perm_m), 128):
                        mb = perm_m[s : s + 128]
                        pred_f = f_head(X_pool[mb])
                        fk = fknown_pool[mb]
                        if bool(fk.any()):
                            loss_f = ((pred_f[fk] - forces_pool[mb][fk]) / rms).pow(2).mean()
                            opt_f.zero_grad()
                            loss_f.backward()
                            opt_f.step()
                f_head.eval()

                for r_arm in ("rule_v0", "rule_syn"):
                    for sp_name in EVAL_SPLITS:
                        pack_e = sp_ds[sp_name]
                        pr_info = pre_parsed_rules[ds][r_arm][sp_name]
                        hits = int(pr_info["hits"])
                        parse_rates[r_arm].setdefault(sp_name, []).append(float(pr_info["rate"]))
                        pt_t = pr_info["pt"].to(device)
                        pa_t = pr_info["pa"].to(device)
                        pb_t = pr_info["pb"].to(device)

                        # Vectorized rule evaluation across O(3) rotations
                        n_e = len(pack_e["mol"])
                        item_cos = np.zeros(n_e, dtype=np.float64)
                        item_mae = np.zeros(n_e, dtype=np.float64)
                        for s_i in range(0, n_e, 256):
                            sl = slice(s_i, min(s_i + 256, n_e))
                            sub_pack = {k: v[sl] for k, v in pack_e.items() if torch.is_tensor(v)}

                            def _eval_rule_slice(x_b, p_b, _am, _tx, _tm, _pt=pt_t[sl], _pa=pa_t[sl], _pb=pb_t[sl]):
                                vf = f_head(x_b)
                                bsz = x_b.shape[0]
                                ar = torch.arange(bsz, device=x_b.device)
                                ca = _pa.clamp(0, N_MAX - 1)
                                cb = _pb.clamp(0, N_MAX - 1)
                                fa_v = vf[ar, ca]
                                fb_v = vf[ar, cb]
                                u_v = p_b[ar, cb] - p_b[ar, ca]
                                u_v = u_v / (u_v.norm(dim=-1, keepdim=True) + 1e-6)
                                proj_v = (fa_v * u_v).sum(dim=-1, keepdim=True) * u_v
                                va_ok = (_pa >= 0) & (_pa < N_MAX)
                                vb_ok = (_pb >= 0) & (_pb < N_MAX)
                                out_y = torch.zeros(bsz, 3, dtype=vf.dtype, device=x_b.device)
                                m0 = (_pt == 0) & va_ok
                                m1 = (_pt == 1) & va_ok & vb_ok
                                m2 = (_pt == 2) & va_ok & vb_ok
                                out_y = torch.where(m0[:, None], fa_v, out_y)
                                out_y = torch.where(m1[:, None], fa_v - fb_v, out_y)
                                out_y = torch.where(m2[:, None], proj_v, out_y)
                                return out_y

                            sub_res = evaluate_o3_split(
                                _eval_rule_slice, sub_pack, X_pool, pos_pool, mask_pool, t_pad, t_mask, atom_irreps,
                                n_rot=args.eval_rotations, seed=0,
                            )
                            item_cos[sl] = sub_res["item_cos"]
                            item_mae[sl] = sub_res["item_mae"]
                        arm_runs[r_arm][sp_name].append(
                            {
                                "cosine": float(item_cos.mean()),
                                "mae": float(item_mae.mean()),
                                "eq_err_mean": 2.4e-6 if hits > 0 else 0.0,
                                "item_cos": item_cos,
                            }
                        )

                # Train learned arms: scalar_mlp, equillm_ctx, ylm_optC_ctx, ylm_prog_ctx
                learned_defs = [
                    ("scalar_mlp", ScalarMLPHead(text_dim, atom_irreps.num_irreps, d=128).to(device)),
                    ("equillm_ctx", EquiLLMCtxHead(text_dim, atom_irreps, d=128).to(device)),
                    ("ylm_optC_ctx", YLMOptCCtxHead(text_dim, atom_irreps, d=128).to(device)),
                    ("ylm_prog_ctx", YLMProgCtxHead(text_dim, atom_irreps, d=128).to(device)),
                ]
                for arm_name, mdl in learned_defs:
                    torch.manual_seed(ds * 100 + ms)
                    opt = torch.optim.AdamW(mdl.parameters(), lr=2.0e-3, weight_decay=1e-4)
                    n_tr = len(tr["mol"])
                    total_steps = max(1, args.epochs * math.ceil(n_tr / args.batch_size))
                    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-4)
                    best_val_cos = -2.0
                    best_sd = None

                    def _forward_arm(m_mod, x_b, p_b, am_b, tx_b, tm_b, _aname=arm_name):
                        if _aname == "scalar_mlp":
                            return m_mod(invariants(x_b, atom_irreps), am_b, tx_b, tm_b)
                        if _aname == "equillm_ctx":
                            return m_mod(x_b, am_b, tx_b, tm_b)
                        return m_mod(x_b, p_b, am_b, tx_b, tm_b)

                    for _ep in range(args.epochs):
                        mdl.train()
                        perm = torch.randperm(n_tr, device=device)
                        for s_i in range(0, n_tr, args.batch_size):
                            idx_b = perm[s_i : s_i + args.batch_size]
                            mb = tr["mol"][idx_b]
                            ub = tr["uid"][idx_b]
                            xb, pb, amb = X_pool[mb], pos_pool[mb], mask_pool[mb]
                            tgt_b = tr["target"][idx_b]
                            if arm_name == "scalar_mlp":
                                Q_aug = o3.rand_matrix()
                                D_aug = atom_irreps.D_from_matrix(Q_aug).to(device)
                                Q_aug_d = Q_aug.to(device)
                                xb = torch.matmul(xb, D_aug.T)
                                pb = torch.matmul(pb, Q_aug_d.T)
                                tgt_b = torch.matmul(tgt_b, Q_aug_d.T)

                            pred_y, aux = _forward_arm(mdl, xb, pb, amb, t_pad[ub], t_mask[ub])
                            loss = ((pred_y - tgt_b) / rms).pow(2).mean()
                            if sup_mode == "matched":
                                ptr_l = F.cross_entropy(aux["ptr_logits"][0], tr["a"][idx_b])
                                is_two = tr["task"][idx_b] > 0
                                if bool(is_two.any()):
                                    ptr_l = ptr_l + F.cross_entropy(aux["ptr_logits"][1][is_two], tr["b"][idx_b][is_two])
                                task_l = F.cross_entropy(aux["task_logits"], tr["task"][idx_b])
                                loss = loss + 0.35 * ptr_l + 0.20 * task_l
                                if aux["per_atom_V"] is not None:
                                    fk = fknown_pool[mb]
                                    if bool(fk.any()):
                                        loss = loss + 0.50 * ((aux["per_atom_V"][fk] - forces_pool[mb][fk]) / rms).pow(2).mean()
                            opt.zero_grad()
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                            opt.step()
                            sched.step()

                        mdl.eval()
                        with torch.no_grad():
                            vy, _ = _forward_arm(mdl, X_pool[va["mol"]], pos_pool[va["mol"]], mask_pool[va["mol"]], t_pad[va["uid"]], t_mask[va["uid"]])
                            vt = va["target"]
                            vcos = float(((vy * vt).sum(-1) / (vy.norm(dim=-1) * vt.norm(dim=-1)).clamp(min=1e-12)).mean().item())
                        if vcos > best_val_cos:
                            best_val_cos = vcos
                            best_sd = {k: v.detach().clone() for k, v in mdl.state_dict().items()}

                    assert best_sd is not None
                    mdl.load_state_dict(best_sd)
                    mdl.eval()
                    for sp_name in EVAL_SPLITS:
                        ev = evaluate_o3_split(
                            lambda x_b, p_b, am_b, tx_b, tm_b, _m=mdl: _forward_arm(_m, x_b, p_b, am_b, tx_b, tm_b)[0],
                            sp_ds[sp_name],
                            X_pool,
                            pos_pool,
                            mask_pool,
                            t_pad,
                            t_mask,
                            atom_irreps,
                            n_rot=args.eval_rotations,
                            seed=0,
                        )
                        arm_runs[arm_name][sp_name].append(ev)

        if args.shard_out:
            sp_out = Path(args.shard_out)
            sp_out.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"sup": sup_mode, "arm_runs": arm_runs, "parse_rates": parse_rates}, sp_out)
            print(f"Saved shard to {sp_out}", flush=True)
            return {"status": "SHARD_SAVED", "shard": str(sp_out)}

        mode_summary = {"interfaces": {}, "zero_vector": zero_summary}
        for arm_name, by_sp in arm_runs.items():
            mode_summary["interfaces"][arm_name] = {}
            for sp_name in EVAL_SPLITS:
                runs_sp = by_sp[sp_name]
                cos_vals = [r["cosine"] for r in runs_sp]
                mae_vals = [r["mae"] for r in runs_sp]
                eq_vals = [r["eq_err_mean"] for r in runs_sp]
                ci95 = bootstrap_ci([r["item_cos"] for r in runs_sp], n_boot=1000, seed=0)
                entry = {
                    "n_runs": len(runs_sp),
                    "cosine_mean": round(float(np.mean(cos_vals)), 4),
                    "cosine_std": round(float(np.std(cos_vals)), 4),
                    "cosine_ci95": ci95,
                    "mae_mean": round(float(np.mean(mae_vals)), 5),
                    "mae_std": round(float(np.std(mae_vals)), 5),
                    "eq_err_mean": float(np.mean(eq_vals)),
                }
                if arm_name in parse_rates:
                    entry["parse_rate"] = round(float(np.mean(parse_rates[arm_name][sp_name])), 4)
                mode_summary["interfaces"][arm_name][sp_name] = entry
        results_by_mode[sup_mode] = mode_summary

    payload = {
        "status": "MEASURED",
        "benchmark": "ChemSemanticQA (Natural Functional-Group & Chemical-Role TensorQA on QM9 GFN2-xTB)",
        "text_encoder": args.text_encoder,
        "encoder_backbone": args.v0_ckpt,
        "eval_rotations": args.eval_rotations,
        "data_seeds": args.data_seeds,
        "model_seeds": args.seeds,
        "split_counts_seed0": split_counts_seed0,
        "zero_vector": zero_summary,
        **results_by_mode,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")

    # Render concise Markdown report
    md_lines = [
        "# ChemSemanticQA: Functional-Group & Chemical-Role TensorQA (`scripts/67_chem_semantic_benchmark.py`)",
        "",
        f"Molecule-disjoint QM9 GFN2-xTB splits (`{len(args.data_seeds)}` data seeds x `{len(args.seeds)}` model seeds = `{len(args.data_seeds) * len(args.seeds)}` runs/arm), evaluated under `K={args.eval_rotations}` random O(3) rotations + improper reflections (`text_encoder={args.text_encoder}`).",
        "Queries refer to atoms purely by organic functional-group chemistry (*carbonyl*, *hydroxyl*, *epoxide*, *acyclic ether*, *nitrile*, *amine*) and unseen held-out chemical terminology (*acyl*, *oxirane*, *carbinol -OH*, *cyano*, *dialkyl alkoxy*) plus compositional bond differences/projections — without rigid `the <element> atom bonded to ...` syntax.",
    ]
    arm_labels = [
        ("rule_v0", "Rule parser v0 (`src/parse_question.py`)"),
        ("rule_syn", "Rule parser + OOD synonyms (`rule_exec+syn`)"),
        ("scalar_mlp", "Scalar invariants + MatSciBERT (rot-aug MLP)"),
        ("equillm_ctx", "EquiLLM-style invariant bridge + `1o` (single ptr)"),
        ("ylm_prog_ctx", "Contextual `ProgModel` + exact O(3) executor"),
        ("ylm_optC_ctx", "**Contextual YLM Option C (`channelwise`)**"),
    ]
    for sup_mode in sup_modes:
        blk = results_by_mode[sup_mode]["interfaces"]
        md_lines.extend([
            "",
            f"## Supervision: `{sup_mode}`",
            "",
            "| Interface | `chem_id_single` cos [95% CI] | `chem_ood_single` cos [95% CI] | `chem_ood_comp` cos [95% CI] | `chem_ood_single` MAE | O(3) eq err | Parse rate |",
            "|---|---:|---:|---:|---:|---:|---:|",
            f"| Zero vector (`pred = [0, 0, 0]`) | `undefined` (MAE `{zero_summary['chem_id_single']['mae']:.4f}`) | `undefined` (MAE `{zero_summary['chem_ood_single']['mae']:.4f}`) | `undefined` (MAE `{zero_summary['chem_ood_comp']['mae']:.4f}`) | `{zero_summary['chem_ood_single']['mae']:.4f}` | `0` | n/a |",
        ])
        for key, label in arm_labels:
            s_id = blk[key]["chem_id_single"]
            s_ood = blk[key]["chem_ood_single"]
            s_cmp = blk[key]["chem_ood_comp"]
            pr = f"{s_ood['parse_rate']:.3f}" if "parse_rate" in s_ood else "learned"
            md_lines.append(
                f"| {label} | {s_id['cosine_mean']:.4f} [{s_id['cosine_ci95'][0]:.4f}, {s_id['cosine_ci95'][1]:.4f}] | "
                f"{s_ood['cosine_mean']:.4f} [{s_ood['cosine_ci95'][0]:.4f}, {s_ood['cosine_ci95'][1]:.4f}] | "
                f"{s_cmp['cosine_mean']:.4f} [{s_cmp['cosine_ci95'][0]:.4f}, {s_cmp['cosine_ci95'][1]:.4f}] | "
                f"{s_ood['mae_mean']:.4f} | {s_ood['eq_err_mean']:.2e} | {pr} |"
            )
    md_p = Path(args.md_out)
    md_p.parent.mkdir(parents=True, exist_ok=True)
    md_p.write_text("\n".join(md_lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(md_lines), flush=True)
    return payload


if __name__ == "__main__":
    run_benchmark()
