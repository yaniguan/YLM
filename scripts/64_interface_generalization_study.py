"""Multi-seed benchmark comparing language-geometry interfaces under matched supervision on QM9 GFN2-xTB.

Compares five interfaces mounted on the same frozen 60-epoch QM9 equivariant Encoder
(checkpoints/v0/ylm_matscibert_s0.pt) and frozen MiniLM-L6-v2 text representations across
multiple dataset seeds x model seeds (--data-seeds 0 1 2 --seeds 0 1 2):
  1. rule_exec       Hand-written rule parser (src/parse_question.py) + exact O(3) executor
  2. rule_exec+syn   Same regex parser augmented with the frozen OOD synonym lexicon + element-group rule
  3. optA_cont       Single-pointer invariant cross-attention (Option A)
  4. optBC_cont      Dual-pointer + unconstrained text-regressed continuous coefficients (B/C-lite)
  5. group_prog      Neuro-symbolic discrete operator + pointer/set-mask selector + exact O(3) executor

Scope note on `group_ood` (`group_stats` in `results.json`):
  Because the official `v0.1.0` release stores per-atom forces only on asked target atoms (`57,211` of
  `356,749` atoms = `16.0%`), retaining an element-class group only when every atom of that class has a
  finite force filters out almost all multi-carbon groups (`1,318` of `1,330` chosen molecules with >= 2
  carbons in `data_seed=0`). As measured, `group_ood` evaluates net force on 2-3 N/O/F atoms of one element
  class (`147` two-atom and `9` three-atom masks across `heteroatom`, `oxygen`, `nitrogen`, plus `2` `carbon`
  pairs), not general multi-atom functional-group generalization.

Supports three supervision regimes via --supervision {native,matched,output_only,all}:
  - matched:     Every learned arm receives output MSE + pointer CE + per-atom xTB force MSE
                 (plus task CE and group-mask BCE where dedicated heads exist).
  - output_only: Every learned arm receives ONLY the final 3D output-vector MSE loss.
  - native:      Historical repo configuration (group_prog gets auxiliary losses; optA_cont and
                 optBC_cont get final-vector MSE only).

OOD evaluation phrasings are loaded from a frozen external template bank (data/ood_templates_v1.json,
12 templates per task = 48 templates, verified by SHA-256) kept separate from training templates.

Run:
  python scripts/64_interface_generalization_study.py --labels <qm9_xtb.pkl> --questions <tensorqa_v0.json>
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import random
import re
import sys
import tempfile

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdDetermineBonds
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import src  # noqa: E402, F401
from e3nn import o3  # noqa: E402
from src.baselines import zero_vector_metrics  # noqa: E402
from src.encoder import Encoder  # noqa: E402
from src.irreps_to_text import IrrepsToText, invariants  # noqa: E402
from src.parse_question import HEAD, resolve_program  # noqa: E402
from src.prog import OPS_GROUP  # noqa: E402

RDLogger.DisableLog("rdApp.*")
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OOD_TEMPLATES_PATH = REPO_ROOT / "data" / "ood_templates_v1.json"
OOD_TEMPLATES_V1_SHA256 = "07636edb7ed5200c4ff35caf2b91c825fc6ab61dd8d75a29b69ff33de135dcb4"

ANG_TO_BOHR = 1.8897261246
N_MAX = 29
DESC_RE = re.compile(r"(the (?:hydrogen|carbon|nitrogen|oxygen|fluorine) atom[^?.!]*)")
ELEMENTS = ("hydrogen", "carbon", "nitrogen", "oxygen", "fluorine")
EVAL_NAMES = ["rigid_single", "ood_synonym_single", "ood_synonym_comp", "group_ood"]

TRAIN_TMPL = {
    "force": [
        "What is the force on {a}?",
        "Give the force vector acting on {a}.",
        "Predict the force felt by {a}.",
        "Compute the 3D force vector on {a}.",
        "Report the atomic force experienced by {a}.",
    ],
    "diff": [
        "What is the difference between the force on {a} and the force on {b}?",
        "Subtract the force on {b} from the force on {a}.",
        "Give the force on {a} minus the force on {b}.",
        "Compute the vector difference: force on {a} less force on {b}.",
    ],
    "proj": [
        "What is the vector projection of the force on {a} onto the direction toward {b}?",
        "Project the force on {a} onto the line pointing to {b}.",
        "Give the axial projection of the force on {a} along the line toward {b}.",
    ],
    "group": [
        "What is the net force vector on {grp}?",
        "Give the sum of forces on {grp} in this molecule.",
        "Compute the total force vector summed over {grp}.",
    ],
}

GROUP_DEFS = [
    (
        "heteroatom",
        lambda z: z in (7, 8, 9),
        "all heteroatoms (nitrogen, oxygen, and fluorine)",
    ),
    ("oxygen", lambda z: z == 8, "all oxygen atoms"),
    ("nitrogen", lambda z: z == 7, "all nitrogen atoms"),
    ("carbon", lambda z: z == 6, "all carbon atoms"),
]

GROUP_CUE_RE = re.compile(
    r"\b(sum|summed|combined|aggregate|resultant|collective|total|net|cumulative|across|over|belonging to)\b"
)
GROUP_CLASS_RULES = [
    ("heteroatom", re.compile(r"\bheteroatoms?\b"), lambda z: z in (7, 8, 9)),
    ("oxygen", re.compile(r"\boxygens?\b"), lambda z: z == 8),
    ("nitrogen", re.compile(r"\bnitrogens?\b"), lambda z: z == 7),
    ("carbon", re.compile(r"\bcarbons?\b"), lambda z: z == 6),
    ("hydrogen", re.compile(r"\bhydrogens?\b"), lambda z: z == 1),
    ("fluorine", re.compile(r"\bfluorines?\b"), lambda z: z == 9),
]

SUPERVISION_MODES = ("matched", "native", "output_only")


def supervision_by_arm(mode: str) -> dict[str, dict]:
    """Document exact loss terms and weights applied to every arm under `mode`."""
    rule_meta = {
        "losses": ["per_atom_force_mse"],
        "weights": {"per_atom_force_mse": 1.0},
        "notes": "Linear 1x1o readout trained on known xTB per-atom forces of train molecules; deterministic O(3) execution.",
    }
    if mode == "output_only":
        return {
            "rule_exec": rule_meta,
            "rule_exec+syn": rule_meta,
            "optA_cont": {"losses": ["output_vec_mse"], "weights": {"output_vec_mse": 1.0}},
            "optBC_cont": {"losses": ["output_vec_mse"], "weights": {"output_vec_mse": 1.0}},
            "group_prog": {"losses": ["output_vec_mse"], "weights": {"output_vec_mse": 1.0}},
        }
    if mode == "native":
        return {
            "rule_exec": rule_meta,
            "rule_exec+syn": rule_meta,
            "optA_cont": {"losses": ["output_vec_mse"], "weights": {"output_vec_mse": 1.0}},
            "optBC_cont": {"losses": ["output_vec_mse"], "weights": {"output_vec_mse": 1.0}},
            "group_prog": {
                "losses": [
                    "output_vec_mse",
                    "task_ce",
                    "ptr1_ce",
                    "ptr2_ce",
                    "group_mask_bce",
                    "per_atom_force_mse",
                ],
                "weights": {
                    "output_vec_mse": 1.0,
                    "task_ce": 0.5,
                    "ptr1_ce": 0.5,
                    "ptr2_ce": 0.5,
                    "group_mask_bce": 0.5,
                    "per_atom_force_mse": 0.5,
                },
            },
        }
    if mode == "matched":
        return {
            "rule_exec": rule_meta,
            "rule_exec+syn": rule_meta,
            "optA_cont": {
                "losses": ["output_vec_mse", "ptr1_ce", "per_atom_force_mse"],
                "weights": {"output_vec_mse": 1.0, "ptr1_ce": 0.5, "per_atom_force_mse": 0.5},
                "notes": "Single-pointer Option A cross-attention receives ptr1 CE on single/two-atom questions and per-atom force MSE.",
            },
            "optBC_cont": {
                "losses": ["output_vec_mse", "ptr1_ce", "ptr2_ce", "per_atom_force_mse"],
                "weights": {"output_vec_mse": 1.0, "ptr1_ce": 0.5, "ptr2_ce": 0.5, "per_atom_force_mse": 0.5},
                "notes": "Dual-pointer continuous interface receives ptr1 CE, ptr2 CE, and per-atom force MSE (no discrete task/group head).",
            },
            "group_prog": {
                "losses": [
                    "output_vec_mse",
                    "task_ce",
                    "ptr1_ce",
                    "ptr2_ce",
                    "group_mask_bce",
                    "per_atom_force_mse",
                ],
                "weights": {
                    "output_vec_mse": 1.0,
                    "task_ce": 0.5,
                    "ptr1_ce": 0.5,
                    "ptr2_ce": 0.5,
                    "group_mask_bce": 0.5,
                    "per_atom_force_mse": 0.5,
                },
                "notes": "Neuro-symbolic interface receives the same pointer CE and per-atom force MSE plus CE/BCE for its discrete task and group heads.",
            },
        }
    raise ValueError(f"Unknown supervision mode: {mode!r}")


def canonical_lf_sha256(path: Path) -> str:
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def load_ood_templates(path: str | os.PathLike = DEFAULT_OOD_TEMPLATES_PATH) -> tuple[dict, str]:
    """Load and verify the frozen held-out OOD template specification."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Missing frozen OOD template file: {p}")
    sha = canonical_lf_sha256(p)
    if p.resolve() == DEFAULT_OOD_TEMPLATES_PATH.resolve() and sha != OOD_TEMPLATES_V1_SHA256:
        raise ValueError(
            f"Frozen OOD template SHA-256 mismatch for {p}: expected {OOD_TEMPLATES_V1_SHA256}, got {sha}"
        )
    spec = json.loads(p.read_text(encoding="utf-8"))
    train_strings = {t.strip().lower() for ts in TRAIN_TMPL.values() for t in ts}
    for task in ("force", "diff", "proj", "group"):
        entries = spec["templates"].get(task, [])
        if len(entries) < 10:
            raise ValueError(f"Expected >= 10 frozen OOD templates for task {task!r}, got {len(entries)}")
        for item in entries:
            if item["template"].strip().lower() in train_strings:
                raise ValueError(f"OOD template {item['id']} overlaps with TRAIN_TMPL")
    return spec, sha


class IdentityEncoder(nn.Module):
    """Pass-through wrapper when pre-extracted equivariant features x are fed directly."""

    def __init__(self, irreps_out):
        super().__init__()
        self.irreps_out = o3.Irreps(irreps_out)

    def forward(self, x_pre, pos=None, atom_mask=None):
        return x_pre


def extract_1o_transposed(x: torch.Tensor, irreps: o3.Irreps) -> torch.Tensor:
    """Extract all parity-odd vector (`1o`) channels as contiguous `(..., 3, mul_1o)` for fast BLAS."""
    parts = []
    for (mul, ir), sl in zip(irreps, irreps.slices()):
        if ir.l == 1 and ir.p == -1:
            parts.append(x[..., sl].reshape(*x.shape[:-1], mul, 3))
    return torch.cat(parts, dim=-2).transpose(-1, -2).contiguous()


def find_1o_instruction(lin: o3.Linear) -> tuple[slice, tuple[int, ...], float] | None:
    """Locate the `(1o -> 1o)` weight block and normalization factor inside an `o3.Linear`."""
    offset = 0
    hits = []
    for ins in lin.instructions:
        ir_in = lin.irreps_in[ins.i_in].ir
        ir_out = lin.irreps_out[ins.i_out].ir
        n_w = int(np.prod(ins.path_shape))
        if ir_in.l == 1 and ir_in.p == -1 and ir_out.l == 1 and ir_out.p == -1:
            hits.append((slice(offset, offset + n_w), tuple(ins.path_shape), float(ins.path_weight)))
        offset += n_w
    return hits[0] if len(hits) == 1 else None


class FrozenOptA(nn.Module):
    def __init__(self, text_dim: int, irreps_out, d: int = 128, dropout: float = 0.2):
        super().__init__()
        self.irreps_out = o3.Irreps(irreps_out)
        self.dropout = dropout
        self.text_proj = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, d), nn.SiLU())
        self.cross = IrrepsToText(d, self.irreps_out, "32x0e + 32x1o + 8x1e + 8x2e", option="A")
        self.token_w = nn.Linear(d, 1)
        self.readout = o3.Linear(self.cross.out_irreps, "1x1o")
        self._v_1o_info = find_1o_instruction(self.cross.v)
        self._r_1o_info = find_1o_instruction(self.readout)

    def forward(
        self,
        x,
        pos,
        atom_mask,
        text,
        text_mask,
        return_aux: bool = False,
        inv_x: torch.Tensor | None = None,
        x_1o_t: torch.Tensor | None = None,
    ):
        t_in = nn.functional.dropout(text, p=self.dropout, training=self.training)
        h = self.text_proj(t_in)
        inv = inv_x if inv_x is not None else invariants(x, self.irreps_out, self.cross.legacy_odd_scalars)
        q = self.cross.q(h)
        k = self.cross.k(inv)
        raw_scores = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(self.cross.key_dim)
        has_atom = atom_mask.any(dim=-1)
        safe_mask = atom_mask.clone()
        safe_mask[~has_atom, 0] = True
        attn = raw_scores.masked_fill(~safe_mask[:, None, :], float("-inf")).softmax(dim=-1) * has_atom[
            :, None, None
        ].to(raw_scores.dtype)
        w = self.token_w(h).squeeze(-1).masked_fill(~text_mask, float("-inf")).softmax(-1)

        if x_1o_t is not None and self._v_1o_info is not None and self._r_1o_info is not None:
            B, T_len = h.shape[0], h.shape[1]
            N_at = atom_mask.shape[1]
            v_sl, v_sh, v_pw = self._v_1o_info
            r_sl, _r_sh, r_pw = self._r_1o_info
            w_v = self.cross.v.weight[v_sl].reshape(v_sh) * v_pw
            w_r = self.readout.weight[r_sl].reshape(-1) * r_pw
            v_1o = (x_1o_t @ w_v) * atom_mask[..., None, None]  # (B, N, 3, 32)
            picked_1o = torch.bmm(attn, v_1o.reshape(B, N_at, 96)).reshape(B, T_len, 3, 32)
            total_1o = v_1o.sum(dim=1, keepdim=True)
            ga_1o = torch.sigmoid(self.cross.gate_attn(h))[:, :, None, 32:64]
            gs_1o = self.cross.gate_sum(h)[:, :, None, 32:64]
            e_1o = (ga_1o * picked_1o + gs_1o * total_1o).reshape(B, T_len, 96)
            ep_1o = torch.bmm(w.unsqueeze(1), e_1o).reshape(B, 3, 32)
            y = ep_1o @ w_r
            if not return_aux:
                return y
            ptr_logit = torch.bmm(w.unsqueeze(1), raw_scores).squeeze(1).masked_fill(~atom_mask, float("-inf"))
            v_atom = v_1o @ w_r
            return y, {
                "ptr_logits": [ptr_logit],
                "per_atom_V": v_atom,
                "attn_pool": torch.bmm(w.unsqueeze(1), attn).squeeze(1),
            }

        v_mid = self.cross.v(x) * atom_mask[..., None]
        picked = torch.bmm(attn, v_mid)
        total = v_mid.sum(dim=1, keepdim=True)
        g_attn = torch.sigmoid(self.cross.gate_attn(h))[..., self.cross.expand]
        g_sum = self.cross.gate_sum(h)[..., self.cross.expand]
        e = g_attn * picked + g_sum * total
        y = self.readout(torch.bmm(w.unsqueeze(1), e).squeeze(1))
        if not return_aux:
            return y
        ptr_logit = torch.bmm(w.unsqueeze(1), raw_scores).squeeze(1).masked_fill(~atom_mask, float("-inf"))
        v_atom = self.readout(v_mid) * atom_mask[..., None]
        return y, {
            "ptr_logits": [ptr_logit],
            "per_atom_V": v_atom,
            "attn_pool": torch.bmm(w.unsqueeze(1), attn).squeeze(1),
        }


class FrozenOptBCLite(nn.Module):
    """Dual-pointer + unconstrained text-regressed continuous coefficients (c1..c4)."""

    def __init__(self, text_dim: int, irreps_out, d: int = 128, key: int = 64, dropout: float = 0.2):
        super().__init__()
        self.irreps_out = o3.Irreps(irreps_out)
        self.key = key
        self.dropout = dropout
        self.text_proj = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, d), nn.SiLU())
        self.token_w = nn.ModuleList([nn.Linear(d, 1) for _ in range(2)])
        self.q = nn.ModuleList([nn.Linear(d, key) for _ in range(2)])
        self.k = nn.Sequential(nn.Linear(self.irreps_out.num_irreps, 128), nn.SiLU(), nn.Linear(128, key))
        self.value = o3.Linear(self.irreps_out, "1x1o")
        self.coef = nn.Sequential(nn.Linear(3 * d, d), nn.SiLU(), nn.Linear(d, 4))
        self._val_1o_info = find_1o_instruction(self.value)

    def forward(
        self,
        x,
        pos,
        atom_mask,
        text,
        text_mask,
        return_aux: bool = False,
        inv_x: torch.Tensor | None = None,
        x_1o_t: torch.Tensor | None = None,
    ):
        t_in = nn.functional.dropout(text, p=self.dropout, training=self.training)
        h = self.text_proj(t_in)
        inv = inv_x if inv_x is not None else invariants(x, self.irreps_out)
        keys = self.k(inv)
        if x_1o_t is not None and self._val_1o_info is not None:
            v_sl, _v_sh, v_pw = self._val_1o_info
            v = (x_1o_t @ (self.value.weight[v_sl].reshape(-1) * v_pw)) * atom_mask[..., None]
        else:
            v = self.value(x) * atom_mask[..., None]
        denom = atom_mask.sum(1).clamp(min=1)[:, None, None]
        centered = (pos - (pos * atom_mask[..., None]).sum(1, keepdim=True) / denom) * atom_mask[..., None]
        has_atoms = atom_mask.any(dim=1)
        safe_mask = atom_mask.clone()
        safe_mask[~has_atoms, 0] = True
        F, P, pooled, ptr_logits = [], [], [], []
        for i in range(2):
            w = self.token_w[i](h).squeeze(-1).masked_fill(~text_mask, float("-inf")).softmax(-1)
            hk = torch.bmm(w.unsqueeze(1), h).squeeze(1)
            raw_lg = torch.bmm(keys, self.q[i](hk).unsqueeze(-1)).squeeze(-1) / math.sqrt(self.key)
            lg = raw_lg.masked_fill(~atom_mask, float("-inf"))
            a = raw_lg.masked_fill(~safe_mask, float("-inf")).softmax(-1) * has_atoms[:, None].to(h.dtype)
            F.append(torch.bmm(a.unsqueeze(1), v).squeeze(1))
            P.append(torch.bmm(a.unsqueeze(1), centered).squeeze(1))
            pooled.append(hk)
            ptr_logits.append(lg)
        cls = (h * text_mask[..., None]).sum(1) / text_mask.sum(1, keepdim=True).clamp(min=1)
        c = self.coef(torch.cat(pooled + [cls], -1))
        u = P[1] - P[0]
        u = u / (u.pow(2).sum(-1, keepdim=True) + 1e-6).sqrt()
        p1 = (F[0] * u).sum(-1, keepdim=True) * u
        p2 = (F[1] * u).sum(-1, keepdim=True) * u
        y = c[:, 0:1] * F[0] + c[:, 1:2] * F[1] + c[:, 2:3] * p1 + c[:, 3:4] * p2
        if not return_aux:
            return y
        return y, {"ptr_logits": ptr_logits, "per_atom_V": v, "coefficients": c}


class FrozenGroupProg(nn.Module):
    """Neuro-symbolic discrete operator + pointer/set-mask selector + exact O(3) executor."""

    def __init__(self, text_dim: int, irreps_out, d: int = 128, key: int = 64, dropout: float = 0.2):
        super().__init__()
        from src.prog import GroupProgModel

        self.inner = GroupProgModel(
            text_dim=text_dim,
            d=d,
            key=key,
            encoder=IdentityEncoder(irreps_out),
            text_dropout=dropout,
        )
        self._val_1o_info = find_1o_instruction(self.inner.value)

    def forward(
        self,
        x,
        pos,
        atom_mask,
        text,
        text_mask,
        return_aux: bool = False,
        inv_x: torch.Tensor | None = None,
        x_1o_t: torch.Tensor | None = None,
    ):
        if inv_x is not None and x_1o_t is not None and self._val_1o_info is not None:
            g = self.inner
            t_in = text.to(pos.dtype)
            if g.text_dropout > 0.0 and self.training:
                t_in = nn.functional.dropout(t_in, p=g.text_dropout, training=True)
            h = g.text_proj(t_in)
            keys = g.k(inv_x)
            v_sl, _v_sh, v_pw = self._val_1o_info
            v = (x_1o_t @ (g.value.weight[v_sl].reshape(-1) * v_pw)) * atom_mask[..., None]
            g.last_V = v
            denom_atoms = atom_mask.sum(1).clamp(min=1)[:, None, None]
            centered = (pos - (pos * atom_mask[..., None]).sum(1, keepdim=True) / denom_atoms) * atom_mask[..., None]
            has_atoms = atom_mask.any(dim=1)
            safe_mask = atom_mask.clone()
            safe_mask[~has_atoms, 0] = True
            F_list, P_list, pooled, logits = [], [], [], []
            for k_i in range(2):
                w = g.token_w[k_i](h).squeeze(-1).masked_fill(~text_mask, float("-inf")).softmax(-1)
                hk = torch.bmm(w.unsqueeze(1), h).squeeze(1)
                raw_lg = torch.bmm(keys, g.q[k_i](hk).unsqueeze(-1)).squeeze(-1) / math.sqrt(g.key)
                lg = raw_lg.masked_fill(~atom_mask, float("-inf"))
                a = raw_lg.masked_fill(~safe_mask, float("-inf")).softmax(-1)
                if not self.training:
                    a = torch.nn.functional.one_hot(a.argmax(-1), lg.shape[-1]).to(lg.dtype)
                a = a * has_atoms[:, None].to(a.dtype)
                F_list.append(torch.bmm(a.unsqueeze(1), v).squeeze(1))
                P_list.append(torch.bmm(a.unsqueeze(1), centered).squeeze(1))
                pooled.append(hk)
                logits.append(lg)
            cls = (h * text_mask[..., None]).sum(1) / text_mask.sum(1, keepdim=True).clamp(min=1)
            aux = dict(ptr_logits=logits, per_atom_V=v)
            wg = g.group_w(h).squeeze(-1).masked_fill(~text_mask, float("-inf")).softmax(-1)
            hg = torch.bmm(wg.unsqueeze(1), h).squeeze(1)
            pooled.append(hg)
            grp_raw = torch.bmm(keys, g.group_q(hg).unsqueeze(-1)).squeeze(-1) / math.sqrt(g.key) + g.group_bias
            if self.training:
                gm = torch.sigmoid(grp_raw) * atom_mask.to(v.dtype)
            else:
                hard = (grp_raw > 0.0) & atom_mask
                empty_pred = has_atoms & (~hard.any(dim=-1))
                if empty_pred.any():
                    fallback = torch.nn.functional.one_hot(
                        grp_raw.masked_fill(~safe_mask, float("-inf")).argmax(-1), grp_raw.shape[-1]
                    ).bool()
                    hard = torch.where(empty_pred[:, None], fallback & atom_mask, hard)
                gm = (hard & has_atoms[:, None]).to(v.dtype)
            F_grp = torch.bmm(gm.unsqueeze(1), v).squeeze(1)
            aux["group_logits"] = grp_raw
            aux["group_mask"] = gm
            task_logits = g.task_head(torch.cat(pooled + [cls], -1))
            aux["task_logits"] = task_logits
            p = task_logits.softmax(-1)
            if not self.training:
                p = torch.nn.functional.one_hot(task_logits.argmax(-1), len(g.ops)).to(p.dtype)
            u = P_list[1] - P_list[0]
            u = u / (u.pow(2).sum(-1, keepdim=True) + 1e-6).sqrt()
            y = (
                p[:, 0:1] * F_list[0]
                + p[:, 1:2] * (F_list[0] - F_list[1])
                + p[:, 2:3] * (F_list[0] * u).sum(-1, keepdim=True) * u
                + p[:, 3:4] * F_grp
            )
            return (y, aux) if return_aux else y

        y, aux = self.inner(x, pos, atom_mask, text, text_mask)
        if not return_aux:
            return y
        aux_out = dict(aux)
        aux_out["per_atom_V"] = self.inner.last_V
        return y, aux_out


def synonymize_desc(desc: str, lexicon: dict) -> str:
    s = desc
    for src_p, dst_p in lexicon["ring_substitutions"]:
        s = s.replace(src_p, dst_p)
    for src_p, dst_p in lexicon["bond_substitutions"]:
        s = s.replace(src_p, dst_p)
    src_noun, dst_noun = lexicon["atom_head_noun"]
    for el in ELEMENTS:
        s = re.sub(rf"\bthe {el} {re.escape(src_noun)}\b", f"the {el} {dst_noun}", s)
    return re.sub(r"\s+", " ", s).strip()


def resolve_program_with_synonyms(question: str, rdkit_mol, lexicon: dict) -> tuple[int, list[int], np.ndarray]:
    """Augmented rule baseline (`rule_exec+syn`): synonym normalization + element-class group rule."""
    q = question.lower()
    for src_p, dst_p in lexicon["ring_substitutions"]:
        q = q.replace(dst_p.lower(), src_p.lower())
    for src_p, dst_p in lexicon["bond_substitutions"]:
        q = q.replace(dst_p.lower(), src_p.lower())
    src_noun, dst_noun = lexicon["atom_head_noun"]
    for el in ELEMENTS:
        q = re.sub(rf"\bthe {el} {re.escape(dst_noun.lower())}\b", f"the {el} {src_noun.lower()}", q)

    q_norm = (
        q.replace("felt at ", "felt by ")
        .replace("acting at ", "acting on ")
        .replace("exerted at ", "exerted on ")
        .replace("exceed ", "excess ")
        .replace("as negative", "negative term")
        .replace("contrast", "difference")
        .replace("imbalance", "difference")
        .replace("resolve ", "resolved ")
        .replace("collinear", "parallel")
        .replace("aligned with", "parallel to")
        .replace("directional projection", "projection")
    )

    gm = np.zeros(N_MAX, dtype=np.float32)
    n_heads = len(HEAD.findall(q_norm))
    if n_heads in (1, 2):
        t_res, a_res, b_res = resolve_program(q_norm, rdkit_mol)
        t_id = {"force": 0, "diff": 1, "proj": 2}.get(t_res, -1)
        return t_id, [int(a_res), int(b_res)], gm

    if GROUP_CUE_RE.search(q_norm):
        for _cls_name, cls_re, pred_fn in GROUP_CLASS_RULES:
            if cls_re.search(q_norm):
                hits = [a.GetIdx() for a in rdkit_mol.GetAtoms() if pred_fn(a.GetAtomicNum())]
                if hits:
                    for idx in hits:
                        if idx < N_MAX:
                            gm[idx] = 1.0
                    return 3, [-1, -1], gm
                break
    return -1, [-1, -1], gm


def connectivity_mol(numbers, pos_bohr):
    rd = Chem.RWMol()
    for z in numbers:
        rd.AddAtom(Chem.Atom(int(z)))
    conf = Chem.Conformer(len(numbers))
    for k, p in enumerate(np.asarray(pos_bohr, dtype=float) / ANG_TO_BOHR):
        conf.SetAtomPosition(k, tuple(float(v) for v in p))
    rd.AddConformer(conf)
    mol = rd.GetMol()
    rdDetermineBonds.DetermineConnectivity(mol)
    Chem.FastFindRings(mol)
    return mol


def build_dataset(
    labels,
    v0_questions,
    ood_spec: dict,
    n_train: int = 900,
    n_val: int = 180,
    n_test: int = 250,
    seed: int = 0,
):
    rng = random.Random(seed)
    atom_desc_by_mol: dict[int, dict[int, str]] = defaultdict(dict)
    split_by_mol: dict[int, str] = {}
    for q in v0_questions:
        if q["split"] == "test_heldout":
            continue
        m = int(q["mol"])
        split_by_mol[m] = q["split"]
        if q["task"] == "force":
            match = DESC_RE.search(q["question"])
            if match:
                atom_desc_by_mol[m][int(q["atom"])] = match.group(1).strip()

    pools = {"train": [], "val": [], "test": []}
    for m, sp in sorted(split_by_mol.items()):
        if sp in pools and len(atom_desc_by_mol[m]) >= 2:
            pools[sp].append(m)
    for sp in pools:
        rng.shuffle(pools[sp])

    def has_complete_group(old_m: int) -> bool:
        lab = labels[old_m]
        Z_m = [int(z) for z in lab["numbers"]]
        f_m = np.asarray(lab["forces"], dtype=np.float64)
        for _, pred_fn, _ in GROUP_DEFS:
            cls_idx = [i for i, z in enumerate(Z_m) if pred_fn(z)]
            if len(cls_idx) >= 2 and all(np.isfinite(f_m[i]).all() for i in cls_idx):
                return True
        return False

    def select_split_mols(pool: list[int], k: int, min_group: int) -> list[int]:
        grp = [m for m in pool if has_complete_group(m)]
        other = [m for m in pool if not has_complete_group(m)]
        take_g = grp[: min(len(grp), min_group)]
        rem = (grp[len(take_g) :] + other)[: max(0, k - len(take_g))]
        out = take_g + rem
        rng.shuffle(out)
        return out

    chosen_mols = (
        select_split_mols(pools["train"], n_train, min_group=350)
        + select_split_mols(pools["val"], n_val, min_group=70)
        + select_split_mols(pools["test"], n_test, min_group=120)
    )
    mol_remap = {old_m: new_m for new_m, old_m in enumerate(chosen_mols)}

    records = {
        "train": [],
        "val": [],
        "rigid_single": [],
        "ood_synonym_single": [],
        "ood_synonym_comp": [],
        "group_ood": [],
    }
    lexicon = ood_spec["synonym_lexicon"]
    group_ood_phrases = ood_spec["group_ood_phrases"]
    ood_tmpls = ood_spec["templates"]
    ood_cursors = {t: 0 for t in ("force", "diff", "proj", "group")}
    ood_orders = {}
    for t in ("force", "diff", "proj", "group"):
        order = list(range(len(ood_tmpls[t])))
        rng.shuffle(order)
        ood_orders[t] = order

    def next_ood_template(task_name: str) -> dict:
        order = ood_orders[task_name]
        cur = ood_cursors[task_name]
        if cur > 0 and cur % len(order) == 0:
            rng.shuffle(order)
        entry = ood_tmpls[task_name][order[cur % len(order)]]
        ood_cursors[task_name] = cur + 1
        return entry

    def make_item(
        m_new,
        old_m,
        task_name,
        q_str,
        target,
        a=-1,
        b=-1,
        gmask=None,
        template_id=None,
        group_class: str | None = None,
    ):
        gm = np.zeros(N_MAX, dtype=np.float32)
        if gmask is not None:
            for idx in gmask:
                gm[idx] = 1.0
        return {
            "mol": m_new,
            "old_mol": int(old_m),
            "task": OPS_GROUP.index(task_name),
            "task_name": task_name,
            "question": q_str,
            "target": np.asarray(target, dtype=np.float32),
            "atoms": [int(a), int(b)],
            "group_mask": gm,
            "template_id": template_id,
            "group_class": group_class,
        }

    for old_m in chosen_mols:
        m_new = mol_remap[old_m]
        sp = split_by_mol[old_m]
        lab = labels[old_m]
        Z = [int(z) for z in lab["numbers"]]
        pos = np.asarray(lab["pos"], dtype=np.float64)
        forces = np.asarray(lab["forces"], dtype=np.float64)
        descs = atom_desc_by_mol[old_m]
        valid_atoms = [a for a in sorted(descs) if np.isfinite(forces[a]).all()]
        if len(valid_atoms) < 2:
            continue

        a0 = rng.choice(valid_atoms)
        if np.linalg.norm(forces[a0]) > 1e-3:
            if sp in ("train", "val"):
                q_tr = rng.choice(TRAIN_TMPL["force"]).format(a=descs[a0])
                records[sp].append(make_item(m_new, old_m, "force", q_tr, forces[a0], a=a0))
            else:
                q_id = rng.choice(TRAIN_TMPL["force"]).format(a=descs[a0])
                t_ood = next_ood_template("force")
                q_ood = t_ood["template"].format(a=synonymize_desc(descs[a0], lexicon))
                records["rigid_single"].append(make_item(m_new, old_m, "force", q_id, forces[a0], a=a0))
                records["ood_synonym_single"].append(
                    make_item(m_new, old_m, "force", q_ood, forces[a0], a=a0, template_id=t_ood["id"])
                )

        a1, b1 = rng.sample(valid_atoms, 2)
        diff_vec = forces[a1] - forces[b1]
        u = pos[b1] - pos[a1]
        u = u / max(np.linalg.norm(u), 1e-8)
        proj_vec = (forces[a1] @ u) * u
        for tname, tvec in (("diff", diff_vec), ("proj", proj_vec)):
            if np.linalg.norm(tvec) <= 1e-3:
                continue
            if sp in ("train", "val"):
                q_tr = rng.choice(TRAIN_TMPL[tname]).format(a=descs[a1], b=descs[b1])
                records[sp].append(make_item(m_new, old_m, tname, q_tr, tvec, a=a1, b=b1))
            else:
                t_ood = next_ood_template(tname)
                q_ood = t_ood["template"].format(
                    a=synonymize_desc(descs[a1], lexicon),
                    b=synonymize_desc(descs[b1], lexicon),
                )
                records["ood_synonym_comp"].append(
                    make_item(m_new, old_m, tname, q_ood, tvec, a=a1, b=b1, template_id=t_ood["id"])
                )

        n_grp_added = 0
        for g_key, pred_fn, grp_train in GROUP_DEFS:
            all_cls = [idx for idx, z in enumerate(Z) if pred_fn(z)]
            if len(all_cls) >= 2 and all(np.isfinite(forces[idx]).all() for idx in all_cls):
                g_vec = forces[all_cls].sum(axis=0)
                if np.linalg.norm(g_vec) > 2e-3:
                    if sp in ("train", "val"):
                        q_tr = rng.choice(TRAIN_TMPL["group"]).format(grp=grp_train)
                        records[sp].append(
                            make_item(m_new, old_m, "group", q_tr, g_vec, gmask=all_cls, group_class=g_key)
                        )
                    else:
                        t_ood = next_ood_template("group")
                        q_ood = t_ood["template"].format(grp=group_ood_phrases[g_key])
                        records["group_ood"].append(
                            make_item(
                                m_new,
                                old_m,
                                "group",
                                q_ood,
                                g_vec,
                                gmask=all_cls,
                                template_id=t_ood["id"],
                                group_class=g_key,
                            )
                        )
                    n_grp_added += 1
                    if sp not in ("train", "val") or n_grp_added >= 2:
                        break

    return chosen_mols, records


@torch.no_grad()
def encode_texts(
    unique_strings: list[str],
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    batch_size: int = 128,
):
    tok = AutoTokenizer.from_pretrained(model_name)
    lm = AutoModel.from_pretrained(model_name).eval()
    states = {}
    for i in range(0, len(unique_strings), batch_size):
        chunk = unique_strings[i : i + batch_size]
        enc = tok(chunk, padding=True, truncation=True, max_length=64, return_tensors="pt")
        out = lm(**enc).last_hidden_state
        for j, s in enumerate(chunk):
            length = int(enc["attention_mask"][j].sum().item())
            states[s] = out[j, :length].cpu()
    max_t = max(v.shape[0] for v in states.values())
    dim = int(lm.config.hidden_size)
    t_pad = torch.zeros(len(unique_strings), max_t, dim)
    t_mask = torch.zeros(len(unique_strings), max_t, dtype=torch.bool)
    sid = {}
    for k, s in enumerate(unique_strings):
        st = states[s]
        t_pad[k, : st.shape[0]] = st
        t_mask[k, : st.shape[0]] = True
        sid[s] = k
    return t_pad, t_mask, sid, dim


def pack_split(items: list[dict], sid: dict[str, int], global_mol_to_pool: dict[int, int]):
    return {
        "pool_mol": torch.tensor([global_mol_to_pool[it["old_mol"]] for it in items], dtype=torch.long),
        "uid": torch.tensor([sid[it["question"]] for it in items], dtype=torch.long),
        "task": torch.tensor([it["task"] for it in items], dtype=torch.long),
        "atoms": torch.tensor([it["atoms"] for it in items], dtype=torch.long),
        "group_mask": torch.tensor(np.stack([it["group_mask"] for it in items]), dtype=torch.float32),
        "target": torch.tensor(np.stack([it["target"] for it in items]), dtype=torch.float32),
        "questions": [it["question"] for it in items],
        "template_ids": [it["template_id"] for it in items],
    }


def per_item_metrics(pred: torch.Tensor, target: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    cos = torch.nn.functional.cosine_similarity(pred, target, dim=-1).cpu().numpy().astype(np.float64)
    mae = (pred - target).abs().mean(dim=-1).cpu().numpy().astype(np.float64)
    return cos, mae


def execute_rule_predictions(
    pt: torch.Tensor,
    pa: torch.Tensor,
    pgm: torch.Tensor,
    vm: torch.Tensor,
    pm: torch.Tensor,
    target: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    b_ar = torch.arange(len(pt))
    ia, ib = pa[:, 0].clamp(min=0), pa[:, 1].clamp(min=0)
    u = pm[b_ar, ib] - pm[b_ar, ia]
    u = u / (u.pow(2).sum(-1, keepdim=True) + 1e-8).sqrt()
    y_rule = torch.zeros_like(target)
    ok1 = (pt == 0) & (pa[:, 0] >= 0)
    ok2 = (pt == 1) & (pa[:, 0] >= 0) & (pa[:, 1] >= 0)
    ok3 = (pt == 2) & (pa[:, 0] >= 0) & (pa[:, 1] >= 0)
    ok4 = (pt == 3) & (pgm.sum(dim=-1) > 0)
    y_rule[ok1] = vm[b_ar[ok1], ia[ok1]]
    y_rule[ok2] = vm[b_ar[ok2], ia[ok2]] - vm[b_ar[ok2], ib[ok2]]
    f_a3 = vm[b_ar[ok3], ia[ok3]]
    u3 = u[ok3]
    y_rule[ok3] = (f_a3 * u3).sum(-1, keepdim=True) * u3
    if ok4.any():
        y_rule[ok4] = (vm[ok4] * pgm[ok4, :, None]).sum(dim=1)
    parse_rate = float((ok1 | ok2 | ok3 | ok4).float().mean().item())
    return y_rule, parse_rate


def compute_arm_loss(
    m_key: str,
    supervision_mode: str,
    y_unit: torch.Tensor,
    aux: dict,
    batch_target: torch.Tensor,
    batch_task: torch.Tensor,
    batch_atoms: torch.Tensor,
    batch_gmask: torch.Tensor,
    batch_amask: torch.Tensor,
    batch_fknown: torch.Tensor,
    batch_forces: torch.Tensor,
    rms_scale: float,
) -> torch.Tensor:
    y_raw = y_unit * rms_scale
    loss = (((y_raw - batch_target) / rms_scale) ** 2).mean()
    use_aux = supervision_mode == "matched" or (supervision_mode == "native" and m_key == "group_prog")
    if not use_aux:
        return loss

    ce = torch.nn.functional.cross_entropy
    is_ptr1 = (batch_task == 0) | (batch_task == 1) | (batch_task == 2)
    is_ptr2 = (batch_task == 1) | (batch_task == 2)
    is_grp = batch_task == 3

    if "task_logits" in aux:
        loss = loss + 0.5 * ce(aux["task_logits"], batch_task)
    ptr_logits = aux.get("ptr_logits", [])
    if len(ptr_logits) >= 1 and is_ptr1.any():
        loss = loss + 0.5 * ce(ptr_logits[0][is_ptr1], batch_atoms[is_ptr1, 0])
    if len(ptr_logits) >= 2 and is_ptr2.any():
        loss = loss + 0.5 * ce(ptr_logits[1][is_ptr2], batch_atoms[is_ptr2, 1])
    if "group_logits" in aux and is_grp.any():
        gm_gt = batch_gmask[is_grp]
        am_sub = batch_amask[is_grp]
        bce = torch.nn.functional.binary_cross_entropy_with_logits(
            aux["group_logits"][is_grp], gm_gt, reduction="none"
        )
        loss = loss + 0.5 * (bce * am_sub).sum() / am_sub.sum().clamp(min=1)
    if "per_atom_V" in aux and batch_fknown.any():
        v_cur = aux["per_atom_V"] * rms_scale
        loss = loss + 0.5 * (((v_cur[batch_fknown] - batch_forces[batch_fknown]) / rms_scale) ** 2).mean()
    return loss


def effective_loss_key(arm_name: str, sup_mode: str) -> str:
    if arm_name in ("rule_exec", "rule_exec+syn"):
        return "rule_force_head"
    if sup_mode == "output_only":
        return "output_only"
    if sup_mode == "native":
        return "aux_all" if arm_name == "group_prog" else "output_only"
    return "aux_all"


def train_single_data_seed(
    dseed: int,
    model_seeds: list[int],
    modes_to_run: list[str],
    epochs: int,
    threads: int,
    bundle: dict,
) -> tuple[dict, dict | None, dict | None]:
    if threads and threads > 0:
        torch.set_num_threads(threads)

    irreps_out = o3.Irreps(bundle["irreps_str"])
    text_dim = int(bundle["text_dim"])
    INV_pool = bundle["INV_pool"]
    X1OT_pool = bundle["X1OT_pool"]
    dummy_x = torch.empty((len(INV_pool), N_MAX, 0), dtype=torch.float32)
    pos_pool = bundle["pos_pool"]
    mask_pool = bundle["mask_pool"]
    forces_pool = bundle["forces_pool"]
    force_known_pool = bundle["force_known_pool"]
    t_pad = bundle["t_pad"]
    t_mask = bundle["t_mask"]
    splits = bundle["splits"]
    rp_orig = bundle["rp_orig"]
    rp_syn = bundle["rp_syn"]

    local_cache: dict[tuple[str, str, int, int], dict[str, dict]] = {}
    last_gp_sd = None
    last_bc_sd = None

    train_sp = splits["train"]
    val_sp = splits["val"]
    rms_scale = train_sp["target"].pow(2).mean().sqrt().item()
    train_mols = torch.unique(train_sp["pool_mol"])

    for mseed in model_seeds:
        rng_seed = 1000 * dseed + mseed
        torch.manual_seed(rng_seed)
        np.random.seed(rng_seed)

        force_head = o3.Linear(irreps_out, "1x1o")
        fh_info = find_1o_instruction(force_head)
        assert fh_info is not None
        fh_sl, _fh_sh, fh_pw = fh_info
        opt_f = torch.optim.AdamW(force_head.parameters(), lr=3e-3, weight_decay=1e-5)
        for _ in range(120):
            perm_m = train_mols[torch.randperm(len(train_mols))]
            for s_m in range(0, len(perm_m), 64):
                mb = perm_m[s_m : s_m + 64]
                v_pred = (X1OT_pool[mb] @ (force_head.weight[fh_sl].reshape(-1) * fh_pw)) * rms_scale
                kn = force_known_pool[mb]
                if kn.any():
                    loss_f = (((v_pred[kn] - forces_pool[mb][kn]) / rms_scale) ** 2).mean()
                    opt_f.zero_grad()
                    loss_f.backward()
                    opt_f.step()
        force_head.eval()
        with torch.no_grad():
            V_all = ((X1OT_pool @ (force_head.weight[fh_sl].reshape(-1) * fh_pw)) * rms_scale) * mask_pool[..., None]
            for r_arm, parsed_dict in (("rule_exec", rp_orig), ("rule_exec+syn", rp_syn)):
                split_out = {}
                for name in EVAL_NAMES:
                    sp = splits[name]
                    pt, pa, pgm = parsed_dict[name]
                    p_idx = sp["pool_mol"]
                    y_rule, pr = execute_rule_predictions(pt, pa, pgm, V_all[p_idx], pos_pool[p_idx], sp["target"])
                    item_cos, item_mae = per_item_metrics(y_rule, sp["target"])
                    split_out[name] = {
                        "data_seed": dseed,
                        "model_seed": mseed,
                        "cos_mean": float(item_cos.mean()),
                        "mae_mean": float(item_mae.mean()),
                        "item_cos": item_cos,
                        "item_mae": item_mae,
                        "parse_rate": pr,
                    }
                local_cache[(r_arm, "rule_force_head", dseed, mseed)] = split_out

    arm_builders = [
        ("optA_cont", lambda: FrozenOptA(text_dim, irreps_out)),
        ("optBC_cont", lambda: FrozenOptBCLite(text_dim, irreps_out)),
        ("group_prog", lambda: FrozenGroupProg(text_dim, irreps_out)),
    ]
    n_tr = len(train_sp["pool_mol"])
    bs = 64
    vm_i, vu_i = val_sp["pool_mol"], val_sp["uid"]
    val_max_t = int(t_mask[vu_i].sum(dim=1).max().item())

    for sup_mode in modes_to_run:
        for mseed in model_seeds:
            for m_key, builder in arm_builders:
                eff_key = effective_loss_key(m_key, sup_mode)
                cache_id = (m_key, eff_key, dseed, mseed)
                if cache_id in local_cache:
                    continue

                rng_seed = 1000 * dseed + mseed
                torch.manual_seed(rng_seed)
                np.random.seed(rng_seed)
                model = builder()
                opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
                best_val = float("inf")
                best_sd = None

                for ep in range(epochs):
                    model.train()
                    perm = torch.randperm(n_tr)
                    for s in range(0, n_tr, bs):
                        idx = perm[s : s + bs]
                        m_i = train_sp["pool_mol"][idx]
                        u_i = train_sp["uid"][idx]
                        tm_b = t_mask[u_i]
                        max_tb = int(tm_b.sum(dim=1).max().item())
                        y_unit, aux = model(
                            dummy_x[m_i],
                            pos_pool[m_i],
                            mask_pool[m_i],
                            t_pad[u_i, :max_tb],
                            tm_b[:, :max_tb],
                            return_aux=True,
                            inv_x=INV_pool[m_i],
                            x_1o_t=X1OT_pool[m_i],
                        )
                        loss = compute_arm_loss(
                            m_key=m_key,
                            supervision_mode=sup_mode,
                            y_unit=y_unit,
                            aux=aux,
                            batch_target=train_sp["target"][idx],
                            batch_task=train_sp["task"][idx],
                            batch_atoms=train_sp["atoms"][idx],
                            batch_gmask=train_sp["group_mask"][idx],
                            batch_amask=mask_pool[m_i],
                            batch_fknown=force_known_pool[m_i],
                            batch_forces=forces_pool[m_i],
                            rms_scale=rms_scale,
                        )
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                        opt.step()

                    if ep % 3 == 2 or ep >= epochs - 5:
                        model.eval()
                        with torch.no_grad():
                            vy = (
                                model(
                                    dummy_x[vm_i],
                                    pos_pool[vm_i],
                                    mask_pool[vm_i],
                                    t_pad[vu_i, :val_max_t],
                                    t_mask[vu_i, :val_max_t],
                                    inv_x=INV_pool[vm_i],
                                    x_1o_t=X1OT_pool[vm_i],
                                )
                                * rms_scale
                            )
                            v_mae = (vy - val_sp["target"]).abs().mean().item()
                            if v_mae < best_val:
                                best_val = v_mae
                                best_sd = {k: v.clone() for k, v in model.state_dict().items()}

                assert best_sd is not None
                model.load_state_dict(best_sd)
                model.eval()
                if m_key == "group_prog" and eff_key == "aux_all":
                    last_gp_sd = {k: v.clone() for k, v in model.inner.state_dict().items()}
                if m_key == "optBC_cont" and eff_key == "aux_all":
                    last_bc_sd = {k: v.clone() for k, v in model.state_dict().items()}

                split_out = {}
                with torch.no_grad():
                    for name in EVAL_NAMES:
                        sp = splits[name]
                        em_i, eu_i = sp["pool_mol"], sp["uid"]
                        em_max_t = int(t_mask[eu_i].sum(dim=1).max().item())
                        ey = (
                            model(
                                dummy_x[em_i],
                                pos_pool[em_i],
                                mask_pool[em_i],
                                t_pad[eu_i, :em_max_t],
                                t_mask[eu_i, :em_max_t],
                                inv_x=INV_pool[em_i],
                                x_1o_t=X1OT_pool[em_i],
                            )
                            * rms_scale
                        )
                        item_cos, item_mae = per_item_metrics(ey, sp["target"])
                        split_out[name] = {
                            "data_seed": dseed,
                            "model_seed": mseed,
                            "cos_mean": float(item_cos.mean()),
                            "mae_mean": float(item_mae.mean()),
                            "item_cos": item_cos,
                            "item_mae": item_mae,
                        }
                local_cache[cache_id] = split_out
            print(f"Finished mode={sup_mode} data_seed={dseed} model_seed={mseed}", flush=True)

    return local_cache, last_gp_sd, last_bc_sd


def _worker_entry(args_tuple):
    cache_path_str, dseed, model_seeds, modes_to_run, epochs, threads = args_tuple
    shared = torch.load(cache_path_str, map_location="cpu", weights_only=False)
    bundle = {
        "irreps_str": shared["irreps_str"],
        "text_dim": shared["text_dim"],
        "INV_pool": shared["INV_pool"],
        "X1OT_pool": shared["X1OT_pool"],
        "pos_pool": shared["pos_pool"],
        "mask_pool": shared["mask_pool"],
        "forces_pool": shared["forces_pool"],
        "force_known_pool": shared["force_known_pool"],
        "t_pad": shared["t_pad"],
        "t_mask": shared["t_mask"],
        "splits": shared["packed_by_dseed"][dseed],
        "rp_orig": shared["rule_parsed_by_dseed"][dseed],
        "rp_syn": shared["rule_syn_parsed_by_dseed"][dseed],
    }
    return train_single_data_seed(dseed, model_seeds, modes_to_run, epochs, threads, bundle)


def bootstrap_ci_over_items(
    item_arrays_by_dseed: list[np.ndarray],
    n_boot: int = 2000,
    seed: int = 0,
) -> list[float]:
    per_d_item_means = [
        arr.mean(axis=0) if arr.ndim == 2 else np.asarray(arr, dtype=np.float64)
        for arr in item_arrays_by_dseed
        if len(arr) > 0
    ]
    if not per_d_item_means:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    boot_means = np.zeros(n_boot, dtype=np.float64)
    for arr_d in per_d_item_means:
        n_i = len(arr_d)
        idx = rng.integers(0, n_i, size=(n_boot, n_i))
        boot_means += arr_d[idx].mean(axis=1)
    boot_means /= len(per_d_item_means)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return [float(lo), float(hi)]


def summarize_arm_split(run_records: list[dict], dseeds_order: list[int], boot_replicates: int = 2000) -> dict:
    cos_runs = [r["cos_mean"] for r in run_records]
    mae_runs = [r["mae_mean"] for r in run_records]
    cos_by_d, mae_by_d = [], []
    n_items_total = 0
    for ds in dseeds_order:
        ds_recs = [r for r in run_records if r["data_seed"] == ds]
        if ds_recs:
            cos_stack = np.stack([r["item_cos"] for r in ds_recs], axis=0)
            mae_stack = np.stack([r["item_mae"] for r in ds_recs], axis=0)
            cos_by_d.append(cos_stack)
            mae_by_d.append(mae_stack)
            n_items_total += int(cos_stack.shape[1])

    cos_ci = bootstrap_ci_over_items(cos_by_d, n_boot=boot_replicates, seed=0)
    mae_ci = bootstrap_ci_over_items(mae_by_d, n_boot=boot_replicates, seed=1)
    entry = {
        "cosine_mean": round(float(np.mean(cos_runs)), 4),
        "cosine_std": round(float(np.std(cos_runs)), 4),
        "cosine_ci95": [round(cos_ci[0], 4), round(cos_ci[1], 4)],
        "mae_mean": round(float(np.mean(mae_runs)), 5),
        "mae_std": round(float(np.std(mae_runs)), 5),
        "mae_ci95": [round(mae_ci[0], 5), round(mae_ci[1], 5)],
        "n_runs": len(run_records),
        "n_items_across_data_seeds": n_items_total,
    }
    if "parse_rate" in run_records[0]:
        prs = [r["parse_rate"] for r in run_records]
        entry["parse_rate"] = round(float(np.mean(prs)), 4)
        entry["parse_rate_std"] = round(float(np.std(prs)), 4)
    return entry


def compute_group_stats_for_seed(
    chosen_mols: list[int],
    raw_splits: dict[str, list[dict]],
    labels: list[dict],
) -> dict:
    """Compute unique strings, mask-size histogram, class counts, and NaN-force drop counts for one data seed."""
    class_names = [cls_name for cls_name, _, _ in GROUP_DEFS]
    splits_out = {}
    for sp_name in ("train", "val", "group_ood"):
        grp_items = [it for it in raw_splits.get(sp_name, []) if it["task_name"] == "group"]
        uniq_q = sorted({it["question"] for it in grp_items})
        ms_hist = Counter(int(round(float(np.sum(it["group_mask"])))) for it in grp_items)
        cls_cnt = Counter(str(it.get("group_class") or "unknown") for it in grp_items)
        splits_out[sp_name] = {
            "n_items": len(grp_items),
            "n_unique_strings": len(uniq_q),
            "unique_strings": uniq_q,
            "mask_size_histogram": {str(k): int(ms_hist[k]) for k in sorted(ms_hist)},
            "class_counts": {c: int(cls_cnt.get(c, 0)) for c in class_names},
        }

    nan_drop_by_class = {}
    for cls_name, pred_fn, _ in GROUP_DEFS:
        n_ge2 = 0
        n_all_finite = 0
        for old_m in chosen_mols:
            lab = labels[old_m]
            z_m = [int(z) for z in lab["numbers"]]
            f_m = np.asarray(lab["forces"], dtype=np.float64)
            cls_idx = [i for i, z in enumerate(z_m) if pred_fn(z)]
            if len(cls_idx) >= 2:
                n_ge2 += 1
                if all(np.isfinite(f_m[i]).all() for i in cls_idx):
                    n_all_finite += 1
        nan_drop_by_class[cls_name] = {
            "chosen_molecules_with_ge2_atoms": n_ge2,
            "all_class_forces_finite": n_all_finite,
            "dropped_for_missing_nan_forces": n_ge2 - n_all_finite,
        }

    return {
        "splits": splits_out,
        "candidate_molecules_by_class": nan_drop_by_class,
    }


def compute_group_stats(
    datasets_by_dseed: dict[int, tuple[list[int], dict[str, list[dict]]]],
    labels: list[dict],
    *,
    min_group_class_count: int = 0,
) -> dict:
    """Aggregate `group_stats` across data seeds and fail loudly if any class count falls below threshold."""
    by_seed = {}
    dseeds_sorted = sorted(datasets_by_dseed)
    for ds in dseeds_sorted:
        chosen_mols, raw_splits = datasets_by_dseed[ds]
        st = compute_group_stats_for_seed(chosen_mols, raw_splits, labels)
        by_seed[str(ds)] = st
        if min_group_class_count > 0:
            for sp_check in ("train", "group_ood"):
                for cls_name, cnt in st["splits"][sp_check]["class_counts"].items():
                    if cnt < min_group_class_count:
                        raise ValueError(
                            f"Group class count violation on data_seed={ds} split={sp_check!r}: "
                            f"class {cls_name!r} has {cnt} items (< min_group_class_count={min_group_class_count})."
                        )

    primary = by_seed[str(dseeds_sorted[0])]
    pooled_group_ood_strings = sorted(
        {q for ds in dseeds_sorted for q in by_seed[str(ds)]["splits"]["group_ood"]["unique_strings"]}
    )
    pooled_hist: Counter[str] = Counter()
    pooled_cls: Counter[str] = Counter()
    for ds in dseeds_sorted:
        g_sp = by_seed[str(ds)]["splits"]["group_ood"]
        for k, v in g_sp["mask_size_histogram"].items():
            pooled_hist[k] += int(v)
        for k, v in g_sp["class_counts"].items():
            pooled_cls[k] += int(v)

    return {
        "min_group_class_count_enforced": int(min_group_class_count),
        "note": (
            "Official TensorQA-v0.1.0 stores forces only on asked target atoms (57,211 of 356,749 atoms = 16.0%); "
            "requiring all atoms of an element class to have finite forces filters out almost all multi-carbon "
            "molecules and restricts group_ood to 2-3 atom N/O/F sums (plus 2 carbon pairs per seed)."
        ),
        "splits": primary["splits"],
        "candidate_molecules_by_class": primary["candidate_molecules_by_class"],
        "pooled_group_ood_across_data_seeds": {
            "n_data_seeds": len(dseeds_sorted),
            "n_items_total": sum(by_seed[str(ds)]["splits"]["group_ood"]["n_items"] for ds in dseeds_sorted),
            "n_unique_strings_union": len(pooled_group_ood_strings),
            "mask_size_histogram_total": dict(pooled_hist),
            "class_counts_total": dict(pooled_cls),
        },
        "by_data_seed": by_seed,
    }


def compute_zero_vector_by_split(
    datasets_by_dseed: dict[int, tuple[list[int], dict[str, list[dict]]]],
    dseeds_order: list[int],
    boot_replicates: int = 2000,
) -> dict[str, dict]:
    """Compute exact `zero_vector` baseline MAE (hartree/bohr) and undefined cosine per evaluation split."""
    out: dict[str, dict] = {}
    for sp_name in EVAL_NAMES:
        mae_runs: list[float] = []
        item_mae_by_d: list[np.ndarray] = []
        n_total = 0
        for ds in dseeds_order:
            items = datasets_by_dseed[ds][1][sp_name]
            targets = np.stack([it["target"] for it in items], axis=0).astype(np.float64)
            zm = zero_vector_metrics(targets)
            mae_runs.append(float(zm["mae"]))
            per_item_mae = np.abs(targets).mean(axis=-1)
            item_mae_by_d.append(per_item_mae)
            n_total += int(zm["n"])
        mae_ci = bootstrap_ci_over_items(item_mae_by_d, n_boot=boot_replicates, seed=1)
        out[sp_name] = {
            "cosine_mean": None,
            "cosine_std": None,
            "cosine_ci95": None,
            "cosine_status": "undefined",
            "mae_mean": round(float(np.mean(mae_runs)), 5),
            "mae_std": round(float(np.std(mae_runs)), 5),
            "mae_ci95": [round(mae_ci[0], 5), round(mae_ci[1], 5)],
            "n_runs": len(dseeds_order),
            "n_items_across_data_seeds": n_total,
        }
    return out


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--v0-ckpt", default="checkpoints/v0/ylm_matscibert_s0.pt")
    ap.add_argument("--ood-templates", default=str(DEFAULT_OOD_TEMPLATES_PATH))
    ap.add_argument(
        "--supervision",
        choices=["native", "matched", "output_only", "all"],
        default="all",
        help="Supervision regime across learned arms ('all' runs matched, native, and output_only)",
    )
    ap.add_argument("--data-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="Model initialization/training seeds")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--threads", type=int, default=2, help="CPU threads per worker")
    ap.add_argument("--workers", type=int, default=3, help="Parallel worker processes across data seeds")
    ap.add_argument("--bootstrap-samples", type=int, default=2000)
    ap.add_argument(
        "--min-group-class-count",
        type=int,
        default=1,
        help="Minimum required item count for every element class in train and group_ood (fails loudly if violated)",
    )
    ap.add_argument(
        "--recompute-metadata-only",
        action="store_true",
        help=" deterministically recompute group_stats and zero_vector baseline and merge into --out JSON",
    )
    ap.add_argument("--out", default="results/interface_generalization/results.json")
    args = ap.parse_args(argv)

    ood_spec, ood_sha256 = load_ood_templates(args.ood_templates)
    modes_to_run = list(SUPERVISION_MODES) if args.supervision == "all" else [args.supervision]

    labels = pickle.load(open(args.labels, "rb"))
    v0_qs = json.load(open(args.questions, encoding="utf-8"))

    datasets_by_dseed = {}
    union_old_mols: set[int] = set()
    union_questions: set[str] = set()
    for dseed in args.data_seeds:
        chosen_mols, raw_splits = build_dataset(labels, v0_qs, ood_spec, seed=dseed)
        datasets_by_dseed[dseed] = (chosen_mols, raw_splits)
        union_old_mols.update(chosen_mols)
        for items in raw_splits.values():
            for it in items:
                union_questions.add(it["question"])
        print(f"data_seed={dseed} split counts:", {k: len(v) for k, v in raw_splits.items()}, flush=True)

    group_stats = compute_group_stats(
        datasets_by_dseed,
        labels,
        min_group_class_count=args.min_group_class_count,
    )
    zero_vector_block = compute_zero_vector_by_split(
        datasets_by_dseed,
        args.data_seeds,
        boot_replicates=args.bootstrap_samples,
    )

    if args.recompute_metadata_only:
        out_p = Path(args.out)
        if not out_p.exists():
            raise FileNotFoundError(f"--recompute-metadata-only requires existing {out_p}")
        existing = json.loads(out_p.read_text(encoding="utf-8"))
        computed_counts = {
            str(ds): {k: len(datasets_by_dseed[ds][1][k]) for k in datasets_by_dseed[ds][1]}
            for ds in args.data_seeds
        }
        if existing.get("split_counts_by_data_seed") != computed_counts:
            raise ValueError(
                f"Split count mismatch vs {out_p}: expected {existing.get('split_counts_by_data_seed')}, "
                f"got {computed_counts}"
            )
        existing["group_stats"] = group_stats
        existing["zero_vector"] = zero_vector_block
        for mode_k in SUPERVISION_MODES:
            if mode_k in existing and isinstance(existing[mode_k], dict):
                existing[mode_k]["zero_vector"] = zero_vector_block
        out_p.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
        print(f"Updated group_stats and zero_vector in {out_p}", flush=True)
        return existing

    sorted_old_mols = sorted(union_old_mols)
    global_mol_to_pool = {old_m: idx for idx, old_m in enumerate(sorted_old_mols)}

    ck = torch.load(args.v0_ckpt, map_location="cpu", weights_only=False)
    enc = Encoder()
    enc.load_state_dict({k[len("encoder.") :]: v for k, v in ck["state_dict"].items() if k.startswith("encoder.")})
    enc.eval()

    M_pool = len(sorted_old_mols)
    Z_pool = torch.zeros(M_pool, N_MAX, dtype=torch.long)
    pos_pool = torch.zeros(M_pool, N_MAX, 3)
    mask_pool = torch.zeros(M_pool, N_MAX, dtype=torch.bool)
    forces_pool = torch.zeros(M_pool, N_MAX, 3)
    force_known_pool = torch.zeros(M_pool, N_MAX, dtype=torch.bool)
    rd_mols_pool = []
    for p_idx, old_m in enumerate(sorted_old_mols):
        lab = labels[old_m]
        n = len(lab["numbers"])
        Z_pool[p_idx, :n] = torch.tensor(lab["numbers"], dtype=torch.long)
        pos_pool[p_idx, :n] = torch.tensor(lab["pos"], dtype=torch.float32)
        mask_pool[p_idx, :n] = True
        f_arr = np.asarray(lab["forces"], dtype=np.float32)
        fin = np.isfinite(f_arr).all(axis=-1)
        force_known_pool[p_idx, :n] = torch.from_numpy(fin)
        f_clean = np.where(fin[:, None], f_arr, 0.0)
        forces_pool[p_idx, :n] = torch.from_numpy(f_clean)
        rd_mols_pool.append(connectivity_mol(lab["numbers"], lab["pos"]))

    print(f"Pre-extracting frozen QM9 Encoder features for {M_pool} unique molecules...", flush=True)
    with torch.no_grad():
        X_feat = []
        for s in range(0, M_pool, 128):
            X_feat.append(enc(Z_pool[s : s + 128], pos_pool[s : s + 128], mask_pool[s : s + 128]))
        X_pool = torch.cat(X_feat, dim=0)
        INV_pool = invariants(X_pool, enc.irreps_out)
        X1OT_pool = extract_1o_transposed(X_pool, enc.irreps_out)

    all_q = sorted(union_questions)
    print(f"Encoding {len(all_q)} unique questions with MiniLM...", flush=True)
    t_pad, t_mask, sid, text_dim = encode_texts(all_q)

    packed_by_dseed = {}
    rule_parsed_by_dseed = {}
    rule_syn_parsed_by_dseed = {}
    for dseed in args.data_seeds:
        _, raw_splits = datasets_by_dseed[dseed]
        splits = {k: pack_split(v, sid, global_mol_to_pool) for k, v in raw_splits.items()}
        packed_by_dseed[dseed] = splits

        rp_orig, rp_syn = {}, {}
        for name in EVAL_NAMES:
            sp = splits[name]
            pt0, pa0, pgm0 = [], [], []
            pt1, pa1, pgm1 = [], [], []
            for q_str, p_idx in zip(sp["questions"], sp["pool_mol"].tolist()):
                mol_rd = rd_mols_pool[p_idx]
                t_res, a_res, b_res = resolve_program(q_str, mol_rd)
                t_id = {"force": 0, "diff": 1, "proj": 2}.get(t_res, -1)
                pt0.append(t_id)
                pa0.append([a_res, b_res])
                pgm0.append(np.zeros(N_MAX, dtype=np.float32))

                ts_id, as_pair, gm_syn = resolve_program_with_synonyms(q_str, mol_rd, ood_spec["synonym_lexicon"])
                pt1.append(ts_id)
                pa1.append(as_pair)
                pgm1.append(gm_syn)
            rp_orig[name] = (
                torch.tensor(pt0, dtype=torch.long),
                torch.tensor(pa0, dtype=torch.long),
                torch.tensor(np.stack(pgm0), dtype=torch.float32),
            )
            rp_syn[name] = (
                torch.tensor(pt1, dtype=torch.long),
                torch.tensor(pa1, dtype=torch.long),
                torch.tensor(np.stack(pgm1), dtype=torch.float32),
            )
        rule_parsed_by_dseed[dseed] = rp_orig
        rule_syn_parsed_by_dseed[dseed] = rp_syn

    run_cache: dict[tuple[str, str, int, int], dict[str, dict]] = {}
    last_group_prog_sd = None
    last_optbc_sd = None

    n_workers = min(max(1, args.workers), len(args.data_seeds))
    if n_workers > 1:
        fd, tmp_cache = tempfile.mkstemp(suffix="_ig_shared.pt")
        os.close(fd)
        try:
            torch.save(
                {
                    "irreps_str": str(enc.irreps_out),
                    "text_dim": text_dim,
                    "INV_pool": INV_pool,
                    "X1OT_pool": X1OT_pool,
                    "pos_pool": pos_pool,
                    "mask_pool": mask_pool,
                    "forces_pool": forces_pool,
                    "force_known_pool": force_known_pool,
                    "t_pad": t_pad,
                    "t_mask": t_mask,
                    "packed_by_dseed": packed_by_dseed,
                    "rule_parsed_by_dseed": rule_parsed_by_dseed,
                    "rule_syn_parsed_by_dseed": rule_syn_parsed_by_dseed,
                },
                tmp_cache,
            )
            tasks = [
                (tmp_cache, ds, args.seeds, modes_to_run, args.epochs, args.threads) for ds in args.data_seeds
            ]
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                for ds_cache, gp_sd, bc_sd in pool.map(_worker_entry, tasks):
                    run_cache.update(ds_cache)
                    if gp_sd is not None:
                        last_group_prog_sd = gp_sd
                    if bc_sd is not None:
                        last_optbc_sd = bc_sd
        finally:
            if os.path.exists(tmp_cache):
                os.unlink(tmp_cache)
    else:
        for ds in args.data_seeds:
            ds_cache, gp_sd, bc_sd = train_single_data_seed(
                ds,
                args.seeds,
                modes_to_run,
                args.epochs,
                args.threads,
                {
                    "irreps_str": str(enc.irreps_out),
                    "text_dim": text_dim,
                    "INV_pool": INV_pool,
                    "X1OT_pool": X1OT_pool,
                    "pos_pool": pos_pool,
                    "mask_pool": mask_pool,
                    "forces_pool": forces_pool,
                    "force_known_pool": force_known_pool,
                    "t_pad": t_pad,
                    "t_mask": t_mask,
                    "splits": packed_by_dseed[ds],
                    "rp_orig": rule_parsed_by_dseed[ds],
                    "rp_syn": rule_syn_parsed_by_dseed[ds],
                },
            )
            run_cache.update(ds_cache)
            if gp_sd is not None:
                last_group_prog_sd = gp_sd
            if bc_sd is not None:
                last_optbc_sd = bc_sd

    # Verify full end-to-end O(3) rotation + reflection equivariance of GroupProgModel and FrozenOptBCLite + Encoder
    from src.prog import GroupProgModel

    full_gp = GroupProgModel(text_dim=text_dim, d=128, key=64, encoder=enc).eval()
    if last_group_prog_sd is not None:
        full_gp.load_state_dict(last_group_prog_sd, strict=False)
    optbc_probe = FrozenOptBCLite(text_dim, enc.irreps_out).eval()
    if last_optbc_sd is not None:
        optbc_probe.load_state_dict(last_optbc_sd)

    sp0 = packed_by_dseed[args.data_seeds[0]]["group_ood"]
    sub_idx = torch.arange(min(32, len(sp0["pool_mol"])))
    m0, u0 = sp0["pool_mol"][sub_idx], sp0["uid"][sub_idx]
    rot_errs, ref_errs, bc_o3_errs = [], [], []
    with torch.no_grad():
        y_ref, _ = full_gp(Z_pool[m0], pos_pool[m0], mask_pool[m0], t_pad[u0], t_mask[u0])
        x0 = enc(Z_pool[m0], pos_pool[m0], mask_pool[m0])
        y_bc0 = optbc_probe(x0, pos_pool[m0], mask_pool[m0], t_pad[u0], t_mask[u0])
        with torch.random.fork_rng():
            torch.manual_seed(0)
            for _ in range(4):
                R = o3.rand_matrix()
                yr, _ = full_gp(Z_pool[m0], pos_pool[m0] @ R.T, mask_pool[m0], t_pad[u0], t_mask[u0])
                rot_errs.extend(((yr - y_ref @ R.T).norm(dim=-1) / y_ref.norm(dim=-1).clamp(min=1e-8)).tolist())
                Rm = -R
                ym, _ = full_gp(Z_pool[m0], pos_pool[m0] @ Rm.T, mask_pool[m0], t_pad[u0], t_mask[u0])
                ref_errs.extend(((ym - y_ref @ Rm.T).norm(dim=-1) / y_ref.norm(dim=-1).clamp(min=1e-8)).tolist())
                xm = enc(Z_pool[m0], pos_pool[m0] @ Rm.T, mask_pool[m0])
                y_bcm = optbc_probe(xm, pos_pool[m0] @ Rm.T, mask_pool[m0], t_pad[u0], t_mask[u0])
                bc_o3_errs.extend(((y_bcm - y_bc0 @ Rm.T).norm(dim=-1) / y_bc0.norm(dim=-1).clamp(min=1e-8)).tolist())

    all_arms = ["rule_exec", "rule_exec+syn", "optA_cont", "optBC_cont", "group_prog"]
    tmpl_lookup = {
        entry["id"]: {"task": task_k, "template": entry["template"]}
        for task_k, entries in ood_spec["templates"].items()
        for entry in entries
    }

    mode_blocks = {}
    for sup_mode in modes_to_run:
        interfaces_block = {}
        for arm_name in all_arms:
            eff_key = effective_loss_key(arm_name, sup_mode)
            interfaces_block[arm_name] = {}
            for name in EVAL_NAMES:
                runs = [
                    run_cache[(arm_name, eff_key, ds, ms)][name]
                    for ds in args.data_seeds
                    for ms in args.seeds
                ]
                interfaces_block[arm_name][name] = summarize_arm_split(
                    runs, args.data_seeds, boot_replicates=args.bootstrap_samples
                )

        per_tmpl_out = {}
        for tid in sorted(tmpl_lookup):
            meta_t = tmpl_lookup[tid]
            sp_for_tid = (
                "ood_synonym_single"
                if meta_t["task"] == "force"
                else ("group_ood" if meta_t["task"] == "group" else "ood_synonym_comp")
            )
            n_instances = 0
            for ds in args.data_seeds:
                tids_ds = packed_by_dseed[ds][sp_for_tid]["template_ids"]
                n_instances += sum(1 for x in tids_ds if x == tid)
            arm_scores = {}
            for arm_name in all_arms:
                eff_key = effective_loss_key(arm_name, sup_mode)
                cos_by_d = []
                for ds in args.data_seeds:
                    tids_ds = packed_by_dseed[ds][sp_for_tid]["template_ids"]
                    mask_t = np.array([x == tid for x in tids_ds], dtype=bool)
                    if mask_t.any():
                        stack_t = np.stack(
                            [run_cache[(arm_name, eff_key, ds, ms)][sp_for_tid]["item_cos"][mask_t] for ms in args.seeds],
                            axis=0,
                        )
                        cos_by_d.append(stack_t)
                if cos_by_d:
                    pooled_item_means = np.concatenate([arr.mean(axis=0) for arr in cos_by_d])
                    ci_t = bootstrap_ci_over_items(cos_by_d, n_boot=min(1000, args.bootstrap_samples), seed=0)
                    arm_scores[arm_name] = {
                        "cosine_mean": round(float(pooled_item_means.mean()), 4),
                        "cosine_ci95": [round(ci_t[0], 4), round(ci_t[1], 4)],
                    }
                else:
                    arm_scores[arm_name] = {"cosine_mean": None, "cosine_ci95": None}
            per_tmpl_out[tid] = {
                "task": meta_t["task"],
                "split": sp_for_tid,
                "template": meta_t["template"],
                "n_items_across_data_seeds": n_instances,
                "arms": arm_scores,
            }

        mode_blocks[sup_mode] = {
            "supervision_mode": sup_mode,
            "supervision_by_arm": supervision_by_arm(sup_mode),
            "interfaces": interfaces_block,
            "zero_vector": zero_vector_block,
            "per_template_ood": per_tmpl_out,
        }

    headline_mode = "matched" if "matched" in mode_blocks else modes_to_run[0]
    out_p = Path(args.out)
    existing = {}
    if out_p.exists() and args.supervision != "all":
        try:
            existing = json.loads(out_p.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    ood_rel_path = Path(args.ood_templates).resolve()
    try:
        ood_path_str = ood_rel_path.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        ood_path_str = ood_rel_path.as_posix()

    summary = {
        "status": "MEASURED",
        "dataset": "Official TensorQA-v0.1.0 QM9 GFN2-xTB release (molecule-disjoint splits)",
        "encoder_backbone": args.v0_ckpt,
        "text_encoder": "sentence-transformers/all-MiniLM-L6-v2",
        "ood_templates_file": ood_path_str,
        "ood_templates_sha256": ood_sha256,
        "ood_templates_per_task": {k: len(v) for k, v in ood_spec["templates"].items()},
        "data_seeds": args.data_seeds,
        "model_seeds": args.seeds,
        "seeds": [f"d{ds}_m{ms}" for ds in args.data_seeds for ms in args.seeds],
        "bootstrap_samples": args.bootstrap_samples,
        "headline_supervision": headline_mode,
        "split_counts_by_data_seed": {
            str(ds): {k: len(datasets_by_dseed[ds][1][k]) for k in datasets_by_dseed[ds][1]}
            for ds in args.data_seeds
        },
        "split_counts": {
            k: len(datasets_by_dseed[args.data_seeds[0]][1][k]) for k in datasets_by_dseed[args.data_seeds[0]][1]
        },
        "group_stats": group_stats,
        "zero_vector": zero_vector_block,
        "group_prog_o3_equivariance": {
            "mean_rotation_rel_err": float(np.mean(rot_errs)),
            "mean_reflection_rel_err": float(np.mean(ref_errs)),
        },
        "optBC_cont_o3_equivariance": {
            "mean_improper_o3_rel_err": float(np.mean(bc_o3_errs)),
        },
    }
    for prev_mode in SUPERVISION_MODES:
        if prev_mode in mode_blocks:
            summary[prev_mode] = mode_blocks[prev_mode]
        elif prev_mode in existing:
            summary[prev_mode] = existing[prev_mode]

    active_headline = "matched" if "matched" in summary else headline_mode
    summary["headline_supervision"] = active_headline
    summary["supervision_by_arm"] = summary[active_headline]["supervision_by_arm"]
    summary["interfaces"] = summary[active_headline]["interfaces"]
    summary["per_template_ood"] = summary[active_headline]["per_template_ood"]

    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_p} (headline={active_headline}, modes={list(mode_blocks)})", flush=True)
    return summary


if __name__ == "__main__":
    main()
