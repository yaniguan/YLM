"""Irreps-to-Text cross-attention, Options A/B/C (docs/notes/03_technical_design.md).

Text tokens ask, atoms answer.
  query   = from text hidden state h_t          (invariant)
  key     = from atom invariants                (invariant: scalars + norm of every l>=1 channel)
  value   = o3.Linear(atom irreps)              (equivariant)
  weight  = softmax over atoms of query . key   (invariant)
  out_t   = gate_attn(h_t) * sum_i weight_ti value_i  +  gate_sum(h_t) * sum_i value_i

The second term lets the text ask for a whole-molecule sum (needed for the dipole).
Gates are invariant numbers per channel, so out_t is equivariant.
B adds text-gated global/atom same-irrep contractions to scores.
C applies a per-token text-weighted CG self product to A's output.
"""
import math

import torch
import torch.nn as nn
from e3nn import o3


def channel_index(irreps):
    """For every position in the feature vector, which channel (irrep copy) it belongs to."""
    idx = []
    c = 0
    for mul, ir in irreps:
        for _ in range(mul):
            idx += [c] * ir.dim
            c += 1
    return torch.tensor(idx, dtype=torch.long)


def invariants(x, irreps, legacy_odd_scalars=False):
    """Parity-even keys; legacy_odd_scalars reproduces the SO(3)-only ablation.

    Even scalars unchanged, odd scalars absolute, higher-l channel lengths.
    (..., dim) -> (..., n_inv).
    """
    parts = []
    for (mul, ir), sl in zip(irreps, irreps.slices()):
        block = x[..., sl]
        if ir.l == 0:
            parts.append(block if ir.p == 1 or legacy_odd_scalars else block.abs())
        else:
            block = block.reshape(*block.shape[:-1], mul, ir.dim)
            parts.append((block.pow(2).sum(-1) + 1e-8).sqrt())
    return torch.cat(parts, dim=-1)


class IrrepsToText(nn.Module):
    def __init__(self, text_dim, atom_irreps, out_irreps, key_dim=64, option="A", legacy_odd_scalars=False, b_score_mode="legacy", c_tp_mode="fully_connected", parity=None):
        super().__init__()
        if option not in {"A", "B", "C"}:
            raise ValueError("option must be A, B, or C")
        if b_score_mode not in {"legacy", "normalized"}:
            raise ValueError("Unknown B score mode")
        if c_tp_mode not in {"fully_connected", "channelwise"}:
            raise ValueError("Unknown C tensor-product mode")
        if parity is not None:
            if parity not in {"o3", "so3"}:
                raise ValueError("parity must be 'o3' or 'so3'")
            legacy_odd_scalars = parity == "so3"
        self.b_score_mode = b_score_mode
        self.c_tp_mode = c_tp_mode
        self.audit_enabled = False
        self.last_scores = None
        self.option = option
        self.legacy_odd_scalars = legacy_odd_scalars
        self.parity = "so3" if legacy_odd_scalars else "o3"
        self.atom_irreps = o3.Irreps(atom_irreps)
        self.out_irreps = o3.Irreps(out_irreps)
        n_inv = self.atom_irreps.num_irreps
        self.key_dim = key_dim
        self.q = nn.Linear(text_dim, key_dim)
        self.k = nn.Sequential(nn.Linear(n_inv, 128), nn.SiLU(), nn.Linear(128, key_dim))
        # B contracts identical (l, parity) channels, preserving O(3).
        if option == "B":
            if b_score_mode == "normalized":
                self.direction_coefficient = nn.Parameter(torch.zeros(()))
            self.direction_key = o3.Linear(self.atom_irreps, self.atom_irreps)
            self.direction_query = nn.Linear(text_dim, self.atom_irreps.num_irreps)
        if option == "C":
            if c_tp_mode == "channelwise":
                # Channel-wise ("uvu") CG product + o3.Linear channel mix avoids cubic weight_numel.
                wanted = {ir for _, ir in self.out_irreps}
                irreps_mid, instructions = [], []
                for i, (m1, ir1) in enumerate(self.out_irreps):
                    for j, (_, ir2) in enumerate(self.out_irreps):
                        for ir_out in ir1 * ir2:
                            if ir_out in wanted:
                                instructions.append((i, j, len(irreps_mid), "uvu", True))
                                irreps_mid.append((m1, ir_out))
                irreps_mid = o3.Irreps(irreps_mid)
                self.tp = o3.TensorProduct(
                    self.out_irreps, self.out_irreps, irreps_mid, instructions,
                    internal_weights=False, shared_weights=False)
                self.tp_after = o3.Linear(irreps_mid, self.out_irreps)
                self.tp_weights = nn.Sequential(nn.Linear(text_dim, 64), nn.SiLU(),
                                                nn.Linear(64, max(1, self.tp.weight_numel)))
            else:
                # C uses A's output and text-generated weights for every CG path.
                self.tp = o3.FullyConnectedTensorProduct(
                    self.out_irreps, self.out_irreps, self.out_irreps,
                    internal_weights=False, shared_weights=False)
                self.tp_weights = nn.Sequential(nn.Linear(text_dim, 64), nn.SiLU(),
                                                nn.Linear(64, self.tp.weight_numel))
                irs = list(self.out_irreps)
                in_slices = self.out_irreps.slices()
                self._fc_inst_meta = []
                self._fc_w3j_f64 = []
                offset = 0
                for inst in self.tp.instructions:
                    u, v, w = inst.path_shape
                    numel = u * v * w
                    _, ir1 = irs[inst.i_in1]
                    _, ir2 = irs[inst.i_in2]
                    _, iro = irs[inst.i_out]
                    w3j = o3.wigner_3j(ir1.l, ir2.l, iro.l, dtype=torch.float64) * float(inst.path_weight)
                    self._fc_inst_meta.append((
                        in_slices[inst.i_in1], in_slices[inst.i_in2], inst.i_out,
                        u, v, w, ir1.dim, ir2.dim, iro.dim, offset, offset + numel,
                    ))
                    self._fc_w3j_f64.append(w3j)
                    offset += numel
                self._fc_w3j_cache = {}
        self.v = o3.Linear(self.atom_irreps, self.out_irreps)
        self.gate_attn = nn.Linear(text_dim, self.out_irreps.num_irreps)
        self.gate_sum = nn.Linear(text_dim, self.out_irreps.num_irreps)
        self.register_buffer("expand", channel_index(self.out_irreps), persistent=False)

    def forward(self, h, x, atom_mask, text_mask=None):
        """h: (B, T, text_dim)  x: (B, N, atom_irreps.dim)  atom_mask: (B, N)
        returns e: (B, T, out_irreps.dim), attn: (B, T, N)"""
        q = self.q(h)                                                  # (B, T, K)
        k = self.k(invariants(x, self.atom_irreps, self.legacy_odd_scalars))                    # (B, N, K)
        scores = torch.einsum("btk,bnk->btn", q, k) / math.sqrt(self.key_dim)
        invariant_scores = scores
        if self.option == "B":
            global_x = (x * atom_mask[..., None]).sum(1) / atom_mask.sum(1, keepdim=True).clamp(min=1)
            gates = self.direction_query(h)
            keys = self.direction_key(x)
            channel = 0
            for (mul, ir), sl in zip(self.atom_irreps, self.atom_irreps.slices()):
                query = global_x[:, None, sl].reshape(x.shape[0], 1, mul, ir.dim)
                query = query * gates[..., channel:channel + mul, None]
                key = keys[..., sl].reshape(x.shape[0], x.shape[1], mul, ir.dim)
                if self.b_score_mode == "normalized":
                    raw = global_x[:, None, sl].reshape(x.shape[0], 1, mul, ir.dim)
                    query = torch.nn.functional.normalize(raw, dim=-1, eps=1e-6)
                    query = query * gates[..., channel:channel + mul, None]
                    key = torch.nn.functional.normalize(key, dim=-1, eps=1e-6)
                    contribution = torch.einsum("btcm,bncm->btn", query, key)
                    contribution = self.direction_coefficient.tanh() * contribution / math.sqrt(self.atom_irreps.num_irreps)
                    scores = scores + contribution
                else:
                    scores = scores + torch.einsum("btcm,bncm->btn", query, key)
                channel += mul
        if self.audit_enabled:
            self.last_scores = {
                "invariant": invariant_scores.detach(),
                "directional": (scores - invariant_scores).detach(),
            }
        else:
            self.last_scores = None
        has_atom = atom_mask.any(dim=-1)
        safe_mask = atom_mask.clone()
        safe_mask[~has_atom, 0] = True
        scores = scores.masked_fill(~safe_mask[:, None, :], float("-inf"))
        attn = scores.softmax(dim=-1) * has_atom[:, None, None].to(scores.dtype)  # (B, T, N) invariant

        v = self.v(x) * atom_mask[..., None]                           # (B, N, D)  equivariant
        picked = torch.einsum("btn,bnd->btd", attn, v)                 # weighted average
        total = v.sum(dim=1, keepdim=True)                             # whole-molecule sum

        g_attn = torch.sigmoid(self.gate_attn(h))[..., self.expand]   # (B, T, D) invariant
        g_sum = self.gate_sum(h)[..., self.expand]
        e = g_attn * picked + g_sum * total
        if self.option == "C":
            if text_mask is not None and not bool(text_mask.all()):
                # Compute cubic CG tensor product only on non-padding text tokens (padded tokens get weight 0).
                valid = text_mask.bool()
                e_out = torch.zeros_like(e)
                if bool(valid.any()):
                    e_v = e[valid]
                    h_v = h[valid]
                    if self.c_tp_mode == "channelwise":
                        w_v = self.tp_weights(h_v)[..., :self.tp.weight_numel]
                        e_out[valid] = self.tp_after(self.tp(e_v, e_v, w_v))
                    else:
                        e_out[valid] = self._apply_fc_tp(e_v, h_v)
                e = e_out
            elif self.c_tp_mode == "channelwise":
                w = self.tp_weights(h)[..., :self.tp.weight_numel]
                e = self.tp_after(self.tp(e, e, w))
            else:
                orig_shape = e.shape
                e = self._apply_fc_tp(e.reshape(-1, orig_shape[-1]), h.reshape(-1, h.shape[-1])).reshape(orig_shape)
        return e, attn

    def _apply_fc_tp(self, e_flat: torch.Tensor, h_flat: torch.Tensor) -> torch.Tensor:
        """Exact rank-factored CG contraction avoiding 24x (M, weight_numel) SliceBackward0 zero allocations."""
        if not (
            hasattr(self, "_fc_inst_meta")
            and isinstance(self.tp_weights, nn.Sequential)
            and len(self.tp_weights) == 3
            and isinstance(self.tp_weights[2], nn.Linear)
        ):
            return self.tp(e_flat, e_flat, self.tp_weights(h_flat))
        M = e_flat.shape[0]
        if M == 0:
            return torch.zeros_like(e_flat)
        z = self.tp_weights[1](self.tp_weights[0](h_flat))
        lin2 = self.tp_weights[2]
        if lin2.bias is not None:
            z_aug = torch.cat([z, z.new_ones((M, 1))], dim=-1)
            W_basis = torch.cat([lin2.weight, lin2.bias[:, None]], dim=-1)
        else:
            z_aug = z
            W_basis = lin2.weight
        R = z_aug.shape[-1]
        key = (e_flat.device, e_flat.dtype)
        w3js = self._fc_w3j_cache.get(key)
        if w3js is None:
            w3js = tuple(w.to(device=e_flat.device, dtype=e_flat.dtype) for w in self._fc_w3j_f64)
            self._fc_w3j_cache[key] = w3js
        out_blocks = [None] * len(self.out_irreps)
        for (sl1, sl2, io, u, v, w_mul, d1, d2, do, ws, we), w3j in zip(self._fc_inst_meta, w3js):
            x1 = e_flat[:, sl1].reshape(M, u, d1)
            x2 = e_flat[:, sl2].reshape(M, v, d2)
            P = torch.einsum("mud,mve,def->mfuv", x1, x2, w3j).reshape(M * do, u * v)
            W_k = W_basis[ws:we, :].reshape(u * v, w_mul * R)
            Q = (P @ W_k).reshape(M, do, w_mul, R)
            contrib = torch.einsum("mfwr,mr->mwf", Q, z_aug).reshape(M, w_mul * do)
            out_blocks[io] = contrib if out_blocks[io] is None else (out_blocks[io] + contrib)
        for io, (mul, ir) in enumerate(self.out_irreps):
            if out_blocks[io] is None:
                out_blocks[io] = e_flat.new_zeros((M, mul * ir.dim))
        return torch.cat(out_blocks, dim=-1)
