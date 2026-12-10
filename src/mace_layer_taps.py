"""Per-layer taps on a frozen MACE backbone and oracle-pointer direct-force baselines (issue #136).

MACE concatenates the node features of every interaction layer into `out["node_feats"]`
(`products[i].linear.irreps_out` gives the block of layer `i`). `MACELayerTapEncoder` slices that
concatenation so a run can expose only the last layer, only an intermediate one, or several, and
optionally appends MACE's own conservative force (`-dE/dx`, Hartree/Bohr) as an extra `1x1o`
value channel. Everything stays O(3)-equivariant because only whole irreps blocks are selected.

Note: in standard MACE the last interaction layer keeps only `0e` scalars, so a "last layer only"
tap carries no `l >= 1` channels; Option C then gets its vector values only from the direct-force
channel. `layer_irreps` reports this so runs can check before training.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn
from e3nn import o3

from src.mace_backbone import MACEEncoder


def mace_layer_irreps(mace_model: nn.Module) -> list[o3.Irreps]:
    """Irreps of each interaction layer's block inside `node_feats` (in concatenation order)."""
    if not hasattr(mace_model, "products"):
        raise ValueError("MACE module must expose `.products` to locate per-layer node features")
    out = []
    for prod in mace_model.products:
        if hasattr(prod, "linear") and hasattr(prod.linear, "irreps_out"):
            out.append(o3.Irreps(prod.linear.irreps_out))
        elif hasattr(prod, "irreps_out"):
            out.append(o3.Irreps(prod.irreps_out))
        else:
            raise ValueError("Cannot read irreps_out of a MACE product block")
    return out


def resolve_layers(spec: Union[str, Sequence[int]], n_layers: int) -> list[int]:
    """`"last"`, `"intermediate"` (second to last), `"all"`, `"0,1"` or a list of indices -> indices."""
    if isinstance(spec, str):
        s = spec.strip().lower()
        if s == "last":
            return [n_layers - 1]
        if s == "intermediate":
            return [max(0, n_layers - 2)]
        if s == "all":
            return list(range(n_layers))
        spec = [int(v) for v in s.split(",") if v.strip()]
    idx = [int(i) % n_layers for i in spec]
    if not idx:
        raise ValueError("No MACE layers selected")
    return sorted(set(idx))


class MACELayerTapEncoder(nn.Module):
    """Frozen MACE -> selected interaction-layer node features (+ optional direct force channel)."""

    def __init__(
        self,
        backbone: Union[str, Path] = "mace-off23-small",
        mace_model: Optional[nn.Module] = None,
        *,
        layers: Union[str, Sequence[int]] = "last",
        include_direct_force: bool = True,
        default_dtype: str = "float32",
    ):
        super().__init__()
        self.inner = MACEEncoder(
            backbone=backbone,
            mace_model=mace_model,
            freeze_mace=True,
            include_mace_forces=True,
            default_dtype=default_dtype,
        )
        self.layer_irreps = mace_layer_irreps(self.inner.mace)
        total = o3.Irreps(" + ".join(str(ir) for ir in self.layer_irreps))
        if total.dim != self.inner.node_feats_irreps.dim:
            raise ValueError("Per-layer irreps do not add up to the MACE node_feats width")
        self.layers = resolve_layers(layers, len(self.layer_irreps))
        self.include_direct_force = bool(include_direct_force)

        offsets = [0]
        for ir in self.layer_irreps:
            offsets.append(offsets[-1] + ir.dim)
        cols, parts = [], []
        for li in self.layers:
            cols.extend(range(offsets[li], offsets[li + 1]))
            parts.append(str(self.layer_irreps[li]))
        if self.include_direct_force:
            cols.extend(range(offsets[-1], offsets[-1] + 3))
            parts.append("1x1o")
        self.register_buffer("_cols", torch.tensor(cols, dtype=torch.long), persistent=False)
        self.irreps_out = o3.Irreps(" + ".join(parts))
        self.hidden_irreps = self.irreps_out

    @property
    def has_vector_channels(self) -> bool:
        return any(ir.l >= 1 for _, ir in self.irreps_out)

    def train(self, mode: bool = True):
        super().train(mode)
        self.inner.train(False)
        return self

    def forward(self, Z: torch.Tensor, pos: torch.Tensor, mask: torch.Tensor, **_unused) -> torch.Tensor:
        raw = self.inner(Z, pos, mask)  # (B, N, node_feats + 3) with the force block last
        return raw.index_select(-1, self._cols.to(raw.device))

    def direct_forces(self, Z: torch.Tensor, pos: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """MACE conservative forces in Hartree/Bohr, (B, N, 3)."""
        raw = self.inner(Z, pos, mask)
        return raw[..., -3:]


def fit_per_element_force_map(
    f_mace: torch.Tensor, f_ref: torch.Tensor, z: torch.Tensor, mode: str = "scale"
) -> dict[int, torch.Tensor]:
    """Least-squares per-element recalibration of direct MACE forces on training atoms.

    mode="scale": one isotropic factor `a_Z` (f = a_Z f_mace), the only linear map of a vector
                  that commutes with every rotation and reflection, so equivariance is preserved.
    mode="diag3": three per-axis factors in the lab frame (3 parameters per element). This is
                  frame-dependent and therefore NOT equivariant; it is kept only as a diagnostic.
    Returns {Z: tensor} with shape () for "scale" and (3,) for "diag3".
    """
    if mode not in {"scale", "diag3"}:
        raise ValueError("mode must be 'scale' or 'diag3'")
    f_mace = f_mace.double()
    f_ref = f_ref.double()
    out: dict[int, torch.Tensor] = {}
    for zv in torch.unique(z).tolist():
        sel = z == zv
        a, b = f_mace[sel], f_ref[sel]
        if mode == "scale":
            out[int(zv)] = (a * b).sum() / (a * a).sum().clamp(min=1e-12)
        else:
            out[int(zv)] = (a * b).sum(0) / (a * a).sum(0).clamp(min=1e-12)
    return out


def apply_per_element_force_map(f_mace: torch.Tensor, z: torch.Tensor, coef: dict[int, torch.Tensor]) -> torch.Tensor:
    out = f_mace.clone()
    for zv, c in coef.items():
        sel = z == zv
        out[sel] = f_mace[sel] * c.to(f_mace.dtype)
    return out
