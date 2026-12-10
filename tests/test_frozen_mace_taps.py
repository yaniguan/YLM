"""Tests for per-layer frozen MACE taps, direct-force recalibration and the v0 run script (issue #136).

No MACE weights are downloaded: a tiny random O(3)-equivariant module follows MACE's forward
contract (concatenated per-layer `node_feats`, conservative `forces`).
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import pickle

import numpy as np
import pytest
import torch
import torch.nn as nn
from e3nn import o3

from src.encoder import bessel_basis
from src.mace_layer_taps import (
    MACELayerTapEncoder,
    apply_per_element_force_map,
    fit_per_element_force_map,
    mace_layer_irreps,
    resolve_layers,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("frozen_mace_71", REPO_ROOT / "scripts" / "71_frozen_mace_v0.py")
MOD = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MOD)


class _Prod(nn.Module):
    def __init__(self, irreps_in, irreps_out):
        super().__init__()
        self.linear = o3.Linear(irreps_in, irreps_out)


class TwoLayerMACEStub(nn.Module):
    """Layer 0 carries `8x0e + 4x1o`, the last layer only `6x0e` (like standard MACE)."""

    def __init__(self, atomic_numbers=(1, 6, 7, 8, 9), r_max: float = 5.0):
        super().__init__()
        self.register_buffer("atomic_numbers", torch.tensor(list(atomic_numbers)))
        self.register_buffer("r_max", torch.tensor(float(r_max)))
        self.irreps_sh = o3.Irreps.spherical_harmonics(1)
        self.embed = nn.Linear(len(atomic_numbers), 8, bias=False)
        self.tp = o3.FullyConnectedTensorProduct("8x0e", self.irreps_sh, "8x0e + 4x1o", shared_weights=False)
        self.rad = nn.Sequential(nn.Linear(6, 16), nn.SiLU(), nn.Linear(16, self.tp.weight_numel))
        self.products = nn.ModuleList([_Prod("8x0e + 4x1o", "8x0e + 4x1o"), _Prod("8x0e + 4x1o", "6x0e")])
        self.energy = nn.Linear(6, 1, bias=False)

    def forward(self, data, training=False, compute_force=True):
        pos = data["positions"]
        src, dst = data["edge_index"]
        h0 = self.embed(data["node_attrs"])
        vec = pos[dst] - pos[src] + data["shifts"]
        sh = o3.spherical_harmonics(self.irreps_sh, vec, normalize=True, normalization="component")
        msg = self.tp(h0[src], sh, self.rad(bessel_basis(vec.norm(dim=-1), float(self.r_max), 6)))
        agg = torch.zeros(pos.shape[0], msg.shape[-1], dtype=pos.dtype).index_add_(0, dst, msg)
        f0 = self.products[0].linear(agg)
        f1 = self.products[1].linear(f0)
        e = self.energy(torch.tanh(f1)).sum() + 0.1 * (vec.norm(dim=-1) - 1.3).pow(2).sum()
        forces = -torch.autograd.grad(e, pos, create_graph=training)[0] if compute_force else None
        return {"node_feats": torch.cat([f0, f1], dim=-1), "energy": e, "forces": forces}


def _toy_batch(seed=0, B=2, N=5):
    g = torch.Generator().manual_seed(seed)
    Z = torch.tensor([[6, 8, 1, 1, 7], [6, 1, 1, 0, 0]])
    mask = Z > 0
    pos = torch.randn(B, N, 3, generator=g) * 2.0 * mask[..., None]
    return Z, pos, mask


def test_layer_taps_slice_blocks_and_stay_o3_equivariant():
    torch.manual_seed(0)
    stub = TwoLayerMACEStub()
    assert [str(i) for i in mace_layer_irreps(stub)] == ["8x0e+4x1o", "6x0e"]
    assert resolve_layers("last", 2) == [1] and resolve_layers("intermediate", 2) == [0] and resolve_layers("0,1", 2) == [0, 1]

    last_no_f = MACELayerTapEncoder(mace_model=stub, layers="last", include_direct_force=False)
    assert str(last_no_f.irreps_out) == "6x0e" and not last_no_f.has_vector_channels
    tap = MACELayerTapEncoder(mace_model=stub, layers="intermediate", include_direct_force=True)
    assert str(tap.irreps_out) == "8x0e+4x1o+1x1o" and tap.has_vector_channels
    assert not any(p.requires_grad for p in tap.inner.mace.parameters())

    Z, pos, mask = _toy_batch()
    x0 = tap(Z, pos, mask)
    full = tap.inner(Z, pos, mask)
    torch.testing.assert_close(x0[..., :20], full[..., :20])  # layer-0 block is first in node_feats
    torch.testing.assert_close(x0[..., -3:], tap.direct_forces(Z, pos, mask))
    for improper in (False, True):
        Q = o3.rand_matrix() * (-1.0 if improper else 1.0)
        D = tap.irreps_out.D_from_matrix(Q)
        torch.testing.assert_close(tap(Z, pos @ Q.T, mask), x0 @ D.T, atol=2e-5, rtol=1e-4)


def test_per_element_force_map_recovers_scales():
    g = torch.Generator().manual_seed(1)
    f = torch.randn(200, 3, generator=g)
    z = torch.tensor([6, 8] * 100)
    ref = torch.where((z == 6)[:, None], 0.5 * f, 2.0 * f)
    coef = fit_per_element_force_map(f, ref, z, mode="scale")
    assert abs(float(coef[6]) - 0.5) < 1e-9 and abs(float(coef[8]) - 2.0) < 1e-9
    torch.testing.assert_close(apply_per_element_force_map(f, z, coef), ref)
    diag = fit_per_element_force_map(f, ref, z, mode="diag3")
    assert diag[6].shape == (3,)
    with pytest.raises(ValueError):
        fit_per_element_force_map(f, ref, z, mode="matrix")


def _write_toy_v0(tmp_path: Path, n_mols: int = 16):
    rng = np.random.default_rng(0)
    labels, qs = [], []
    for m in range(n_mols):
        n = 3 + m % 3
        Z = [6, 8, 1, 1, 7][:n]
        pos = rng.normal(scale=1.6, size=(n, 3))
        labels.append({"numbers": Z, "pos": pos, "forces": rng.normal(scale=0.03, size=(n, 3)), "dipole": rng.normal(size=3)})
        split = ["train"] * 10 + ["val"] * 2 + ["test"] * 2 + ["test_heldout"] * 2
        sp = split[m % len(split)]
        qs.append({"mol": m, "atom": -1, "task": "dipole", "split": sp, "question": "What is the dipole moment?"})
        for a in range(min(n, 2)):
            qs.append({"mol": m, "atom": a, "task": "force", "split": sp, "question": f"What is the force on atom {a}?"})
    lp, qp = tmp_path / "labels.pkl", tmp_path / "q.json"
    lp.write_bytes(pickle.dumps(labels))
    qp.write_text(json.dumps(qs))
    return lp, qp


def test_direct_and_train_modes_run_end_to_end(tmp_path):
    torch.manual_seed(0)
    lp, qp = _write_toy_v0(tmp_path)
    common = ["--labels", str(lp), "--questions", str(qp), "--text-dir", str(tmp_path), "--device", "cpu", "--out-dir", str(tmp_path / "out")]
    stub = TwoLayerMACEStub()
    direct = MOD.main(["--mode", "direct", "--eval-rotations", "4", "--eq-mols", "4", "--eq-transforms", "2", *common], mace_model=stub)
    for sp in ("test", "test_heldout"):
        assert direct[sp]["raw"]["n"] > 0
        assert direct[sp]["eq_err_mean"] < 1e-4
        assert set(direct[sp]) >= {"raw", "scale", "diag3_non_equivariant", "raw_o3"}
    assert (tmp_path / "out" / "direct_force.json").exists()

    # The scalar-only last layer without the direct-force channel cannot produce a vector
    with pytest.raises(SystemExit):
        MOD.main(["--mode", "train", "--layers", "last", "--no-direct-force", "--seeds", "0", "--epochs", "1", *common], mace_model=stub)

    summary = MOD.main([
        "--mode", "train", "--layers", "intermediate", "--seeds", "0", "1", "--epochs", "1", "--batch-size", "8",
        "--eval-rotations", "2", "--cross-irreps", "4x0e + 4x1o + 2x1e + 2x2e", *common,
    ], mace_model=stub)
    assert summary["n_seeds"] == 2
    assert summary["test"]["eq_err_mean_o3"] < 1e-4
    assert summary["test"]["atom_acc"] is not None
    assert "direct_within_10pct_of_learned" in summary
