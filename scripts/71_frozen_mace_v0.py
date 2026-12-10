"""Frozen MACE-OFF features as the YLM encoder on official TensorQA-v0 (issue #136).

Two modes, both on the official v0 splits (`test`, `test_heldout`) and evaluated with
`evaluate_v0_arm` from `scripts/68_v0_equivariant_comparison.py` conventions (Hartree/Bohr):

  --mode direct   Oracle-pointer baseline: MACE's own conservative force on the gold queried atom,
                  raw and after a per-element recalibration fitted on `train` force questions
                  (`scale`: one isotropic factor per element, equivariant; `diag3`: three lab-axis
                  factors per element, a non-equivariant diagnostic). Metrics are averaged over K
                  random rotations (+ reflections) applied to prediction and target; the O(3) error of
                  the MACE force itself is measured by re-running MACE on transformed geometries.

  --mode train    Freeze MACE, expose node features of selected interaction layers via
                  `src/mace_layer_taps.py` (`--layers last|intermediate|all|i,j`, optional direct
                  force as an extra `1x1o` value channel), and train only Option C (`channelwise`)
                  cross-attention + readout with `--attn-sup 0.1` for each seed. Evaluated with 32
                  rotations, with and without reflections.

Existing training runs (scripts/68_*) are unchanged; outputs go to `--out-dir`.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import src  # noqa: E402, F401
from e3nn import o3  # noqa: E402
from src.attn_supervision import attention_supervision_loss  # noqa: E402
from src.mace_layer_taps import (  # noqa: E402
    MACELayerTapEncoder,
    apply_per_element_force_map,
    fit_per_element_force_map,
)
from src.model import YLM  # noqa: E402

_SPEC = importlib.util.spec_from_file_location(
    "v0_cmp_68", Path(__file__).resolve().parent / "68_v0_equivariant_comparison.py"
)
V0 = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(V0)


@torch.no_grad()
def _chunked(fn, data: dict, mols: torch.Tensor, device: str, chunk: int) -> torch.Tensor:
    outs = []
    for s in range(0, len(mols), chunk):
        m = mols[s : s + chunk]
        outs.append(fn(data["Z"][m].to(device), data["pos"][m].to(device), data["mask"][m].to(device)).cpu())
    return torch.cat(outs, dim=0)


def _o3_mats(n_rot: int, reflection: bool, seed: int = 0) -> list[torch.Tensor]:
    rots = [torch.eye(3)]
    if n_rot > 1:
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            rots += list(o3.rand_matrix(n_rot - 1))
    return rots + [-r for r in rots] if reflection else rots


def _vector_metrics(pred: torch.Tensor, tgt: torch.Tensor, rots: list[torch.Tensor]) -> dict:
    """MAE (mean |component| error) and cosine averaged over transforms applied to both vectors."""
    pred, tgt = pred.double(), tgt.double()
    maes, coss = [], []
    for R in rots:
        R = R.double()
        pr, tr = pred @ R.T, tgt @ R.T
        maes.append((pr - tr).abs().mean(-1))
        coss.append((pr * tr).sum(-1) / (pr.norm(dim=-1) * tr.norm(dim=-1)).clamp(min=1e-12))
    return {
        "n": int(len(pred)),
        "mae": float(torch.stack(maes).mean()),
        "cosine": float(torch.stack(coss).mean()),
        "zero_vector_mae": float(torch.stack([(tgt @ R.double().T).abs().mean(-1) for R in rots]).mean()),
    }


def run_direct(args, data: dict, splits: dict, tap: MACELayerTapEncoder) -> dict:
    device = args.device
    force_id = V0.TASKS["force"]

    def _force_items(sp: dict, limit: int | None = None):
        sel = (sp["task"] == force_id).nonzero(as_tuple=True)[0]
        if limit:
            sel = sel[:limit]
        return sp["mol"][sel], sp["atom"][sel], sp["target"][sel]

    def _direct(mols: torch.Tensor, atoms: torch.Tensor) -> torch.Tensor:
        uniq, inv = torch.unique(mols, return_inverse=True)
        f_all = _chunked(tap.direct_forces, data, uniq, device, args.chunk)
        return f_all[inv, atoms]

    tr_m, tr_a, tr_t = _force_items(splits["train"], args.calib_max)
    f_tr = _direct(tr_m, tr_a)
    z_tr = data["Z"][tr_m, tr_a]
    coef = {mode: fit_per_element_force_map(f_tr, tr_t, z_tr, mode=mode) for mode in ("scale", "diag3")}

    out = {
        "status": "MEASURED",
        "mode": "direct",
        "backbone": args.backbone,
        "calibration_items": int(len(tr_m)),
        "calibration": {mode: {str(k): v.tolist() for k, v in c.items()} for mode, c in coef.items()},
        "eval_rotations": args.eval_rotations,
        "units": "Hartree/Bohr",
    }
    for sp_name in ("test", "test_heldout"):
        m, a, t = _force_items(splits[sp_name])
        f = _direct(m, a)
        z = data["Z"][m, a]
        rots = _o3_mats(args.eval_rotations, reflection=False)
        rots_o3 = _o3_mats(args.eval_rotations, reflection=True)
        sp_out = {
            "raw": _vector_metrics(f, t, rots),
            "scale": _vector_metrics(apply_per_element_force_map(f, z, coef["scale"]), t, rots),
            "diag3_non_equivariant": _vector_metrics(apply_per_element_force_map(f, z, coef["diag3"]), t, rots),
            "raw_o3": _vector_metrics(f, t, rots_o3),
        }
        # O(3) error of MACE forces: re-run the backbone on transformed geometries for a subset
        sub = torch.unique(m)[: args.eq_mols]
        f0 = _chunked(tap.direct_forces, data, sub, device, args.chunk)
        errs = []
        for Q in rots_o3[1 : 1 + args.eq_transforms]:
            rot = dict(data)
            rot["pos"] = data["pos"] @ Q.T
            fr = _chunked(tap.direct_forces, rot, sub, device, args.chunk)
            msk = data["mask"][sub]
            exp = f0 @ Q.T
            num = (fr - exp).norm(dim=-1)[msk]
            den = exp.norm(dim=-1)[msk].clamp(min=1e-7)
            errs.append(float((num / den).mean()))
        sp_out["eq_err_mean"] = float(np.mean(errs)) if errs else None
        out[sp_name] = sp_out
    return out


def train_one_seed(args, data: dict, splits: dict, X_mol: torch.Tensor, irreps: o3.Irreps, seed: int) -> dict:
    device = args.device
    torch.manual_seed(seed)
    np.random.seed(seed)
    train = splits["train"]
    scale = torch.stack([train["target"][train["task"] == k].pow(2).mean().sqrt() for k in V0.TASKS.values()])
    scale_d = scale.to(device)
    cross_ir = args.cross_irreps
    mdl = YLM(
        text_dim=data["text_dim"],
        hidden_irreps=V0.PrecomputedIrrepsEncoder(irreps),
        cross_irreps=cross_ir,
        option="C",
        c_tp_mode="channelwise",
        n_cross_layers=1,
    ).to(device)
    n_params = sum(p.numel() for p in mdl.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(mdl.parameters(), lr=args.lr, weight_decay=1e-5)
    total = max(1, args.epochs * math.ceil(len(train["mol"]) / args.batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total, pct_start=0.08)
    best, best_sd, t0 = float("inf"), None, time.time()
    for ep in range(args.epochs):
        mdl.train()
        perm = torch.randperm(len(train["mol"]))
        for s in range(0, len(perm), args.batch_size):
            idx = perm[s : s + args.batch_size]
            m = train["mol"][idx]
            tx_i = train["text"][idx]
            tk = train["task"][idx].to(device)
            R = o3.rand_matrix().to(device)
            D = irreps.D_from_matrix(R.cpu()).to(device)
            y, attn = mdl(
                X_mol[m].to(device) @ D.T, data["pos"][m].to(device) @ R.T, data["mask"][m].to(device),
                data["text"][tx_i].to(device), data["text_mask"][tx_i].to(device), tk,
            )
            loss = ((y - (train["target"][idx].to(device) @ R.T) / scale_d[tk][:, None]) ** 2).mean()
            if args.attn_sup > 0:
                loss = loss + args.attn_sup * attention_supervision_loss(attn, train["atom"][idx].to(device), tk, data["mask"][m].to(device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 10.0)
            opt.step()
            sched.step()
        val = V0.evaluate_v0_arm(mdl, "ylm", data, X_mol, irreps, splits["val"], scale, n_rot=1, device=device)
        score = val["dipole"]["mae"] / scale[0].item() + val["force"]["mae"] / scale[1].item()
        if score < best:
            best, best_sd = score, {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
        print(f"[s{seed}] ep {ep + 1}/{args.epochs} val frc_mae={val['force']['mae']:.5f} atom_acc={val['force']['atom_acc']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    assert best_sd is not None
    mdl.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    res = {
        "status": "MEASURED",
        "mode": "train",
        "backbone": args.backbone,
        "layers": args.layers,
        "direct_force_channel": not args.no_direct_force,
        "atom_irreps": str(irreps),
        "seed": seed,
        "trainable_params": n_params,
        "epochs": args.epochs,
        "attn_sup": args.attn_sup,
        "eval_rotations": args.eval_rotations,
        "wall_seconds": None,
    }
    for sp in ("test", "test_heldout"):
        for refl, key in ((False, sp), (True, f"{sp}_o3")):
            res[key] = V0.evaluate_v0_arm(
                mdl, "ylm", data, X_mol, irreps, splits[sp], scale,
                n_rot=args.eval_rotations, reflection=refl, device=device,
            )
    res["wall_seconds"] = round(time.time() - t0, 1)
    return res


def summarize(runs: list[dict]) -> dict:
    def _agg(sp, task, key):
        vals = [r[sp][task][key] for r in runs if r[sp][task][key] is not None]
        return {"mean": round(float(np.mean(vals)), 5), "std": round(float(np.std(vals)), 5)} if vals else None

    return {
        "n_seeds": len(runs),
        **{
            sp: {
                "force_mae": _agg(sp, "force", "mae"),
                "force_cos": _agg(sp, "force", "cosine"),
                "atom_acc": _agg(sp, "force", "atom_acc"),
                "dipole_mae": _agg(sp, "dipole", "mae"),
                "eq_err_mean_o3": float(np.mean([r[f"{sp}_o3"]["force"]["eq_err_mean"] for r in runs])),
            }
            for sp in ("test", "test_heldout")
        },
    }


def main(argv=None, mace_model: torch.nn.Module | None = None) -> dict:
    ap = argparse.ArgumentParser(description="Frozen MACE-OFF encoder runs on official TensorQA-v0.")
    ap.add_argument("--mode", choices=["direct", "train"], default="direct")
    ap.add_argument("--backbone", default="mace-off23-small", help="mace-off23-{small,medium,large} or mace:/path/model")
    ap.add_argument("--labels", default="data/qm9_xtb.pkl")
    ap.add_argument("--questions", default="data/tensorqa_v0.json")
    ap.add_argument("--text-dir", default="data")
    ap.add_argument("--text", default="minilm", choices=["minilm", "matscibert"])
    ap.add_argument("--layers", default="last", help="last | intermediate | all | comma-separated indices")
    ap.add_argument("--no-direct-force", action="store_true", help="Do not append MACE forces as a 1x1o channel")
    ap.add_argument("--cross-irreps", default="32x0e + 32x1o + 8x1e + 8x2e")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--attn-sup", type=float, default=0.1)
    ap.add_argument("--eval-rotations", type=int, default=32)
    ap.add_argument("--calib-max", type=int, default=20000)
    ap.add_argument("--eq-mols", type=int, default=64)
    ap.add_argument("--eq-transforms", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", default="results/frozen_mace_v0")
    args = ap.parse_args(argv)

    t_cache = Path(args.text_dir) / f"text_{args.text}.pt"
    data, splits = V0.load_v0_splits_and_molecules(args.labels, args.questions, str(t_cache) if t_cache.exists() else None)
    tap = MACELayerTapEncoder(
        backbone=args.backbone, mace_model=mace_model, layers=args.layers,
        include_direct_force=(args.mode == "direct") or not args.no_direct_force,
    ).to(args.device)
    print(f"MACE layer irreps: {[str(ir) for ir in tap.layer_irreps]} -> tap {tap.irreps_out} (vector channels: {tap.has_vector_channels})", flush=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "direct":
        res = run_direct(args, data, splits, tap)
        (out_dir / "direct_force.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: res[k] for k in ("test", "test_heldout")}, indent=2), flush=True)
        return res

    if not tap.has_vector_channels:
        raise SystemExit(
            f"Tap irreps {tap.irreps_out} have no l>=1 channels; Option C cannot produce a vector. "
            "Keep the direct-force channel or select a layer with 1o features."
        )
    print(f"Extracting frozen MACE features for {len(data['Z'])} molecules...", flush=True)
    X_mol = _chunked(tap, data, torch.arange(len(data["Z"])), args.device, args.chunk)
    irreps = tap.irreps_out
    tag = f"{args.backbone.replace(':', '_').replace('/', '_')}_{args.layers.replace(',', '-')}{'_noforce' if args.no_direct_force else ''}"
    runs = []
    for seed in args.seeds:
        r = train_one_seed(args, data, splits, X_mol, irreps, seed)
        p = out_dir / f"{tag}_s{seed}" / "results.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")
        runs.append(r)
    summary = {"status": "MEASURED", "tag": tag, **summarize(runs)}
    direct_p = out_dir / "direct_force.json"
    if direct_p.exists():
        d = json.loads(direct_p.read_text(encoding="utf-8"))
        learned = summary["test"]["force_mae"]["mean"]
        direct = d["test"]["scale"]["mae"]
        # Kill criterion from the issue: recalibrated oracle-pointer direct force within 10% of the readout
        summary["direct_scale_test_mae"] = direct
        summary["direct_within_10pct_of_learned"] = bool(direct <= 1.10 * learned)
    (out_dir / f"summary_{tag}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    main()
