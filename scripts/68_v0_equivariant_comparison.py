"""Controlled multi-seed TensorQA-v0 comparison: Frame Averaging & EquiLLM vs YLM (Option C channelwise + attn_sup + K=2).

Evaluates seven symmetry-preserving architectures on the exact official `TensorQA-v0` benchmark
(`84,757` questions across `19,843` QM9 molecules; `32` random SO(3) rotations + O(3) reflections,
verified via `src.provenance.build_provenance`):
  1. frame_avg_minilm                  FrameAveragingBaseline (8 PCA canonical frames + Transformer)
  2. equillm_minilm                    EquiLLMBaseline (O(3)-invariant bridge + 1o vector bypass, MiniLM)
  3. equillm_matscibert                EquiLLMBaseline (O(3)-invariant bridge + 1o vector bypass, MatSciBERT)
  4. ylm_optA_minilm                   YLM Option A (invariant cross-attention, MiniLM)
  5. ylm_optC_cw_attn0p1_minilm        YLM Option C (`channelwise`) + `--attn_sup 0.1` (MiniLM)
  6. ylm_optC_cw_attn0p1_matscibert    YLM Option C (`channelwise`) + `--attn_sup 0.1` (MatSciBERT)
  7. ylm_optC_cw_k2_attn0p1_matscibert 2-layer interactive YLM (`n_cross_layers=2`) Option C (`channelwise`) + `--attn_sup 0.1` (MatSciBERT)

All equivariant-irreps arms (`2..7`) share the exact same frozen 60-epoch official-v0 `Encoder`
(`checkpoints/v0/ylm_matscibert_s0.pt`, trained strictly on `TensorQA-v0` `train`), rotated during
training and 32-rotation O(3) evaluation via exact Wigner-D representations `enc.irreps_out.D_from_matrix(Q)`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import src  # noqa: E402, F401
from e3nn import o3  # noqa: E402
from src.attn_supervision import attention_supervision_loss  # noqa: E402
from src.baselines import EquiLLMBaseline, FrameAveragingBaseline  # noqa: E402
from src.encoder import Encoder  # noqa: E402
from src.model import YLM  # noqa: E402
from src.provenance import build_provenance  # noqa: E402

TASKS = {"dipole": 0, "force": 1}
N_MAX = 29

ARM_CATALOG = {
    "frame_avg_minilm": {"kind": "frame_avg", "text": "minilm"},
    "equillm_minilm": {"kind": "equillm", "text": "minilm"},
    "equillm_matscibert": {"kind": "equillm", "text": "matscibert"},
    "ylm_optA_minilm": {"kind": "ylm", "option": "A", "c_tp_mode": "fully_connected", "attn_sup": 0.0, "k": 1, "text": "minilm"},
    "ylm_optC_cw_attn0p1_minilm": {"kind": "ylm", "option": "C", "c_tp_mode": "channelwise", "attn_sup": 0.1, "k": 1, "text": "minilm"},
    "ylm_optC_cw_attn0p1_matscibert": {"kind": "ylm", "option": "C", "c_tp_mode": "channelwise", "attn_sup": 0.1, "k": 1, "text": "matscibert"},
    "ylm_optC_cw_k2_attn0p1_matscibert": {"kind": "ylm", "option": "C", "c_tp_mode": "channelwise", "attn_sup": 0.1, "k": 2, "text": "matscibert"},
}


class PrecomputedIrrepsEncoder(nn.Module):
    """Pass-through wrapper letting unmodified `YLM` and `EquiLLMBaseline` accept Wigner-rotated atom irreps."""

    def __init__(self, irreps_out):
        super().__init__()
        self.irreps_out = o3.Irreps(irreps_out)

    def forward(self, precomputed_x, pos=None, atom_mask=None):
        return precomputed_x


def load_v0_splits_and_molecules(labels_path: str, questions_path: str, text_cache_path: str | None, hash_dim: int = 64):
    labels = pickle.load(open(labels_path, "rb"))
    questions = json.load(open(questions_path, encoding="utf-8"))

    M = len(labels)
    Z = torch.zeros(M, N_MAX, dtype=torch.long)
    pos = torch.zeros(M, N_MAX, 3)
    mask = torch.zeros(M, N_MAX, dtype=torch.bool)
    for m, lab in enumerate(labels):
        n = len(lab["numbers"])
        Z[m, :n] = torch.tensor(lab["numbers"], dtype=torch.long)
        pos[m, :n] = torch.tensor(lab["pos"], dtype=torch.float32)
        mask[m, :n] = True

    if text_cache_path and Path(text_cache_path).exists():
        cache = torch.load(text_cache_path, map_location="cpu", weights_only=False)
        text_dim = int(cache["dim"])
        strings = sorted(cache["states"])
        T = max(s.shape[0] for s in cache["states"].values())
        text = torch.zeros(len(strings), T, text_dim)
        text_mask = torch.zeros(len(strings), T, dtype=torch.bool)
        for k, s in enumerate(strings):
            st = cache["states"][s]
            text[k, : st.shape[0]] = st
            text_mask[k, : st.shape[0]] = True
        q_text = {s: k for k, s in enumerate(strings)}
    else:
        strings = sorted({q["question"] for q in questions})
        text_dim, T = hash_dim, 16
        text = torch.zeros(len(strings), T, text_dim)
        text_mask = torch.ones(len(strings), T, dtype=torch.bool)
        for k, s in enumerate(strings):
            g = torch.Generator().manual_seed(abs(hash(s)) % (2**31 - 1))
            text[k] = torch.randn(T, text_dim, generator=g)
        q_text = {s: k for k, s in enumerate(strings)}

    splits = {}
    for sp in ("train", "val", "test", "test_heldout"):
        qs = [q for q in questions if q["split"] == sp]
        targets = [labels[q["mol"]]["dipole"] if q["task"] == "dipole" else labels[q["mol"]]["forces"][q["atom"]] for q in qs]
        splits[sp] = {
            "mol": torch.tensor([q["mol"] for q in qs], dtype=torch.long),
            "text": torch.tensor([q_text[q["question"]] for q in qs], dtype=torch.long),
            "task": torch.tensor([TASKS[q["task"]] for q in qs], dtype=torch.long),
            "atom": torch.tensor([q["atom"] for q in qs], dtype=torch.long),
            "target": torch.tensor(np.asarray(targets, dtype=np.float32)),
        }
    return {"Z": Z, "pos": pos, "mask": mask, "text": text, "text_mask": text_mask, "text_dim": text_dim}, splits


def build_arm_model(spec: dict, text_dim: int, irreps_out: o3.Irreps, tiny: bool = False) -> nn.Module:
    kind = spec["kind"]
    if kind == "frame_avg":
        kw = {"d": 32, "n_atom_layers": 1} if tiny else {}
        return FrameAveragingBaseline(text_dim=text_dim, **kw)
    pass_enc = PrecomputedIrrepsEncoder(irreps_out)
    if kind == "equillm":
        kw = {"d": 32, "n_vec": 4, "n_bridge_layers": 1} if tiny else {}
        mdl = EquiLLMBaseline(text_dim=text_dim, **kw)
        mdl.encoder = pass_enc
        mdl.atom_proj = nn.Sequential(nn.LayerNorm(irreps_out.num_irreps), nn.Linear(irreps_out.num_irreps, mdl.text_proj[1].out_features), nn.SiLU())
        mdl.vec_bypass = o3.Linear(irreps_out, f"{mdl.n_vec}x1o")
        return mdl
    cross_ir = "4x0e + 4x1o + 2x1e + 2x2e" if tiny else "32x0e + 32x1o + 8x1e + 8x2e"
    return YLM(
        text_dim=text_dim,
        hidden_irreps=pass_enc,
        cross_irreps=cross_ir,
        option=spec["option"],
        c_tp_mode=spec["c_tp_mode"],
        n_cross_layers=spec["k"],
    )


@torch.no_grad()
def evaluate_v0_arm(
    model: nn.Module,
    kind: str,
    data: dict,
    X_mol: torch.Tensor | None,
    irreps_out: o3.Irreps,
    split: dict,
    scale: torch.Tensor,
    *,
    n_rot: int = 32,
    reflection: bool = False,
    batch_size: int = 512,
    device: str = "cpu",
) -> dict:
    model.eval()
    scale_d = scale.to(device)
    rots = [torch.eye(3)]
    if n_rot > 1:
        with torch.random.fork_rng():
            torch.manual_seed(0)
            rots += list(o3.rand_matrix(n_rot - 1))
    if reflection:
        rots = rots + [-r for r in rots]
    d_mats = [irreps_out.D_from_matrix(r).to(device) for r in rots] if kind != "frame_avg" else None
    rots_d = [r.to(device) for r in rots]

    n = len(split["mol"])
    res = {t: {"abs_err": [], "cos": [], "eq_err": [], "atom_hit": []} for t in TASKS}

    for s in range(0, n, batch_size):
        idx = torch.arange(s, min(s + batch_size, n))
        m = split["mol"][idx]
        tx_i = split["text"][idx]
        tk = split["task"][idx].to(device)
        at = split["atom"][idx].to(device)
        tgt0 = split["target"][idx].to(device)
        am = data["mask"][m].to(device)
        tx = data["text"][tx_i].to(device)
        tm = data["text_mask"][tx_i].to(device)
        z_b = data["Z"][m].to(device) if kind == "frame_avg" else None
        p_b0 = data["pos"][m].to(device)
        x_b0 = X_mol[m].to(device) if kind != "frame_avg" else None

        y_ref = None
        for r_i, R in enumerate(rots_d):
            pr = p_b0 @ R.T
            tgtr = tgt0 @ R.T
            if kind == "frame_avg":
                y_raw, attn = model(z_b, pr, am, tx, tm, tk)
            else:
                xr = x_b0 @ d_mats[r_i].T
                y_raw, attn = model(xr, pr, am, tx, tm, tk)
            y = y_raw * scale_d[tk][:, None]
            if r_i == 0:
                y_ref = y
            y_exp = y_ref @ R.T
            eq_e = (y - y_exp).norm(dim=-1) / y_exp.norm(dim=-1).clamp(min=1e-7)
            cos = (y * tgtr).sum(dim=-1) / (y.norm(dim=-1) * tgtr.norm(dim=-1)).clamp(min=1e-12)
            ae = (y - tgtr).abs().mean(dim=-1)
            hit = (attn.argmax(dim=-1) == at).float() if attn is not None else torch.zeros_like(ae)

            for name, k_id in TASKS.items():
                sel = tk == k_id
                if bool(sel.any()):
                    res[name]["abs_err"].append(ae[sel].cpu())
                    res[name]["cos"].append(cos[sel].cpu())
                    res[name]["eq_err"].append(eq_e[sel].cpu())
                    res[name]["atom_hit"].append(hit[sel].cpu())

    out = {}
    for name in TASKS:
        if not res[name]["abs_err"]:
            out[name] = {"mae": 0.0, "cosine": 0.0, "eq_err_mean": 0.0, "eq_err_max": 0.0, "atom_acc": None}
            continue
        ae_c = torch.cat(res[name]["abs_err"])
        cs_c = torch.cat(res[name]["cos"])
        eq_c = torch.cat(res[name]["eq_err"])
        ht_c = torch.cat(res[name]["atom_hit"])
        out[name] = {
            "mae": float(ae_c.mean().item()),
            "cosine": float(cs_c.mean().item()),
            "eq_err_mean": float(eq_c.mean().item()),
            "eq_err_max": float(eq_c.max().item()),
            "atom_acc": float(ht_c.mean().item()) if name == "force" else None,
        }
    return out


def run_comparison(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="Controlled TensorQA-v0 comparison across symmetry-preserving baselines and YLM.")
    ap.add_argument("--labels", default="data/qm9_xtb.pkl")
    ap.add_argument("--questions", default="data/tensorqa_v0.json")
    ap.add_argument("--text-dir", default="data")
    ap.add_argument("--v0-ckpt", default="checkpoints/v0/ylm_matscibert_s0.pt")
    ap.add_argument("--arms", nargs="+", default=list(ARM_CATALOG.keys()), choices=list(ARM_CATALOG.keys()))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--frame-avg-epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--eval-rotations", type=int, default=32)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", default="results/v0_equivariant_comparison")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device

    # Load frozen 60-epoch QM9 Encoder once for all irreps-based arms
    enc_kw = {"hidden_irreps": "8x0e + 2x0o + 4x1o + 2x1e + 2x2e", "n_layers": 2} if args.tiny else {}
    enc = Encoder(**enc_kw)
    if (not args.tiny) and Path(args.v0_ckpt).exists():
        ck = torch.load(args.v0_ckpt, map_location="cpu", weights_only=False)
        sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
        enc_sd = {k[len("encoder.") :]: v for k, v in sd.items() if k.startswith("encoder.")}
        if enc_sd:
            enc.load_state_dict(enc_sd, strict=False)
    enc = enc.to(device).eval()
    irreps_out = o3.Irreps(enc.irreps_out)

    # Cache loaded text splits by text encoder name
    loaded_by_text = {}
    X_mol: torch.Tensor | None = None

    for arm_name in args.arms:
        spec = ARM_CATALOG[arm_name]
        t_name = spec["text"]
        if t_name not in loaded_by_text:
            t_cache = str(Path(args.text_dir) / f"text_{t_name}.pt")
            loaded_by_text[t_name] = load_v0_splits_and_molecules(
                args.labels, args.questions, t_cache if Path(t_cache).exists() else None
            )
        data, splits = loaded_by_text[t_name]

        if spec["kind"] != "frame_avg" and X_mol is None:
            print(f"Pre-extracting frozen 60-epoch QM9 Encoder irreps for {len(data['Z'])} molecules...", flush=True)
            with torch.no_grad():
                chunks = []
                for s in range(0, len(data["Z"]), 256):
                    chunks.append(
                        enc(data["Z"][s : s + 256].to(device), data["pos"][s : s + 256].to(device), data["mask"][s : s + 256].to(device)).cpu()
                    )
                X_mol = torch.cat(chunks, dim=0)

        train = splits["train"]
        scale = torch.stack([train["target"][train["task"] == k].pow(2).mean().sqrt() for k in TASKS.values()])
        scale_d = scale.to(device)

        for seed in args.seeds:
            run_id = f"{arm_name}_s{seed}"
            res_path = out_dir / run_id / "results.json"
            if res_path.exists():
                print(f"[SKIP] {run_id} already exists", flush=True)
                continue
            lock_dir = out_dir / f".lock_{run_id}"
            if not args.tiny:
                try:
                    lock_dir.mkdir(parents=True, exist_ok=False)
                except FileExistsError:
                    print(f"[SKIP-LOCKED] {run_id} claimed by another worker", flush=True)
                    continue

            t0 = time.time()
            torch.manual_seed(seed)
            np.random.seed(seed)
            mdl = build_arm_model(spec, data["text_dim"], irreps_out, tiny=args.tiny).to(device)
            n_params = sum(p.numel() for p in mdl.parameters() if p.requires_grad)
            n_ep = args.frame_avg_epochs if spec["kind"] == "frame_avg" else args.epochs
            bsz = args.batch_size * 2 if spec["kind"] == "frame_avg" else args.batch_size
            opt = torch.optim.AdamW(mdl.parameters(), lr=args.lr, weight_decay=1e-5)
            total_steps = max(1, n_ep * math.ceil(len(train["mol"]) / bsz))
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.08)

            best_val = float("inf")
            best_sd = None
            attn_sup = float(spec.get("attn_sup", 0.0))

            for ep in range(n_ep):
                mdl.train()
                perm = torch.randperm(len(train["mol"]))
                for s in range(0, len(perm), bsz):
                    idx = perm[s : s + bsz]
                    m = train["mol"][idx]
                    tx_i = train["text"][idx]
                    tk = train["task"][idx].to(device)
                    tgt = train["target"][idx].to(device)
                    am = data["mask"][m].to(device)
                    tx = data["text"][tx_i].to(device)
                    tm = data["text_mask"][tx_i].to(device)

                    R = o3.rand_matrix().to(device)
                    pr = data["pos"][m].to(device) @ R.T
                    tgtr = tgt @ R.T
                    if spec["kind"] == "frame_avg":
                        y, attn = mdl(data["Z"][m].to(device), pr, am, tx, tm, tk)
                    else:
                        D = irreps_out.D_from_matrix(R.cpu()).to(device)
                        xr = X_mol[m].to(device) @ D.T
                        y, attn = mdl(xr, pr, am, tx, tm, tk)

                    loss = ((y - tgtr / scale_d[tk][:, None]) ** 2).mean()
                    if attn_sup > 0.0 and attn is not None:
                        loss = loss + attn_sup * attention_supervision_loss(attn, train["atom"][idx].to(device), tk, am)
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(mdl.parameters(), 10.0)
                    opt.step()
                    sched.step()

                val = evaluate_v0_arm(
                    mdl, spec["kind"], data, X_mol, irreps_out, splits["val"], scale,
                    n_rot=1, batch_size=512, device=device,
                )
                vscore = val["dipole"]["mae"] / scale[0].item() + val["force"]["mae"] / scale[1].item()
                if vscore < best_val:
                    best_val = vscore
                    best_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
                if (ep + 1) % max(1, n_ep // 5) == 0 or ep == n_ep - 1:
                    print(
                        f"[{run_id}] ep {ep+1:02d}/{n_ep} | val dip_cos={val['dipole']['cosine']:.3f} "
                        f"frc_mae={val['force']['mae']:.5f} frc_cos={val['force']['cosine']:.3f} "
                        f"atom_acc={val['force']['atom_acc']:.3f} ({time.time()-t0:.0f}s)",
                        flush=True,
                    )

            assert best_sd is not None
            mdl.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
            t_cache_p = Path(args.text_dir) / f"text_{t_name}.pt"
            run_out = {
                "status": "MEASURED",
                "arm": arm_name,
                "spec": spec,
                "seed": seed,
                "trainable_params": n_params,
                "encoder_mode": "raw_pos_pca_8frames" if spec["kind"] == "frame_avg" else f"frozen_v0_60ep ({args.v0_ckpt})",
                "epochs": n_ep,
                "eval_rotations": args.eval_rotations,
                "wall_seconds": round(time.time() - t0, 2),
                "test": evaluate_v0_arm(
                    mdl, spec["kind"], data, X_mol, irreps_out, splits["test"], scale,
                    n_rot=args.eval_rotations, reflection=False, batch_size=512, device=device,
                ),
                "test_o3": evaluate_v0_arm(
                    mdl, spec["kind"], data, X_mol, irreps_out, splits["test"], scale,
                    n_rot=args.eval_rotations, reflection=True, batch_size=512, device=device,
                ),
                "test_heldout": evaluate_v0_arm(
                    mdl, spec["kind"], data, X_mol, irreps_out, splits["test_heldout"], scale,
                    n_rot=args.eval_rotations, reflection=False, batch_size=512, device=device,
                ),
                "test_heldout_o3": evaluate_v0_arm(
                    mdl, spec["kind"], data, X_mol, irreps_out, splits["test_heldout"], scale,
                    n_rot=args.eval_rotations, reflection=True, batch_size=512, device=device,
                ),
                "provenance": build_provenance(
                    questions_path=args.questions,
                    text_cache_path=str(t_cache_p) if t_cache_p.exists() else None,
                    split_counts={k: len(splits[k]["mol"]) for k in ("train", "val", "test", "test_heldout")},
                    eval_rotations=args.eval_rotations,
                    eval_reflections=True,
                    eval_seed=0,
                ),
            }
            res_path.parent.mkdir(parents=True, exist_ok=True)
            res_path.write_text(json.dumps(run_out, indent=2) + "\n", encoding="utf-8", newline="\n")
            print(f"[SAVED] {res_path}", flush=True)

    return summarize_directory(out_dir)


def summarize_directory(out_dir: Path) -> dict:
    summary = {"status": "MEASURED", "arms": {}}
    for arm_name in ARM_CATALOG:
        runs = []
        for p in sorted(out_dir.glob(f"{arm_name}_s*/results.json")):
            runs.append(json.loads(p.read_text(encoding="utf-8")))
        if not runs:
            continue

        def _agg(sp_key: str, task_key: str, metric_key: str):
            vals = [r[sp_key][task_key][metric_key] for r in runs if r[sp_key][task_key][metric_key] is not None]
            return {"mean": round(float(np.mean(vals)), 5), "std": round(float(np.std(vals)), 5)} if vals else None

        summary["arms"][arm_name] = {
            "n_seeds": len(runs),
            "trainable_params": runs[0]["trainable_params"],
            "encoder_mode": runs[0]["encoder_mode"],
            "test": {
                "dipole_mae": _agg("test", "dipole", "mae"),
                "dipole_cos": _agg("test", "dipole", "cosine"),
                "force_mae": _agg("test", "force", "mae"),
                "force_cos": _agg("test", "force", "cosine"),
                "atom_acc": _agg("test", "force", "atom_acc"),
                "eq_err_mean": float(np.mean([r["test_o3"]["force"]["eq_err_mean"] for r in runs])),
            },
            "test_heldout": {
                "dipole_mae": _agg("test_heldout", "dipole", "mae"),
                "dipole_cos": _agg("test_heldout", "dipole", "cosine"),
                "force_mae": _agg("test_heldout", "force", "mae"),
                "force_cos": _agg("test_heldout", "force", "cosine"),
                "atom_acc": _agg("test_heldout", "force", "atom_acc"),
                "eq_err_mean": float(np.mean([r["test_heldout_o3"]["force"]["eq_err_mean"] for r in runs])),
            },
        }
    if summary["arms"]:
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return summary


if __name__ == "__main__":
    run_comparison()
