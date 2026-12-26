"""Controlled multi-seed TensorQA-v0 comparison: Frame Averaging & EquiLLM vs YLM (Option C channelwise + attn_sup + K=2).

Evaluates symmetry-preserving architectures on the exact official `TensorQA-v0` benchmark
(`84,757` questions across `19,843` QM9 molecules; `32` random SO(3) rotations + O(3) reflections,
verified via `src.provenance.build_provenance`):
  1. frame_avg_minilm                  FrameAveragingBaseline (8 PCA canonical frames + Transformer, attn_sup=0.0)
  2. equillm_minilm                    EquiLLMBaseline (O(3)-invariant bridge + 1o vector bypass, MiniLM, attn_sup=0.0)
  3. equillm_minilm_attn0p1            EquiLLMBaseline (O(3)-invariant bridge + 1o vector bypass, MiniLM, attn_sup=0.1)
  4. equillm_matscibert                EquiLLMBaseline (O(3)-invariant bridge + 1o vector bypass, MatSciBERT, attn_sup=0.0)
  5. equillm_matscibert_attn0p1        EquiLLMBaseline (O(3)-invariant bridge + 1o vector bypass, MatSciBERT, attn_sup=0.1)
  6. ylm_optA_minilm                   YLM Option A (invariant cross-attention, MiniLM, attn_sup=0.0)
  7. ylm_optC_cw_minilm                YLM Option C (`channelwise`, MiniLM, attn_sup=0.0)
  8. ylm_optC_cw_attn0p1_minilm        YLM Option C (`channelwise`) + `--attn_sup 0.1` (MiniLM)
  9. ylm_optC_cw_attn0p1_matscibert    YLM Option C (`channelwise`) + `--attn_sup 0.1` (MatSciBERT)
 10. ylm_optC_cw_k2_attn0p1_matscibert 2-layer interactive YLM (`n_cross_layers=2`) Option C (`channelwise`) + `--attn_sup 0.1` (MatSciBERT)

All equivariant-irreps arms (`2..10`) share the exact same frozen 60-epoch official-v0 `Encoder`
(`checkpoints/v0/ylm_matscibert_s0.pt`, trained strictly on `TensorQA-v0` `train`), rotated during
training and 32-rotation O(3) evaluation via exact Wigner-D representations `enc.irreps_out.D_from_matrix(Q)`.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import pickle
import sys
import time
from typing import Iterable, Mapping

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
from src.profiling import Profiler  # noqa: E402
from src.provenance import build_provenance  # noqa: E402

TASKS = {"dipole": 0, "force": 1}
N_MAX = 29

ARM_CATALOG = {
    "frame_avg_minilm": {"kind": "frame_avg", "text": "minilm", "attn_sup": 0.0},
    "equillm_minilm": {"kind": "equillm", "text": "minilm", "attn_sup": 0.0},
    "equillm_minilm_attn0p1": {"kind": "equillm", "text": "minilm", "attn_sup": 0.1},
    "equillm_matscibert": {"kind": "equillm", "text": "matscibert", "attn_sup": 0.0},
    "equillm_matscibert_attn0p1": {"kind": "equillm", "text": "matscibert", "attn_sup": 0.1},
    "ylm_optA_minilm": {"kind": "ylm", "option": "A", "c_tp_mode": "fully_connected", "attn_sup": 0.0, "k": 1, "text": "minilm"},
    "ylm_optC_cw_minilm": {"kind": "ylm", "option": "C", "c_tp_mode": "channelwise", "attn_sup": 0.0, "k": 1, "text": "minilm"},
    "ylm_optC_cw_attn0p1_minilm": {"kind": "ylm", "option": "C", "c_tp_mode": "channelwise", "attn_sup": 0.1, "k": 1, "text": "minilm"},
    "ylm_optC_cw_attn0p1_matscibert": {"kind": "ylm", "option": "C", "c_tp_mode": "channelwise", "attn_sup": 0.1, "k": 1, "text": "matscibert"},
    "ylm_optC_cw_k2_attn0p1_matscibert": {"kind": "ylm", "option": "C", "c_tp_mode": "channelwise", "attn_sup": 0.1, "k": 2, "text": "matscibert"},
}

# (YLM arm, baseline arm) pairs that must share text encoder and pointer supervision weight.
MATCHED_PAIRS: tuple[tuple[str, str], ...] = (
    ("ylm_optC_cw_minilm", "equillm_minilm"),
    ("ylm_optC_cw_attn0p1_minilm", "equillm_minilm_attn0p1"),
    ("ylm_optC_cw_attn0p1_matscibert", "equillm_matscibert_attn0p1"),
)
PAIR_SPEC_KEYS: tuple[str, ...] = ("text", "attn_sup")
PAIR_RUN_KEYS: tuple[str, ...] = ("epochs", "eval_rotations", "batch_size", "lr")


def arm_attn_sup(spec: Mapping) -> float:
    return float(spec.get("attn_sup", 0.0))


def compute_arm_loss(
    spec: Mapping,
    y: torch.Tensor,
    attn: torch.Tensor | None,
    target_scaled: torch.Tensor,
    atom: torch.Tensor,
    task: torch.Tensor,
    atom_mask: torch.Tensor,
) -> torch.Tensor:
    loss = ((y - target_scaled) ** 2).mean()
    attn_sup = arm_attn_sup(spec)
    if attn_sup > 0.0:
        if attn is None:
            raise ValueError(f"Arm spec requires attn_sup={attn_sup}, but model returned attn=None")
        loss = loss + attn_sup * attention_supervision_loss(attn, atom, task, atom_mask)
    return loss


def assert_matched_supervision(arm_a: str, arm_b: str, catalog: Mapping[str, Mapping] = ARM_CATALOG) -> None:
    if arm_a not in catalog:
        raise ValueError(f"Unknown arm {arm_a!r}")
    if arm_b not in catalog:
        raise ValueError(f"Unknown arm {arm_b!r}")
    spec_a, spec_b = catalog[arm_a], catalog[arm_b]
    diffs = []
    for key in PAIR_SPEC_KEYS:
        va = arm_attn_sup(spec_a) if key == "attn_sup" else spec_a.get(key)
        vb = arm_attn_sup(spec_b) if key == "attn_sup" else spec_b.get(key)
        if va != vb:
            diffs.append(f"{key}: {arm_a}={va!r} vs {arm_b}={vb!r}")
    if diffs:
        raise ValueError(f"Unmatched comparison pair ({arm_a}, {arm_b}): " + "; ".join(diffs))


def matched_pairs(arms: Iterable[str], catalog: Mapping[str, Mapping] = ARM_CATALOG) -> list[tuple[str, str]]:
    present = set(arms)
    pairs = []
    for arm_a, arm_b in MATCHED_PAIRS:
        if arm_a in present and arm_b in present:
            assert_matched_supervision(arm_a, arm_b, catalog=catalog)
            pairs.append((arm_a, arm_b))
    return pairs


for _ylm_arm, _base_arm in MATCHED_PAIRS:
    assert_matched_supervision(_ylm_arm, _base_arm, catalog=ARM_CATALOG)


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


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp_path, path)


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
    ap.add_argument("--profile-dir", default="", help="Optional profiling directory root (or 'on' for <out-dir>/<run_id>/profile)")
    ap.add_argument("--profile-trace-steps", type=int, default=20)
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
            attn_sup = arm_attn_sup(spec)

            prof: Profiler | None = None
            if args.profile_dir:
                pdir = (out_dir / run_id / "profile") if args.profile_dir == "on" else (Path(args.profile_dir) / run_id)
                prof = Profiler(pdir, device=device, trace_steps=args.profile_trace_steps)

            def _phase(name: str):
                return prof.phase(name) if prof is not None else nullcontext()

            try:
                for ep in range(n_ep):
                    mdl.train()
                    if prof is not None:
                        prof.epoch_start()
                    perm = torch.randperm(len(train["mol"]))
                    for s in range(0, len(perm), bsz):
                        with _phase("data"):
                            idx = perm[s : s + bsz]
                            m = train["mol"][idx]
                            tx_i = train["text"][idx]
                            tk = train["task"][idx].to(device)
                            tgt = train["target"][idx].to(device)
                            at = train["atom"][idx].to(device)
                            am = data["mask"][m].to(device)
                            tx = data["text"][tx_i].to(device)
                            tm = data["text_mask"][tx_i].to(device)

                            R = o3.rand_matrix().to(device)
                            pr = data["pos"][m].to(device) @ R.T
                            tgtr = tgt @ R.T
                            if spec["kind"] == "frame_avg":
                                zb = data["Z"][m].to(device)
                                xr = None
                            else:
                                D = irreps_out.D_from_matrix(R.cpu()).to(device)
                                xr = X_mol[m].to(device) @ D.T
                                zb = None

                        with _phase("forward"):
                            if spec["kind"] == "frame_avg":
                                y, attn = mdl(zb, pr, am, tx, tm, tk)
                            else:
                                y, attn = mdl(xr, pr, am, tx, tm, tk)
                            loss = compute_arm_loss(spec, y, attn, tgtr / scale_d[tk][:, None], at, tk, am)

                        with _phase("backward"):
                            opt.zero_grad()
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 10.0)

                        with _phase("optimizer"):
                            opt.step()
                            sched.step()

                        if prof is not None:
                            n_b = int(len(idx))
                            prof.step_done(tokens=n_b, samples=n_b)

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
            finally:
                if prof is not None:
                    prof.close()

            assert best_sd is not None
            mdl.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
            t_cache_p = Path(args.text_dir) / f"text_{t_name}.pt"
            run_out = {
                "status": "MEASURED",
                "arm": arm_name,
                "spec": spec,
                "attn_sup": attn_sup,
                "seed": seed,
                "trainable_params": n_params,
                "encoder_mode": "raw_pos_pca_8frames" if spec["kind"] == "frame_avg" else f"frozen_v0_60ep ({args.v0_ckpt})",
                "epochs": n_ep,
                "batch_size": bsz,
                "lr": float(args.lr),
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
            _write_json_atomic(res_path, run_out)
            if lock_dir.exists():
                lock_dir.rmdir()
            print(
                f"[DONE] {run_id}: test frc_mae={run_out['test']['force']['mae']:.5f} "
                f"frc_cos={run_out['test']['force']['cosine']:.4f} atom_acc={run_out['test']['force']['atom_acc']:.4f} "
                f"O3_eq={run_out['test_o3']['force']['eq_err_mean']:.2e}",
                flush=True,
            )

    return summarize_directory(out_dir)


def summarize_directory(out_dir: Path) -> dict:
    summary: dict = {"status": "MEASURED", "arms": {}, "matched_pairs": [], "unmatched_pairs": []}
    runs_by_arm: dict[str, list[dict]] = {}
    for arm_name, catalog_spec in ARM_CATALOG.items():
        runs = []
        for p in sorted(out_dir.glob(f"{arm_name}_s*/results.json")):
            run_data = json.loads(p.read_text(encoding="utf-8"))
            recorded_sup = arm_attn_sup(run_data.get("spec", {}))
            expected_sup = arm_attn_sup(catalog_spec)
            if recorded_sup != expected_sup:
                raise ValueError(
                    f"Stale or mismatched spec.attn_sup in {p}: recorded={recorded_sup}, catalog={expected_sup}"
                )
            runs.append(run_data)
        if not runs:
            continue
        runs_by_arm[arm_name] = runs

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

    for ylm_arm, base_arm in matched_pairs(runs_by_arm.keys()):
        ylm_runs = runs_by_arm[ylm_arm]
        base_runs = runs_by_arm[base_arm]
        reasons = []
        ylm_seeds = sorted(int(r["seed"]) for r in ylm_runs)
        base_seeds = sorted(int(r["seed"]) for r in base_runs)
        if ylm_seeds != base_seeds:
            reasons.append(f"seed sets differ: {ylm_arm}={ylm_seeds} vs {base_arm}={base_seeds}")
        for key in PAIR_RUN_KEYS:
            y_vals = {r[key] for r in ylm_runs if key in r}
            b_vals = {r[key] for r in base_runs if key in r}
            if y_vals and b_vals and y_vals != b_vals:
                reasons.append(f"{key} differs: {ylm_arm}={sorted(y_vals)} vs {base_arm}={sorted(b_vals)}")
            elif len(y_vals) > 1 or len(b_vals) > 1:
                reasons.append(f"non-uniform {key} within arm")

        if reasons:
            summary["unmatched_pairs"].append({
                "ylm": ylm_arm,
                "baseline": base_arm,
                "text": ARM_CATALOG[ylm_arm]["text"],
                "attn_sup": arm_attn_sup(ARM_CATALOG[ylm_arm]),
                "reasons": reasons,
            })
            continue

        y_sum = summary["arms"][ylm_arm]
        b_sum = summary["arms"][base_arm]
        summary["matched_pairs"].append({
            "ylm": ylm_arm,
            "baseline": base_arm,
            "text": ARM_CATALOG[ylm_arm]["text"],
            "attn_sup": arm_attn_sup(ARM_CATALOG[ylm_arm]),
            "seeds": ylm_seeds,
            "epochs": int(ylm_runs[0]["epochs"]),
            "delta_test_force_mae": round(y_sum["test"]["force_mae"]["mean"] - b_sum["test"]["force_mae"]["mean"], 5),
            "delta_test_force_cos": round(y_sum["test"]["force_cos"]["mean"] - b_sum["test"]["force_cos"]["mean"], 5),
            "delta_test_atom_acc": round(y_sum["test"]["atom_acc"]["mean"] - b_sum["test"]["atom_acc"]["mean"], 5),
            "delta_heldout_force_mae": round(y_sum["test_heldout"]["force_mae"]["mean"] - b_sum["test_heldout"]["force_mae"]["mean"], 5),
            "delta_heldout_force_cos": round(y_sum["test_heldout"]["force_cos"]["mean"] - b_sum["test_heldout"]["force_cos"]["mean"], 5),
            "delta_heldout_atom_acc": round(y_sum["test_heldout"]["atom_acc"]["mean"] - b_sum["test_heldout"]["atom_acc"]["mean"], 5),
        })

    if summary["arms"]:
        _write_json_atomic(out_dir / "summary.json", summary)
    return summary


if __name__ == "__main__":
    run_comparison()
