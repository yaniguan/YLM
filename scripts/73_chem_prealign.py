"""Contrastive 3D-text pre-alignment for output_only ChemSemanticQA (issues #138, #141).

Compares four arms of the contextual YLM Option C (`channelwise`) head from
`scripts/67_chem_semantic_benchmark.py`, all fine-tuned with output_only vector MSE (no pointer,
task or per-atom labels):

  none             no pre-alignment; with `--match-compute` it gets the pre-alignment step budget as
                   extra output_only steps (matched-compute control)
  disjoint         atom-level InfoNCE pre-alignment on RDKit property phrases (element, geometry,
                   aromaticity, ring size, neighbours, hydrogens); exact-word disjoint from templates
                   but documented as synonym/role-atom leaky (#141)
  disjoint_strict  strict rejection-sampled pre-alignment excluding both synonym paraphrases of
                   held-out template terms and phrases whose positive set is a single task-role atom
  task_roles       leak ceiling: the same pre-alignment on the actual task-role wordings with the
                   role atom as the only positive (pointer supervision in disguise)

Protocol mirrors script 67: molecule-disjoint splits per data seed, `data_seeds x model_seeds`
runs per arm, `K` random O(3) rotations + reflections, bootstrap 95% CIs over items.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import importlib.util
import json
import math
import os
from pathlib import Path
import pickle
import random
import sys
import time
from typing import Mapping, Optional

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import src  # noqa: E402, F401
from e3nn import o3  # noqa: E402
from src.chem_prealign import (  # noqa: E402
    atom_infonce_loss,
    audit_phrase_role_overlap,
    rdkit_atom_properties,
    sample_prealign_phrases,
    sample_strict_prealign_phrases,
    synonym_leaks,
    task_role_phrases,
    template_vocabulary,
    vocabulary_leaks,
)
from src.encoder import Encoder  # noqa: E402
from src.profiling import Profiler  # noqa: E402

_SPEC = importlib.util.spec_from_file_location(
    "chem_sem_67", Path(__file__).resolve().parent / "67_chem_semantic_benchmark.py"
)
CS = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(CS)

ARMS = ("none", "disjoint", "disjoint_strict", "task_roles")
N_MAX = CS.N_MAX


def all_template_texts() -> list[str]:
    texts = [t for d in (CS.SINGLE_TRAIN_TEMPLATES, CS.SINGLE_OOD_TEMPLATES) for v in d.values() for t in v]
    for spec in CS.COMP_SPECS:
        texts += list(spec[4]) + list(spec[5])
    return texts


def train_roles(labels, train_mols: list[int]) -> dict[int, dict[str, int]]:
    """Perceive unique chemical roles once per train-split molecule."""
    return {m: CS.perceive_unique_chem_roles(labels[m]["numbers"], labels[m]["pos"]) for m in train_mols}


def build_phrase_items(
    labels,
    train_mols: list[int],
    arm: str,
    seed: int,
    n_phrases: int,
    *,
    roles_by_mol: Optional[Mapping[int, Mapping[str, int]]] = None,
    template_vocab: Optional[frozenset[str]] = None,
) -> list[tuple[int, str, list[int]]]:
    """(label index, phrase, positive atoms) for train-split molecules only."""
    rng = random.Random(seed)
    vocab = template_vocab if template_vocab is not None else template_vocabulary(all_template_texts())
    items = []
    for m in train_mols:
        lab = labels[m]
        if arm == "disjoint":
            pairs = sample_prealign_phrases(rdkit_atom_properties(lab["numbers"], lab["pos"]), rng, n_phrases=n_phrases)
        elif arm == "disjoint_strict":
            roles = roles_by_mol[m] if roles_by_mol is not None else CS.perceive_unique_chem_roles(lab["numbers"], lab["pos"])
            pairs = sample_strict_prealign_phrases(
                rdkit_atom_properties(lab["numbers"], lab["pos"]),
                role_atoms=roles.values(),
                template_vocab=vocab,
                rng=rng,
                n_phrases=n_phrases,
            )
        else:
            roles = roles_by_mol[m] if roles_by_mol is not None else CS.perceive_unique_chem_roles(lab["numbers"], lab["pos"])
            pairs = task_role_phrases(dict(roles), CS.SINGLE_TRAIN_TEMPLATES, rng)
        items += [(m, ph, pos) for ph, pos in pairs if pos]
    return items


def check_phrase_leaks(arm: str, audit: Mapping) -> None:
    """Enforce vocabulary, synonym, and role-atom leakage guards per arm."""
    if arm in ("disjoint", "disjoint_strict") and audit.get("shared_words"):
        raise SystemExit(f"{arm} pre-alignment phrases share task-template words: {audit['shared_words']}")
    if arm == "disjoint_strict":
        if audit.get("synonym_hits"):
            raise SystemExit(f"disjoint_strict pre-alignment phrases hit template synonyms: {audit['synonym_hits']}")
        if float(audit.get("exact_role_positive_rate", 0.0)) > 0.0:
            raise SystemExit(
                f"disjoint_strict exact_role_positive_rate must be 0, got {audit['exact_role_positive_rate']}"
            )
        if int(audit.get("n_phrases", 0)) == 0:
            raise SystemExit("disjoint_strict produced 0 phrases after strict filtering")


def compare_to_none(summary: Mapping[str, Mapping], arm: str) -> dict:
    if "none" not in summary or arm not in summary:
        return {}
    a, b = summary["none"]["chem_ood_single"], summary[arm]["chem_ood_single"]
    return {
        "chem_ood_single_cos_delta": round(b["cosine_mean"] - a["cosine_mean"], 4),
        "chem_ood_single_mae_delta": round(b["mae_mean"] - a["mae_mean"], 5),
        "ci95_non_overlapping": bool(b["cosine_ci95"][0] > a["cosine_ci95"][1] or a["cosine_ci95"][0] > b["cosine_ci95"][1]),
    }


def _cos(y: torch.Tensor, t: torch.Tensor) -> float:
    return float(((y * t).sum(-1) / (y.norm(dim=-1) * t.norm(dim=-1)).clamp(min=1e-12)).mean())


def run(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="ChemSemanticQA output_only with contrastive pre-alignment.")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--v0-ckpt", default="checkpoints/v0/ylm_matscibert_s0.pt")
    ap.add_argument("--text-encoder", default="matscibert", choices=["matscibert", "minilm", "hash"])
    ap.add_argument("--max-mols", type=int, default=4500)
    ap.add_argument("--data-seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--prealign-epochs", type=int, default=10)
    ap.add_argument("--phrases-per-mol", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=28)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-rotations", type=int, default=32)
    ap.add_argument("--no-match-compute", action="store_true", help="Do not give the 'none' arm extra steps")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="results/chem_prealign/results.json")
    ap.add_argument("--md-out", default="results/chem_prealign/README.md")
    ap.add_argument("--profile-dir", default="", help="Optional profiling directory root (or 'on' for <out_dir>/profile)")
    ap.add_argument("--profile-trace-steps", type=int, default=20)
    args = ap.parse_args(argv)
    device = torch.device(args.device)
    t_start = time.time()

    labels = pickle.load(open(args.labels, "rb"))
    templates = all_template_texts()
    tmpl_vocab = template_vocabulary(templates)
    datasets, phrase_sets, roles_by_ds = {}, {}, {}
    union_mols: set[int] = set()
    union_text: set[str] = set()
    for ds in args.data_seeds:
        _, sp = CS.build_chem_semantic_dataset(labels, max_mols=args.max_mols, seed=ds)
        datasets[ds] = sp
        train_mols = sorted({it["mol"] for it in sp["train"]})
        held = {it["mol"] for k in ("val", *CS.EVAL_SPLITS) for it in sp[k]}
        assert not (set(train_mols) & held), "pre-alignment must use train-split molecules only"
        roles_by_ds[ds] = train_roles(labels, train_mols)
        for arm in args.arms:
            if arm != "none":
                phrase_sets[(ds, arm)] = build_phrase_items(
                    labels,
                    train_mols,
                    arm,
                    seed=ds,
                    n_phrases=args.phrases_per_mol,
                    roles_by_mol=roles_by_ds[ds],
                    template_vocab=tmpl_vocab,
                )
                union_text.update(ph for _, ph, _ in phrase_sets[(ds, arm)])
        for items in sp.values():
            union_mols.update(it["mol"] for it in items)
            union_text.update(it["question"] for it in items)

    leak_report = {}
    for (ds, arm), items in phrase_sets.items():
        unique_phrases = {ph for _, ph, _ in items}
        leaks = sorted(vocabulary_leaks(unique_phrases, templates))
        syn_hits = synonym_leaks(unique_phrases, template_vocab=tmpl_vocab)
        role_audit = audit_phrase_role_overlap(items, roles_by_ds[ds])
        audit_entry = {
            "n_phrases": len(items),
            "n_unique": len(unique_phrases),
            "shared_words": leaks,
            "synonym_hits": syn_hits,
            "exact_role_positive_rate": role_audit["exact_role_positive_rate"],
            "contains_role_rate": role_audit["contains_role_rate"],
            "exact_role_counts": role_audit["exact_role_counts"],
        }
        leak_report[f"{arm}_ds{ds}"] = audit_entry
        check_phrase_leaks(arm, audit_entry)

    sorted_mols = sorted(union_mols)
    mol_to_pool = {m: i for i, m in enumerate(sorted_mols)}
    M = len(sorted_mols)
    Z_pool = torch.zeros(M, N_MAX, dtype=torch.long)
    pos_pool = torch.zeros(M, N_MAX, 3)
    mask_pool = torch.zeros(M, N_MAX, dtype=torch.bool)
    for pi, m in enumerate(sorted_mols):
        n = len(labels[m]["numbers"])
        Z_pool[pi, :n] = torch.tensor(labels[m]["numbers"], dtype=torch.long)
        pos_pool[pi, :n] = torch.tensor(np.asarray(labels[m]["pos"]), dtype=torch.float32)
        mask_pool[pi, :n] = True
    enc = Encoder()
    if Path(args.v0_ckpt).exists():
        ck = torch.load(args.v0_ckpt, map_location="cpu", weights_only=False)
        sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
        enc.load_state_dict({k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}, strict=False)
    enc = enc.to(device).eval()
    atom_irreps = o3.Irreps(enc.irreps_out)
    with torch.no_grad():
        X_pool = torch.cat([
            enc(Z_pool[s : s + 256].to(device), pos_pool[s : s + 256].to(device), mask_pool[s : s + 256].to(device))
            for s in range(0, M, 256)
        ])
    pos_pool, mask_pool = pos_pool.to(device), mask_pool.to(device)
    t_pad, t_mask, sid, text_dim = CS.encode_questions(sorted(union_text), mode=args.text_encoder)
    t_pad, t_mask = t_pad.to(device), t_mask.to(device)

    def pack(items):
        return {
            "mol": torch.tensor([mol_to_pool[it["mol"]] for it in items], dtype=torch.long, device=device),
            "uid": torch.tensor([sid[it["question"]] for it in items], dtype=torch.long, device=device),
            "a": torch.tensor([it["a"] for it in items], dtype=torch.long, device=device),
            "target": torch.tensor(np.asarray([it["target"] for it in items], dtype=np.float32), device=device),
        }

    def pack_phrases(items):
        pm = torch.zeros(len(items), N_MAX, dtype=torch.bool)
        for k, (_, _, pos) in enumerate(items):
            pm[k, pos] = True
        return {
            "mol": torch.tensor([mol_to_pool[m] for m, _, _ in items], dtype=torch.long, device=device),
            "uid": torch.tensor([sid[ph] for _, ph, _ in items], dtype=torch.long, device=device),
            "pos_mask": pm.to(device),
        }

    runs: dict[str, dict[str, list[dict]]] = {arm: {sp: [] for sp in CS.EVAL_SPLITS} for arm in args.arms}
    ptr_acc: dict[str, list[float]] = {arm: [] for arm in args.arms}
    steps_log: dict[str, list[int]] = {arm: [] for arm in args.arms}
    out_p = Path(args.out)

    for ds in args.data_seeds:
        packed = {k: pack(v) for k, v in datasets[ds].items()}
        tr, va = packed["train"], packed["val"]
        rms = float(tr["target"].pow(2).mean().sqrt().clamp(min=1e-4))
        steps_per_ep = math.ceil(len(tr["mol"]) / args.batch_size)
        ph_packed = {arm: pack_phrases(phrase_sets[(ds, arm)]) for arm in args.arms if arm != "none"}
        n_pre_ref = max((args.prealign_epochs * math.ceil(len(p["mol"]) / args.batch_size) for p in ph_packed.values()), default=0)
        for ms in args.seeds:
            for arm in args.arms:
                torch.manual_seed(ds * 100 + ms)
                mdl = CS.YLMOptCCtxHead(text_dim, atom_irreps, d=128).to(device)
                n_steps = 0

                prof: Profiler | None = None
                if args.profile_dir:
                    p_root = (out_p.parent / "profile") if args.profile_dir == "on" else Path(args.profile_dir)
                    prof = Profiler(p_root / f"ds{ds}_ms{ms}_{arm}", device=args.device, trace_steps=args.profile_trace_steps)

                def _phase(name: str):
                    return prof.phase(name) if prof is not None else nullcontext()

                try:
                    if arm != "none":
                        ph = ph_packed[arm]
                        opt = torch.optim.AdamW(mdl.parameters(), lr=2.0e-3, weight_decay=1e-4)
                        for _ in range(args.prealign_epochs):
                            mdl.train()
                            if prof is not None:
                                prof.epoch_start()
                            perm = torch.randperm(len(ph["mol"]), device=device)
                            for s in range(0, len(perm), args.batch_size):
                                with _phase("data"):
                                    ib = perm[s : s + args.batch_size]
                                    mb, ub = ph["mol"][ib], ph["uid"][ib]
                                with _phase("forward"):
                                    _, aux = mdl(X_pool[mb], pos_pool[mb], mask_pool[mb], t_pad[ub], t_mask[ub])
                                    loss = 0.5 * sum(atom_infonce_loss(lg, ph["pos_mask"][ib]) for lg in aux["ptr_logits"])
                                with _phase("backward"):
                                    opt.zero_grad()
                                    loss.backward()
                                    torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                                with _phase("optimizer"):
                                    opt.step()
                                if prof is not None:
                                    n_b = int(len(ib))
                                    prof.step_done(tokens=n_b, samples=n_b)
                                n_steps += 1
                    extra_ep = 0
                    if arm == "none" and not args.no_match_compute:
                        extra_ep = math.ceil(n_pre_ref / steps_per_ep)
                    n_ep = args.epochs + extra_ep
                    opt = torch.optim.AdamW(mdl.parameters(), lr=2.0e-3, weight_decay=1e-4)
                    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_ep * steps_per_ep), eta_min=1e-4)
                    best, best_sd = -2.0, None
                    for _ in range(n_ep):
                        mdl.train()
                        if prof is not None:
                            prof.epoch_start()
                        perm = torch.randperm(len(tr["mol"]), device=device)
                        for s in range(0, len(perm), args.batch_size):
                            with _phase("data"):
                                ib = perm[s : s + args.batch_size]
                                mb, ub = tr["mol"][ib], tr["uid"][ib]
                            with _phase("forward"):
                                y, _ = mdl(X_pool[mb], pos_pool[mb], mask_pool[mb], t_pad[ub], t_mask[ub])
                                loss = ((y - tr["target"][ib]) / rms).pow(2).mean()  # output_only: vector MSE only
                            with _phase("backward"):
                                opt.zero_grad()
                                loss.backward()
                                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                            with _phase("optimizer"):
                                opt.step()
                                sched.step()
                            if prof is not None:
                                n_b = int(len(ib))
                                prof.step_done(tokens=n_b, samples=n_b)
                            n_steps += 1
                        mdl.eval()
                        with torch.no_grad():
                            vy, _ = mdl(X_pool[va["mol"]], pos_pool[va["mol"]], mask_pool[va["mol"]], t_pad[va["uid"]], t_mask[va["uid"]])
                        vc = _cos(vy, va["target"])
                        if vc > best:
                            best, best_sd = vc, {k: v.detach().clone() for k, v in mdl.state_dict().items()}
                finally:
                    if prof is not None:
                        prof.close()

                assert best_sd is not None
                mdl.load_state_dict(best_sd)
                mdl.eval()
                steps_log[arm].append(n_steps)
                for sp_name in CS.EVAL_SPLITS:
                    ev = CS.evaluate_o3_split(
                        lambda x, p, am, tx, tm, _m=mdl: _m(x, p, am, tx, tm)[0],
                        packed[sp_name], X_pool, pos_pool, mask_pool, t_pad, t_mask, atom_irreps,
                        n_rot=args.eval_rotations, seed=0,
                    )
                    runs[arm][sp_name].append(ev)
                # Diagnostic only: does slot-a attention land on the gold atom without pointer labels?
                ood = packed["chem_ood_single"]
                if len(ood["mol"]):
                    with torch.no_grad():
                        _, aux = mdl(X_pool[ood["mol"]], pos_pool[ood["mol"]], mask_pool[ood["mol"]], t_pad[ood["uid"]], t_mask[ood["uid"]])
                    ptr_acc[arm].append(float((aux["ptr_logits"][0].argmax(-1) == ood["a"]).float().mean()))
                print(f"[ds{ds} ms{ms} {arm}] steps={n_steps} ood_single cos={runs[arm]['chem_ood_single'][-1]['cosine']:.4f} ({time.time() - t_start:.0f}s)", flush=True)

    summary: dict[str, dict] = {}
    for arm, by_sp in runs.items():
        arm_rates = [leak_report[f"{arm}_ds{ds}"]["exact_role_positive_rate"] for ds in args.data_seeds if f"{arm}_ds{ds}" in leak_report]
        summary[arm] = {
            "total_steps_mean": float(np.mean(steps_log[arm])),
            "chem_ood_single_ptr_acc": round(float(np.mean(ptr_acc[arm])), 4) if ptr_acc[arm] else None,
            "exact_role_positive_rate_mean": round(float(np.mean(arm_rates)), 6) if arm_rates else 0.0,
        }
        for sp_name, rs in by_sp.items():
            summary[arm][sp_name] = {
                "n_runs": len(rs),
                "cosine_mean": round(float(np.mean([r["cosine"] for r in rs])), 4),
                "cosine_std": round(float(np.std([r["cosine"] for r in rs])), 4),
                "cosine_ci95": CS.bootstrap_ci([r["item_cos"] for r in rs], n_boot=1000, seed=0),
                "mae_mean": round(float(np.mean([r["mae"] for r in rs])), 5),
                "mae_std": round(float(np.std([r["mae"] for r in rs])), 5),
                "eq_err_mean": float(np.mean([r["eq_err_mean"] for r in rs])),
            }
    payload = {
        "status": "MEASURED",
        "text_encoder": args.text_encoder,
        "data_seeds": args.data_seeds,
        "model_seeds": args.seeds,
        "prealign_epochs": args.prealign_epochs,
        "finetune_epochs": args.epochs,
        "match_compute": not args.no_match_compute,
        "phrase_audit": leak_report,
        "arms": summary,
        "disjoint_vs_none": compare_to_none(summary, "disjoint"),
        "disjoint_strict_vs_none": compare_to_none(summary, "disjoint_strict"),
        "wall_seconds": round(time.time() - t_start, 1),
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    labels_md = {
        "none": "Option C, no pre-alignment (matched compute)",
        "disjoint": "Option C + disjoint-vocabulary pre-alignment (legacy, synonym-leaky)",
        "disjoint_strict": "Option C + strict disjoint pre-alignment (0 synonym & 0 exact-role overlap)",
        "task_roles": "Option C + task-role pre-alignment (leak ceiling)",
    }
    md = [
        "# ChemSemanticQA output_only with contrastive pre-alignment (`scripts/73_chem_prealign.py`)",
        "",
        f"`{len(args.data_seeds)}` data seeds x `{len(args.seeds)}` model seeds, `K={args.eval_rotations}` O(3) transforms, text encoder `{args.text_encoder}`, pre-alignment `{args.prealign_epochs}` epochs, fine-tune `{args.epochs}` epochs (output_only).",
        "",
        "| Arm | exact-role % | `chem_id_single` cos [95% CI] | `chem_ood_single` cos [95% CI] | `chem_ood_comp` cos [95% CI] | `chem_ood_single` MAE | O(3) eq err | ptr acc (diag.) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in args.arms:
        s = summary[arm]
        cells = [f"{s[k]['cosine_mean']:.4f} [{s[k]['cosine_ci95'][0]:.4f}, {s[k]['cosine_ci95'][1]:.4f}]" for k in CS.EVAL_SPLITS]
        pa = s["chem_ood_single_ptr_acc"]
        er = f"{100.0 * s['exact_role_positive_rate_mean']:.1f}%"
        md.append(f"| {labels_md[arm]} | {er} | {' | '.join(cells)} | {s['chem_ood_single']['mae_mean']:.4f} | {s['chem_ood_single']['eq_err_mean']:.2e} | {pa if pa is not None else 'n/a'} |")
    md_p = Path(args.md_out)
    md_p.parent.mkdir(parents=True, exist_ok=True)
    md_p.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md), flush=True)
    return payload


if __name__ == "__main__":
    run()
