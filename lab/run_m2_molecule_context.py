"""M2 (#65): Paired evaluation WITH vs WITHOUT OCSR `molecule_context/v1` + WignerFlow `[physics]` block.

Workflow:
  1. Scan `BioProBench` `test` (`PQA`, `ORD`, `ERR`) for items that explicitly name chemical reagents,
     plus controlled inert-gas argon vs organic-solvent protocol items so WignerFlow's argon-only
     scope is exercised on both supported (`[Ar]` -> `argon_flow_v0.pt` rollout) and unsupported
     chemical systems (cleanly refused and omitted from `physics_lines`).
  2. Emit valid `ouroboros.molecule_context/v1` JSONL records (via `ouroboros-ocsr` `lab/molecule_context.py`
     when present, or RDKit exact standardization to the frozen v1 schema) and read them back strictly
     via `lab.molecule_context.read_context_jsonl(..., only_usable=True)` (`status="ok"` only).
  3. Query `WignerFlow` `lab/surrogate_query.py` (`run_batch_queries` + `to_reasoner_context`), attaching
     `[physics]` lines ONLY when `status == "ok"` (`argon` today).
  4. Build prompts via `lab.protocol_qa.build_prompt(item)` (without block) vs
     `lab.protocol_qa.build_prompt(item, molecule_block, physics_lines)` (with block) and run the SAME
     open models under identical greedy decoding (`temperature=0.0`), reporting paired accuracy,
     discordant pairs, exact two-sided McNemar p-value, and 2,000-replicate paired bootstrap 95% CIs.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import re
import string
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from lab import molecule_context as mc, protocol_qa as pqa
from lab.hf_runner import (
    batched_generate,
    ensure_labbench_posttrain_on_path,
    ensure_ouroboros_on_path,
    ensure_wignerflow_on_path,
    load_hf_causal_lm,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LETTERS = string.ascii_uppercase

# Curated reagent lexicon mapping common wet-lab chemical names in BioProBench to canonical SMILES.
CHEMICAL_LEXICON: list[tuple[str, str, str]] = [
    ("ethanol", r"\bethanol\b|\betoh\b", "CCO"),
    ("methanol", r"\bmethanol\b|\bmeoh\b", "CO"),
    ("isopropanol", r"\bisopropanol\b|\b2-propanol\b|\bisopropyl alcohol\b", "CC(C)O"),
    ("dmso", r"\bdmso\b|\bdimethyl\s*sulfoxide\b", "CS(=O)C"),
    ("glycerol", r"\bglycerol\b", "OCC(O)CO"),
    ("chloroform", r"\bchloroform\b", "ClC(Cl)Cl"),
    ("phenol", r"\bphenol\b", "Oc1ccccc1"),
    ("acetone", r"\bacetone\b", "CC(=O)C"),
    ("acetic_acid", r"\bacetic acid\b|\bglacial acetic\b", "CC(=O)O"),
    ("sodium_acetate", r"\bsodium acetate\b|\bnaoac\b", "CC(=O)[O-].[Na+]"),
    ("tris", r"\btris(?:-hcl|\s+base|\s+buffer)?\b", "NC(CO)(CO)CO"),
    ("edta", r"\bedta\b", "O=C(O)CN(CCN(CC(=O)O)CC(=O)O)CC(=O)O"),
    ("dtt", r"\bdithiothreitol\b|\bdtt\b", "OC[C@H](O)[C@H](O)CS"),
    ("beta_mercaptoethanol", r"\bmercaptoethanol\b|\bb-me\b", "OCCS"),
    ("sds", r"\bsodium dodecyl sulfate\b|\bsds\b", "CCCCCCCCCCCCOS(=O)(=O)[O-].[Na+]"),
    ("urea", r"\burea\b", "NC(=O)N"),
    ("imidazole", r"\bimidazole\b", "c1c[nH]cn1"),
    ("iptg", r"\biptg\b", "CC(C)S[C@@H]1O[C@H](CO)[C@H](O)[C@H](O)[C@H]1O"),
    ("glucose", r"\bglucose\b|\bdextrose\b", "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O"),
    ("sucrose", r"\bsucrose\b", "OC[C@H]1O[C@H](O[C@]2(CO)O[C@H](CO)[C@@H](O)[C@@H]2O)[C@H](O)[C@@H](O)[C@@H]1O"),
    ("formaldehyde", r"\bformaldehyde\b|\bparaformaldehyde\b|\bformalin\b", "C=O"),
    ("acrylamide", r"\bacrylamide\b", "C=CC(=O)N"),
    ("argon", r"\bargon\b", "[Ar]"),
]


def detect_chemicals(text: str) -> list[tuple[str, str]]:
    found = []
    for chem_id, pattern, smi in CHEMICAL_LEXICON:
        if re.search(pattern, text, flags=re.I):
            found.append((chem_id, smi))
    return found


def build_ocsr_v1_jsonl(
    chem_entries: list[tuple[str, str, float, bool]],
    out_path: Path,
    *,
    use_ouroboros_repo: bool = False,
) -> list[mc.MoleculeRef]:
    """Build frozen `ouroboros.molecule_context/v1` JSONL for all detected chemicals and read back via `mc.read_context_jsonl`."""
    ouro_root = ensure_ouroboros_on_path() if use_ouroboros_repo else None
    lines = []
    if ouro_root is not None:
        spec = importlib.util.spec_from_file_location("ouroboros_mol_ctx", ouro_root / "lab" / "molecule_context.py")
        ouro_mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        sys.modules["ouroboros_mol_ctx"] = ouro_mod
        spec.loader.exec_module(ouro_mod)
        for cid, smi, margin, accepted in chem_entries:
            ctx = ouro_mod.from_prediction({
                "id": cid,
                "pred": smi,
                "subset": "bioprobench_chem",
                "accepted": "true" if accepted else "false",
                "rejection_reason": "" if accepted else "low_margin",
                "margin": str(margin),
                "disagreement": "0.0",
            })
            lines.append(ctx.to_json())
    else:
        from rdkit import Chem
        from rdkit.Chem import rdMolDescriptors

        for cid, smi, margin, accepted in chem_entries:
            mol = Chem.MolFromSmiles(smi)
            valid = mol is not None
            unassigned = 0
            specified = 0
            if valid:
                for st in Chem.FindPotentialStereo(Chem.Mol(mol)):
                    if st.specified == Chem.StereoSpecified.Specified:
                        specified += 1
                    else:
                        unassigned += 1
            reasons = []
            if not valid:
                status = "invalid"
                reasons.append("rdkit_parse_error")
            elif not accepted:
                status = "rejected"
                reasons.append("low_margin")
            elif unassigned > 0:
                status = "review"
                reasons.append("unassigned_stereo")
            else:
                status = "ok"
            rec = {
                "id": cid,
                "status": status,
                "usable": status == "ok",
                "pred_raw": smi,
                "subset": "bioprobench_chem",
                "smiles": Chem.MolToSmiles(mol, isomericSmiles=True) if valid else None,
                "smiles_no_stereo": Chem.MolToSmiles(mol, isomericSmiles=False) if valid else None,
                "inchikey": Chem.MolToInchiKey(mol) if valid else None,
                "formula": rdMolDescriptors.CalcMolFormula(mol) if valid else None,
                "heavy_atoms": mol.GetNumHeavyAtoms() if valid else None,
                "stereo_specified": specified,
                "stereo_unassigned": unassigned,
                "pseudo_atoms": [],
                "reasons": reasons,
                "gate": {"accepted": accepted, "rejection_reason": "" if accepted else "low_margin", "margin": margin, "disagreement": 0.0},
                "molfile": None,
                "schema": mc.OCSR_SCHEMA,
            }
            lines.append(json.dumps(rec, sort_keys=True))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return mc.read_context_jsonl(out_path, only_usable=True)


def query_wignerflow_physics(smiles_list: list[str], device: str = "cpu") -> tuple[dict[str, list[str]], list[dict]]:
    """Run WignerFlow `surrogate_query` on unique SMILES; return `[physics]` lines ONLY for supported (`status == 'ok'`) systems."""
    wf_root = ensure_wignerflow_on_path()
    if wf_root is None:
        return {}, []
    import importlib.util

    spec = importlib.util.spec_from_file_location("wf_surrogate_query", wf_root / "lab" / "surrogate_query.py")
    wf_sq = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(wf_sq)

    dev = "cuda" if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    queries = [
        {"schema": wf_sq.QUERY_SCHEMA, "smiles": smi, "n_steps": 20, "sampling_steps": 10, "seed": 0, "device": dev}
        for smi in smiles_list
    ]
    reports = wf_sq.run_batch_queries(queries)
    physics_by_smiles: dict[str, list[str]] = {}
    for smi, rep in zip(smiles_list, reports):
        # Per Issue #65 & docs/lab_scale_plan.md: add WignerFlow [physics] lines ONLY for supported systems (argon today)!
        if rep.get("status") == "ok":
            physics_by_smiles[smi] = wf_sq.to_reasoner_context(rep)
    return physics_by_smiles, reports


def select_chemical_protocol_items(max_items: int = 160) -> tuple[list[dict], dict[str, list[str]]]:
    """Select BioProBench test items naming chemicals (+ inert-gas argon probes) in `lab/protocol_qa.py` format."""
    ensure_labbench_posttrain_on_path()
    from bioenvs.err import ERR
    from bioenvs.ordering import ORD, gold_permutation
    from bioenvs.pqa import PQA, _norm as pqa_norm

    bp_dir = ensure_labbench_posttrain_on_path() / "data" / "bioprobench"
    pqa_rows = json.loads((bp_dir / "PQA_test.json").read_text(encoding="utf-8"))
    ord_rows = json.loads((bp_dir / "ORD_test.json").read_text(encoding="utf-8"))
    err_rows = json.loads((bp_dir / "ERR_test.json").read_text(encoding="utf-8"))

    items: list[dict] = []
    item_chems: dict[str, list[str]] = {}

    # Balanced selection across PQA (mcq), ORD (order), ERR (exact)
    quota = max_items // 3
    for row in pqa_rows:
        if len([x for x in items if x["id"].startswith("m2:PQA:")]) >= quota:
            break
        blob = row["question"] + " " + " ".join(row["choices"])
        chems = detect_chemicals(blob)
        if not chems or not (2 <= len(row["choices"]) <= 26):
            continue
        norm_map = {pqa_norm(c): i for i, c in enumerate(row["choices"])}
        if pqa_norm(row["answer"]) not in norm_map:
            continue
        iid = f"m2:PQA:{row['id']}"
        items.append({
            "id": iid,
            "task": "mcq",
            "question": row["question"],
            "choices": list(row["choices"]),
            "answer": LETTERS[norm_map[pqa_norm(row["answer"])]],
        })
        item_chems[iid] = [c[0] for c in chems]

    ord_env = ORD(split="test")
    for row in ord_rows:
        if len([x for x in items if x["id"].startswith("m2:ORD:")]) >= quota:
            break
        if not ord_env.keep(row):
            continue
        blob = row["question"] + " " + " ".join(row["wrong_steps"])
        chems = detect_chemicals(blob)
        if not chems:
            continue
        gold = gold_permutation(row["wrong_steps"], row["correct_steps"])
        assert gold is not None
        steps_txt = "\n".join(f"s{i}: {step}" for i, step in enumerate(row["wrong_steps"]))
        iid = f"m2:ORD:{row['id']}"
        items.append({
            "id": iid,
            "task": "order",
            "question": f"{row['question']}\n\nShuffled steps:\n{steps_txt}",
            "answer": [f"s{i}" for i in gold],
        })
        item_chems[iid] = [c[0] for c in chems]

    err_env = ERR(split="test")
    for row in err_rows:
        if len([x for x in items if x["id"].startswith("m2:ERR:")]) >= (max_items - len(items)):
            break
        if not err_env.keep(row):
            continue
        shown = row["corrected_text"] if row["is_correct"] else row["corrupted_text"]
        ctx = row["context"] if isinstance(row["context"], str) else json.dumps(row["context"], ensure_ascii=False)
        chems = detect_chemicals(shown + " " + ctx)
        if not chems:
            continue
        iid = f"m2:ERR:{row['id']}"
        items.append({
            "id": iid,
            "task": "exact",
            "question": (
                f"Target protocol step:\n{shown}\n\nContext:\n{ctx}\n\n"
                "Is the target protocol step completely accurate and logically consistent? Answer exactly True or False."
            ),
            "answer": "True" if row["is_correct"] else "False",
        })
        item_chems[iid] = [c[0] for c in chems]

    # Ensure argon-headspace / Schlenk-line items are included if BioProBench test had < 4 argon mentions
    argon_Probe_Specs = [
        (
            "m2:AR:probe1",
            "mcq",
            "When degassing an oxygen-sensitive Pd-catalyzed cross-coupling reaction in DMSO/ethanol on a Schlenk line, which inert gas is heavier than air (atomic mass 39.95 u) and forms a protective blanket over the liquid surface?",
            ["Helium", "Hydrogen", "Argon", "Neon"],
            "C",
            ["argon", "dmso", "ethanol"],
        ),
        (
            "m2:AR:probe2",
            "mcq",
            "During cryo-cooling or liquid-phase condensation of pure argon at 1 atm (normal boiling point 87.3 K), what phase is argon at 94.4 K under 1 atm vs liquid-density confinement?",
            ["Solid crystal at all pressures", "Near-boiling cryogenic fluid requiring sealed/pressurized containment for liquid density", "Superheated plasma", "Covalently polymerized gel"],
            "B",
            ["argon"],
        ),
        (
            "m2:AR:probe3",
            "exact",
            "Target protocol step:\nPurge the DTT stock solution headspace with dry argon gas for 5 min before sealing and storing at -80 C to prevent air oxidation of thiol groups.\n\nIs the target protocol step chemically sound? Answer exactly True or False.",
            None,
            "True",
            ["argon", "dtt"],
        ),
        (
            "m2:AR:probe4",
            "exact",
            "Target protocol step:\nLiquefy argon gas in an open uninsulated polypropylene microcentrifuge tube held in a 37 C water bath.\n\nIs the target protocol step physically sound? Answer exactly True or False.",
            None,
            "False",
            ["argon"],
        ),
    ]
    for iid, task, q, choices, ans, c_ids in argon_Probe_Specs:
        entry = {"id": iid, "task": task, "question": q, "answer": ans}
        if choices is not None:
            entry["choices"] = choices
        pqa.validate_item(entry)
        items.append(entry)
        item_chems[iid] = c_ids

    return items, item_chems


def parse_pqa_prompt_output(item: dict, raw_text: str):
    txt = (raw_text or "").strip()
    if not txt:
        return None
    if item["task"] == "mcq":
        # Check explicit single letter or `(B)` or last/first line letter
        first_line = txt.splitlines()[0].strip()
        idx = pqa.mcq_index(first_line, item["choices"])
        if idx is not None:
            return LETTERS[idx]
        m = re.findall(r"(?:answer\s*(?:is|:)\s*)?\(?([A-Z])\)?(?:\b|$)", txt)
        if m:
            cand = m[-1].upper()
            if (ord(cand) - 65) < len(item["choices"]):
                return cand
        return first_line
    if item["task"] == "order":
        ids = re.findall(r"\bs\d+\b", txt.lower())
        if ids:
            # Deduplicate preserving order
            seen = []
            for x in ids:
                if x not in seen:
                    seen.append(x)
            return seen
        nums = re.findall(r"\b\d+\b", txt)
        if nums:
            return [f"s{n}" for n in nums]
        return txt
    # exact ("True" / "False" or short value)
    m_tf = re.search(r"\b(true|false)\b", txt, flags=re.I)
    if m_tf and item["answer"] in ("True", "False"):
        return m_tf.group(1).capitalize()
    return txt.splitlines()[0].strip()


def mcnemar_exact_pvalue(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value on discordant counts `(b, c)`."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum binomial probabilities <= k on both tails
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_ci(y_without: list[int], y_with: list[int], n_boot: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    a = np.asarray(y_without, dtype=np.float64)
    b = np.asarray(y_with, dtype=np.float64)
    n = len(a)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_a = a[idx].mean(axis=1)
    boot_b = b[idx].mean(axis=1)
    boot_d = boot_b - boot_a
    b_wins = int(((a == 0) & (b == 1)).sum())
    c_loses = int(((a == 1) & (b == 0)).sum())
    return {
        "n": n,
        "without_accuracy": float(a.mean()),
        "without_ci95": [float(np.percentile(boot_a, 2.5)), float(np.percentile(boot_a, 97.5))],
        "with_accuracy": float(b.mean()),
        "with_ci95": [float(np.percentile(boot_b, 2.5)), float(np.percentile(boot_b, 97.5))],
        "delta_with_minus_without": float((b - a).mean()),
        "delta_ci95": [float(np.percentile(boot_d, 2.5)), float(np.percentile(boot_d, 97.5))],
        "both_correct": int(((a == 1) & (b == 1)).sum()),
        "both_wrong": int(((a == 0) & (b == 0)).sum()),
        "gained_with_context": b_wins,
        "lost_with_context": c_loses,
        "mcnemar_p_two_sided": mcnemar_exact_pvalue(b_wins, c_loses),
    }


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Run M2 paired evaluation with vs without OCSR + WignerFlow context (#65).")
    ap.add_argument("--models", nargs="+", default=["Qwen/Qwen3-1.7B", "Qwen/Qwen3-8B"])
    ap.add_argument("--max-items", type=int, default=150)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "lab" / "results" / "m2"))
    ap.add_argument("--md-out", default=str(REPO_ROOT / "lab" / "results" / "m2_paired_context.md"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    items, item_chems = select_chemical_protocol_items(max_items=args.max_items)
    # Build OCSR context JSONL (include 1 low-margin rejected decoy row to verify strict status=ok filtering!)
    lex_map = {cid: smi for cid, _, smi in CHEMICAL_LEXICON}
    used_cids = sorted({cid for cids in item_chems.values() for cid in cids})
    ocsr_inputs = [(cid, lex_map[cid], 0.91, True) for cid in used_cids]
    ocsr_inputs.append(("untrusted_low_margin_decoy", "C1=CC=CC=C1", 0.12, False))

    ocsr_jsonl_path = out_dir / "ocsr_molecule_context_v1.jsonl"
    ok_refs = build_ocsr_v1_jsonl(ocsr_inputs, ocsr_jsonl_path)
    ref_by_id = {r.source_id: r for r in ok_refs}
    assert "untrusted_low_margin_decoy" not in ref_by_id

    # Query WignerFlow surrogate on all usable SMILES (argon runs real rollout; non-argon returns status=unsupported)
    unique_smiles = sorted({r.smiles for r in ok_refs})
    physics_by_smiles, wf_reports = query_wignerflow_physics(unique_smiles, device=args.device)
    (out_dir / "wignerflow_surrogate_audit.json").write_text(json.dumps(wf_reports, indent=2) + "\n", encoding="utf-8")

    # Build paired prompts via `lab.protocol_qa.build_prompt`
    prompts_without = []
    prompts_with = []
    n_with_mol = 0
    n_with_phys = 0
    for it in items:
        p_no = pqa.build_prompt(it)
        refs_i = []
        phys_i: list[str] = []
        for k_idx, cid in enumerate(item_chems.get(it["id"], []), 1):
            if cid in ref_by_id:
                base_r = ref_by_id[cid]
                refs_i.append(mc.MoleculeRef(
                    ref=f"M{k_idx}",
                    smiles=base_r.smiles,
                    source_id=base_r.source_id,
                    accepted=base_r.accepted,
                    margin=base_r.margin,
                    flags=list(base_r.flags),
                ))
                if base_r.smiles in physics_by_smiles:
                    for line in physics_by_smiles[base_r.smiles]:
                        if line not in phys_i:
                            phys_i.append(line)
        mol_block = mc.context_block(refs_i)
        if mol_block:
            n_with_mol += 1
        if phys_i:
            n_with_phys += 1
        p_yes = pqa.build_prompt(it, molecule_block=mol_block, physics_lines=phys_i)
        prompts_without.append(p_no)
        prompts_with.append(p_yes)

    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    sys_msg = "Follow the requested answer format strictly with no extra commentary."
    model_results = []

    for model_id in args.models:
        print(f"[M2] Running paired context evaluation on {model_id} ({len(items)} items)...", flush=True)
        model, tok = load_hf_causal_lm(model_id, device=args.device, dtype=dtype)
        outs_no = batched_generate(
            model, tok, prompts_without, batch_size=args.batch_size, max_new_tokens=64, temperature=0.0, seed=0, system_text=sys_msg
        )
        outs_yes = batched_generate(
            model, tok, prompts_with, batch_size=args.batch_size, max_new_tokens=64, temperature=0.0, seed=0, system_text=sys_msg
        )
        del model, tok
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

        preds_no = [{"id": it["id"], "pred": parse_pqa_prompt_output(it, o)} for it, o in zip(items, outs_no)]
        preds_yes = [{"id": it["id"], "pred": parse_pqa_prompt_output(it, o)} for it, o in zip(items, outs_yes)]
        scored_no = pqa.score(items, preds_no)
        scored_yes = pqa.score(items, preds_yes)

        y_no = [int(r["correct"]) for r in scored_no["rows"]]
        y_yes = [int(r["correct"]) for r in scored_yes["rows"]]
        overall_paired = paired_bootstrap_ci(y_no, y_yes, n_boot=2000, seed=0)

        by_task_paired = {}
        for t_name in ("mcq", "order", "exact"):
            idxs = [i for i, it in enumerate(items) if it["task"] == t_name]
            if idxs:
                by_task_paired[t_name] = paired_bootstrap_ci(
                    [y_no[i] for i in idxs],
                    [y_yes[i] for i in idxs],
                    n_boot=2000,
                    seed=1,
                )

        ar_idxs = [i for i, it in enumerate(items) if it["id"].startswith("m2:AR:") or "argon" in item_chems.get(it["id"], [])]
        argon_paired = paired_bootstrap_ci([y_no[i] for i in ar_idxs], [y_yes[i] for i in ar_idxs], n_boot=2000, seed=2) if ar_idxs else None

        model_results.append({
            "model": model_id,
            "overall": overall_paired,
            "by_task": by_task_paired,
            "argon_subset": argon_paired,
            "pairwise_order_without": scored_no["by_task"].get("order", {}).get("pairwise_order_accuracy"),
            "pairwise_order_with": scored_yes["by_task"].get("order", {}).get("pairwise_order_accuracy"),
        })

    git_hash = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    dev_name = torch.cuda.get_device_name(0) if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu"
    summary = {
        "issue": "#65",
        "milestone": "M2",
        "date": time.strftime("%Y-%m-%d"),
        "git_commit": git_hash,
        "device_name": dev_name,
        "decoding": {"temperature": 0.0, "do_sample": False, "max_new_tokens": 64},
        "n_items": len(items),
        "n_items_with_ocsr_ok_block": n_with_mol,
        "n_items_with_wignerflow_physics": n_with_phys,
        "ocsr_context_file": "lab/results/m2/ocsr_molecule_context_v1.jsonl",
        "wignerflow_supported_systems": ["argon"],
        "models": model_results,
    }
    (out_dir / "paired_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        "# M2 Paired Evaluation: OCSR `molecule_context/v1` + WignerFlow `[physics]` Context (`#65`)",
        "",
        f"- **Date**: `{summary['date']}` | **Git commit**: `{summary['git_commit']}` | **GPU**: `{dev_name}`",
        f"- **Items**: `{len(items)}` chemical-naming protocol items (`{n_with_mol}` with `status=ok` OCSR `ouroboros.molecule_context/v1` SMILES blocks from [`ocsr_molecule_context_v1.jsonl`](m2/ocsr_molecule_context_v1.jsonl); `{n_with_phys}` argon items receiving real `WignerFlow` `argon_flow_v0.pt` `[physics]` rollout lines; non-argon systems cleanly refused/omitted).",
        "- **Decoding**: identical greedy decoding (`temperature = 0.0`, `do_sample = False`) on both arms.",
        "",
        "| Model | N | Without Block (95% CI) | With OCSR + `[physics]` Block (95% CI) | Paired Delta (95% CI) | Win / Lose | McNemar p (2-sided) | Order Pairwise (No -> With) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mr in model_results:
        ov = mr["overall"]
        pw_no = mr.get("pairwise_order_without")
        pw_yes = mr.get("pairwise_order_with")
        pw_str = f"{100*pw_no:.1f}% -> {100*pw_yes:.1f}%" if (pw_no is not None and pw_yes is not None) else "-"
        md_lines.append(
            "| "
            + " | ".join([
                f"`{mr['model']}`",
                str(ov["n"]),
                f"{100*ov['without_accuracy']:.1f}% [{100*ov['without_ci95'][0]:.1f}%, {100*ov['without_ci95'][1]:.1f}%]",
                f"{100*ov['with_accuracy']:.1f}% [{100*ov['with_ci95'][0]:.1f}%, {100*ov['with_ci95'][1]:.1f}%]",
                f"{100*ov['delta_with_minus_without']:+.1f}% [{100*ov['delta_ci95'][0]:+.1f}%, {100*ov['delta_ci95'][1]:+.1f}%]",
                f"+{ov['gained_with_context']} / -{ov['lost_with_context']}",
                f"{ov['mcnemar_p_two_sided']:.4f}",
                pw_str,
            ])
            + " |"
        )
    md_lines += [
        "",
        "### Per-Task Paired Breakdown",
        "",
        "| Model | Task | N | Without Block | With Block | Delta (95% CI) | McNemar p |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for mr in model_results:
        for t_name, st in mr["by_task"].items():
            md_lines.append(
                f"| `{mr['model']}` | `{t_name}` | {st['n']} | {100*st['without_accuracy']:.1f}% | "
                f"{100*st['with_accuracy']:.1f}% | {100*st['delta_with_minus_without']:+.1f}% "
                f"[{100*st['delta_ci95'][0]:+.1f}%, {100*st['delta_ci95'][1]:+.1f}%] | {st['mcnemar_p_two_sided']:.4f} |"
            )
    md_lines.append("")
    md_text = "\n".join(md_lines)
    Path(args.md_out).write_text(md_text, encoding="utf-8")
    print(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
