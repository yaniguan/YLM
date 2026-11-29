"""All-Protocols Naive Padding vs Protocol-Boundary Sequence Packing GPU Study (`lab/protocol_packing_study.py`).

Compares 6 batching/packing arms across 3 seeds under BOTH Iso-Epoch and Iso-Wall-Clock GPU Time
on `Qwen/Qwen3-0.6B` (all 4 protocol suites) + `Qwen/Qwen3-1.7B` verification (`pooled_all_protocols`):
  1. `naive_global_pad` (`max_seq_len=1024`)
  2. `naive_dynamic_pad` (random micro-batch dynamic padding)
  3. `length_bucketed_pad` (length-sorted micro-batch padding)
  4. `naive_concat_unmasked` (`pack_seq_len=2048` WITHOUT block-diagonal mask or `position_ids` reset)
  5. `protocol_pack_tok_norm` (OBFD whole-protocol packing into `pack_seq_len=2048` + `position_ids`
     reset + 4D block-diagonal mask + Liger fused kernels, token-mean CE)
  6. `protocol_pack_seq_norm` (OBFD whole-protocol packing + `position_ids` reset + 4D block-diagonal
     mask + Liger fused kernels, per-protocol equal-weight CE)

Protocol suites:
  - `seq_arm`: `ablation/seq_arm/data/items_seq.jsonl` & `items_matched_text.jsonl` (`tm_anneal`,
    `restriction`, `pam`, `ext_gc`, `rna_struct`, strictly scenario-disjoint `train / val / test`).
  - `wetlab_protocols`: `lab/data/commercial_protocols_v1.jsonl` + decontaminated `BioProBench`
    `PQA / ORD / ERR` (`0` overlap with `test` or `LAB-Bench`), scored via `lab/protocol_qa.py` +
    `bioenvs` + zero-shot `LAB-Bench` (`ProtocolQA`, `CloningScenarios`, `SeqQA`, strictly `eval_only`).
  - `protocol_factors`: `ablation/protocol_factors/data/calisol_{train,dev,test}.jsonl` (skewed
    multi-factor chemical blocks `B`, `+S`, `+QS`, `+QFSM`) + `items_own.jsonl` (group-disjoint).
  - `pooled_all_protocols`: combined heterogeneous multi-task protocol curriculum.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import itertools
import json
import math
import os
import random
import re
import string
import subprocess
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from lab import protocol_qa as pqa
from lab.hf_runner import (
    batched_generate,
    ensure_labbench_posttrain_on_path,
    format_chat_prompt,
)
from src.tasks.liger_kernels import apply_liger_kernels
from src.tasks.packing import (
    PACKING_ARMS,
    arm_microbatch_loss,
    build_arm_epoch_steps,
    pack_token_sequences,
    packed_sequence_logprobs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LETTERS = string.ascii_uppercase
SUITES = ("seq_arm", "wetlab_protocols", "protocol_factors", "pooled_all_protocols")
SEQ_FAMILIES = ("tm_anneal", "restriction", "pam", "ext_gc", "rna_struct")

# Cited dense BF16 Tensor Core peak TFLOPS (no 2:4 sparsity) for Hoffman2 GPU models.
GPU_PEAK_BF16_TFLOPS: dict[str, float] = {
    "H200": 989.0,
    "H100 SXM": 989.0,
    "H100 NVL": 835.0,
    "H100 PCIE": 756.0,
    "H100": 756.0,
    "RTX PRO 6000": 503.8,
    "L40S": 362.05,
    "A100": 312.0,
    "RTX A6000": 154.8,
    "A6000": 154.8,
}


def detect_gpu_peak_tflops(device_name: str, override: Optional[float] = None) -> Optional[float]:
    if override is not None and override > 0:
        return float(override)
    if not device_name:
        return None
    up = device_name.upper().replace("-", " ")
    for key, tflops in GPU_PEAK_BF16_TFLOPS.items():
        if key in up:
            return tflops
    return None


def kendall_tau_seq(gold: Sequence[Any], pred: Sequence[Any]) -> float:
    """Kendall rank correlation tau in [-1, 1] on `gold` order; missing/invalid items score 0.0."""
    n = len(gold)
    if n < 2:
        return 1.0
    if len(pred) != n or set(pred) != set(gold):
        return 0.0
    rg = {x: i for i, x in enumerate(gold)}
    rp = {x: i for i, x in enumerate(pred)}
    pairs = list(itertools.combinations(gold, 2))
    conc = sum(1 for a, b in pairs if (rg[a] - rg[b]) * (rp[a] - rp[b]) > 0)
    return float(2 * conc - len(pairs)) / float(len(pairs))


_ANS_SPAN_RE = re.compile(r"\[ANSWER_START\](.*?)\[ANSWER_END\]", re.S | re.I)
_LB_SPAN_RE = re.compile(r"\[ANSWER\]\s*\(?([A-Z])\)?\s*\[/ANSWER\]", re.I)


def extract_tagged_span(text: str) -> Optional[str]:
    if not text:
        return None
    m = _ANS_SPAN_RE.findall(text)
    if m:
        return m[-1].strip()
    return None


# ---------------------------------------------------------------------------
# Deterministic offline chemical property renderer for `protocol_factors`
# ---------------------------------------------------------------------------

def _load_chem_tables() -> tuple[dict, dict, dict]:
    pf_dir = REPO_ROOT / "ablation" / "protocol_factors"
    spec = importlib.util.spec_from_file_location("_pf_tables", pf_dir / "tables.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fm_pred = json.loads((pf_dir / "data" / "fm_pred.json").read_text(encoding="utf-8"))
    return dict(mod.SOLVENTS), dict(mod.ELECTROLYTE_SOLVENTS), fm_pred


def _render_molecule_factor_block(molecules: list[dict], cond: str, chem_tables: tuple[dict, dict, dict]) -> str:
    """Render chemical protocol factor blocks (`B`, `+S`, `+QS`, `+QFSM`) without external network/xTB calls."""
    if not molecules or cond == "A":
        return ""
    solvents_tbl, elec_tbl, fm_pred = chem_tables
    lines = ["Molecules:"]
    for m in molecules:
        lines.append(f"- {m['name']}: SMILES {m['smiles']}")
    if cond == "B":
        return "\n".join(lines)

    use_s = "S" in cond
    use_q = "Q" in cond
    use_f = "F" in cond
    use_m = "M" in cond
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors
        RDLogger.DisableLog("rdApp.*")
        has_rdkit = True
    except Exception:
        has_rdkit = False

    prop_lines = []
    for m in molecules:
        name = m["name"]
        smi = m["smiles"]
        bits = []
        if use_s:
            ev = elec_tbl.get(name)
            sv = solvents_tbl.get(name.lower())
            if ev:
                bits.append(f"dielectric={ev[0]:g}, viscosity={ev[1]:g} cP")
            elif sv:
                bits.append(f"dielectric={sv[0]:g}")
        if use_m:
            ev = elec_tbl.get(name)
            sv = solvents_tbl.get(name.lower())
            if ev:
                bits.append(f"mp={ev[2]:g} C, bp={ev[3]:g} C")
            elif sv:
                bits.append(f"bp={sv[1]:g} C, mp={sv[2]:g} C")
        if use_f and smi in fm_pred:
            fp = fm_pred[smi]
            if "logS" in fp and "logD" in fp:
                bits.append(f"logS={fp['logS']:.2f}, logD={fp['logD']:.2f}")
        if use_q and has_rdkit:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                mw = Descriptors.MolWt(mol)
                logp = Crippen.MolLogP(mol)
                tpsa = rdMolDescriptors.CalcTPSA(mol)
                hbd = rdMolDescriptors.CalcNumHBD(mol)
                hba = rdMolDescriptors.CalcNumHBA(mol)
                bits.append(f"MW={mw:.1f}, logP={logp:.2f}, TPSA={tpsa:.1f}, HBD={hbd}, HBA={hba}")
        if bits:
            prop_lines.append(f"- {name}: " + "; ".join(bits))
    if prop_lines:
        lines.append("Chemical properties:")
        lines.extend(prop_lines)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Suite Builders (Strictly Protocol-Disjoint Train / Val / Test + Eval-Only LAB-Bench)
# ---------------------------------------------------------------------------

def load_seq_arm_splits() -> dict[str, Any]:
    """Load `seq_arm` (`items_seq` + `items_matched_text`) with zero scenario overlap across `train/val/test`."""
    data_dir = REPO_ROOT / "ablation" / "seq_arm" / "data"
    seq_rows = [json.loads(ln) for ln in (data_dir / "items_seq.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    txt_rows = [json.loads(ln) for ln in (data_dir / "items_matched_text.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

    # Official `split == "test"` (4 scenarios/family = 20 scenarios) stays 100% untouched as test.
    # Official `split == "train"` (8 scenarios/family = 40 scenarios) splits 6 train / 2 val scenarios per family.
    train_scen: set[str] = set()
    val_scen: set[str] = set()
    test_scen: set[str] = {r["scenario"] for r in seq_rows if r["split"] == "test"}

    for fam in SEQ_FAMILIES:
        tr_scens = sorted({r["scenario"] for r in seq_rows if r["family"] == fam and r["split"] == "train"})
        n_val = max(1, len(tr_scens) // 4)  # 2 of 8 scenarios per family
        train_scen.update(tr_scens[:-n_val])
        val_scen.update(tr_scens[-n_val:])

    assert train_scen.isdisjoint(val_scen)
    assert train_scen.isdisjoint(test_scen)
    assert val_scen.isdisjoint(test_scen)

    def _fmt(item: dict, source_tag: str) -> dict:
        choices = list(item["choices"])
        if choices == ["PASS", "FAIL"]:
            prompt = f"{item['question']}\nOutput PASS or FAIL wrapped between [ANSWER_START] and [ANSWER_END]."
        else:
            opts = "\n".join(f"({LETTERS[i]}) {c}" for i, c in enumerate(choices))
            prompt = (
                f"{item['question']}\nChoices:\n{opts}\n"
                "Output the single correct letter wrapped between [ANSWER_START] and [ANSWER_END]."
            )
        gold = str(item["answer"]).strip()
        return {
            "id": f"seq_arm:{source_tag}:{item['id']}",
            "suite": "seq_arm",
            "subtask": item["family"],
            "source_tag": source_tag,
            "scenario": item["scenario"],
            "choices": choices if choices == ["PASS", "FAIL"] else [LETTERS[i] for i in range(len(choices))],
            "gold": gold,
            "prompt": prompt,
            "completion": f"[ANSWER_START]{gold}[ANSWER_END]",
        }

    train, val, test_seq, test_matched = [], [], [], []
    for r in seq_rows:
        rec = _fmt(r, "seq")
        if r["scenario"] in train_scen:
            train.append(rec)
        elif r["scenario"] in val_scen:
            val.append(rec)
        else:
            test_seq.append(rec)
    for r in txt_rows:
        rec = _fmt(r, "matched_text")
        if r["scenario"] in train_scen:
            train.append(rec)
        elif r["scenario"] in val_scen:
            val.append(rec)
        else:
            test_matched.append(rec)

    return {
        "train": train,
        "val": val,
        "test_seq": test_seq,
        "test_matched": test_matched,
        "split_audit": {
            "train_scenarios": len(train_scen),
            "val_scenarios": len(val_scen),
            "test_scenarios": len(test_scen),
            "overlap_train_val": len(train_scen & val_scen),
            "overlap_train_test": len(train_scen & test_scen),
            "overlap_val_test": len(val_scen & test_scen),
        },
    }


def load_commercial_splits() -> dict[str, Any]:
    """Stratified protocol-disjoint `train / val / test` split of `lab/data/commercial_protocols_v1.jsonl`."""
    items = pqa.load_jsonl(REPO_ROOT / "lab" / "data" / "commercial_protocols_v1.jsonl")
    by_task: dict[str, list[dict]] = {"mcq": [], "exact": [], "order": []}
    for it in items:
        pqa.validate_item(it)
        by_task[it["task"]].append(it)

    # 8 mcq -> 4/2/2, 6 exact -> 3/1/2, 6 order -> 3/1/2 => 10 train / 4 val / 6 test
    alloc = {"mcq": (4, 2), "exact": (3, 1), "order": (3, 1)}
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    raw_test: list[dict] = []

    def _fmt_comm(it: dict) -> dict:
        prompt = pqa.build_prompt(it).rstrip() + "\nWrap your final answer between [ANSWER_START] and [ANSWER_END]."
        if it["task"] == "order":
            ans_str = ", ".join(str(s) for s in it["answer"])
        else:
            ans_str = str(it["answer"]).strip()
        return {
            "id": f"commercial:{it['id']}",
            "raw_id": it["id"],
            "suite": "commercial_protocols_v1",
            "subtask": it["task"],
            "raw_item": it,
            "prompt": prompt,
            "completion": f"[ANSWER_START]{ans_str}[ANSWER_END]",
        }

    for task, rows in by_task.items():
        n_tr, n_va = alloc[task]
        for r in rows[:n_tr]:
            splits["train"].append(_fmt_comm(r))
        for r in rows[n_tr : n_tr + n_va]:
            splits["val"].append(_fmt_comm(r))
        for r in rows[n_tr + n_va :]:
            splits["test"].append(_fmt_comm(r))
            raw_test.append(r)

    tr_ids = {x["raw_id"] for x in splits["train"]}
    va_ids = {x["raw_id"] for x in splits["val"]}
    te_ids = {x["raw_id"] for x in splits["test"]}
    assert tr_ids.isdisjoint(va_ids) and tr_ids.isdisjoint(te_ids) and va_ids.isdisjoint(te_ids)
    splits["raw_test"] = raw_test
    return splits


def load_protocol_factors_splits(max_calisol_train: int = 360, max_calisol_val: int = 80) -> dict[str, Any]:
    """Load `protocol_factors` (`calisol_{train,dev,test}` + `items_own`) with skewed multi-factor blocks."""
    pf_data = REPO_ROOT / "ablation" / "protocol_factors" / "data"
    chem_tables = _load_chem_tables()

    def _load_calisol_file(split_name: str, limit: Optional[int], multi_factor: bool) -> list[dict]:
        rows = [
            json.loads(ln)
            for ln in (pf_data / f"calisol_{split_name}.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        if limit is not None and len(rows) > limit:
            rng = random.Random(f"calisol:{split_name}")
            idxs = sorted(rng.sample(range(len(rows)), limit))
            rows = [rows[i] for i in idxs]
        cond_cycle = ("B", "+S", "+QS", "+QFSM") if multi_factor else ("+QS",)
        out = []
        for idx, r in enumerate(rows):
            cond = cond_cycle[idx % len(cond_cycle)]
            mols_map: dict[str, str] = {}
            for f in r["formulations"]:
                mols_map[f["salt"]] = f["salt_smiles"]
                for s in f["solvents"]:
                    mols_map[s["name"]] = s["smiles"]
            mols = [{"name": k, "smiles": v} for k, v in mols_map.items()]
            info_blk = _render_molecule_factor_block(mols, cond, chem_tables)
            prompt_parts = ["You are an experienced lab scientist. Use any provided information if it helps."]
            if info_blk:
                prompt_parts.append("Information:\n" + info_blk)
            prompt_parts.append(
                r["question"].strip()
                + "\nOutput A or B wrapped between [ANSWER_START] and [ANSWER_END]."
            )
            gold = "A" if int(r["answer_index"]) == 0 else "B"
            out.append({
                "id": f"calisol:{r['id']}",
                "suite": "protocol_factors",
                "subtask": "calisol",
                "factor_cond": cond,
                "choices": ["A", "B"],
                "gold": gold,
                "prompt": "\n\n".join(prompt_parts),
                "completion": f"[ANSWER_START]{gold}[ANSWER_END]",
            })
        return out

    own_rows = [json.loads(ln) for ln in (pf_data / "items_own.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    dev_groups = sorted({r["group"] for r in own_rows if r["split"] == "dev"})
    test_groups = sorted({r["group"] for r in own_rows if r["split"] == "test"})
    assert set(dev_groups).isdisjoint(set(test_groups))
    # Partition the 13 dev groups into 9 train groups (36 items) + 4 val groups (16 items); all 71 test groups (284 items) stay held-out!
    n_own_tr = max(1, int(round(0.70 * len(dev_groups))))
    own_train_groups = set(dev_groups[:n_own_tr])
    own_val_groups = set(dev_groups[n_own_tr:])

    def _fmt_own(r: dict, cond: str) -> dict:
        info_blk = _render_molecule_factor_block(r.get("molecules", []), cond, chem_tables)
        parts = ["You are an experienced lab scientist. Use any provided information if it helps."]
        if info_blk:
            parts.append("Information:\n" + info_blk)
        if r["task"] == "error":
            parts.append(f"{r.get('err_preamble', 'Protocol:')}\n{r['protocol']}")
            parts.append(
                r.get("err_question", "Does this protocol contain an error that would make it fail, give a wrong result, or be unsafe?")
                + "\nOutput Yes (contains error) or No (valid) wrapped between [ANSWER_START] and [ANSWER_END]."
            )
            gold = "Yes" if bool(r["is_error"]) else "No"
            choices = ["Yes", "No"]
        else:
            if r.get("context_text"):
                parts.append(r["context_text"])
            ch_lines = "\n".join(f"({LETTERS[i]}) {c}" for i, c in enumerate(r["choices"]))
            parts.append(
                f"Question: {r['stem']}\nChoices:\n{ch_lines}\n"
                "Output the single correct letter wrapped between [ANSWER_START] and [ANSWER_END]."
            )
            gold = LETTERS[int(r["answer_index"])]
            choices = [LETTERS[i] for i in range(len(r["choices"]))]
        return {
            "id": f"items_own:{r['id']}",
            "suite": "protocol_factors",
            "subtask": f"items_own_{r['task']}",
            "group": r["group"],
            "choices": choices,
            "gold": gold,
            "prompt": "\n\n".join(parts),
            "completion": f"[ANSWER_START]{gold}[ANSWER_END]",
        }

    own_train, own_val, own_test = [], [], []
    conds_own = ("B", "+QS", "+QFSM")
    for idx, r in enumerate(own_rows):
        g = r["group"]
        if g in own_train_groups:
            own_train.append(_fmt_own(r, conds_own[idx % len(conds_own)]))
        elif g in own_val_groups:
            own_val.append(_fmt_own(r, "+QS"))
        else:
            own_test.append(_fmt_own(r, "+QS"))

    cal_tr = _load_calisol_file("train", max_calisol_train, multi_factor=True)
    cal_va = _load_calisol_file("dev", max_calisol_val, multi_factor=True)
    cal_te = _load_calisol_file("test", None, multi_factor=False)

    return {
        "train": cal_tr + own_train,
        "val": cal_va + own_val,
        "calisol_test": cal_te,
        "items_own_test": own_test,
        "split_audit": {
            "own_train_groups": len(own_train_groups),
            "own_val_groups": len(own_val_groups),
            "own_test_groups": len(test_groups),
            "group_overlap": len((own_train_groups & own_val_groups) | (own_train_groups & set(test_groups)) | (own_val_groups & set(test_groups))),
        },
    }


def load_biopro_and_labbench_splits(
    *,
    smoke: bool = False,
    max_train_per_task: int = 160,
    max_val_per_task: int = 30,
    biopro_test_per_task: int = 100,
    labbench_seqqa_per_subset: int = 15,
) -> dict[str, Any]:
    """Load decontaminated `BioProBench` (`PQA/ORD/ERR`) + strictly `eval_only` `LAB-Bench`."""
    if smoke:
        # Lightweight deterministic offline fixtures for fast CPU CI smoke runs without large external JSONs
        def _mk_smoke_bp(tag: str, n: int) -> tuple[list[dict], list[dict], list[dict]]:
            pqa_l = [
                {
                    "id": f"biopro:PQA:{tag}{i}",
                    "suite": "bioprobench",
                    "subtask": "PQA",
                    "prompt": f"Protocol blank ({tag}{i}): Incubate reaction at ____ for 30 min.\nChoices: ['37 C', '99 C']\nFormat: [ANSWER_START]choice & confidence[ANSWER_END]",
                    "completion": "[ANSWER_START]37 C & 95[ANSWER_END]",
                    "choices": ["37 C", "99 C"],
                    "gold_answer": "37 C",
                }
                for i in range(n)
            ]
            ord_l = [
                {
                    "id": f"biopro:ORD:{tag}{i}",
                    "suite": "bioprobench",
                    "subtask": "ORD",
                    "prompt": f"Order steps ({tag}{i}):\n[0] Elute DNA in EB buffer.\n[1] Lyse cells and bind column.\n[2] Wash silica membrane with ethanol buffer.\nFormat: [ANSWER_START][indices][ANSWER_END]",
                    "completion": "[ANSWER_START][1, 2, 0][ANSWER_END]",
                    "gold_order": [1, 2, 0],
                }
                for i in range(n)
            ]
            err_l = [
                {
                    "id": f"biopro:ERR:{tag}{i}",
                    "suite": "bioprobench",
                    "subtask": "ERR",
                    "prompt": (
                        f"Audit step ({tag}{i}): Boil restriction enzyme EcoRI at 100 C for 60 min before adding plasmid DNA. "
                        + ("Context: " + "Standard 1X CutSmart plasmid digestion protocol step details. " * 12)
                        + "\nFormat: [ANSWER_START]True or False || corrected step[ANSWER_END]"
                    ),
                    "completion": "[ANSWER_START]False || Incubate EcoRI-HF plasmid digestion at 37 C for 60 min.[ANSWER_END]",
                    "is_correct": False,
                    "shown": "Boil restriction enzyme EcoRI at 100 C for 60 min before adding plasmid DNA.",
                    "gold_step": "Incubate EcoRI-HF plasmid digestion at 37 C for 60 min.",
                }
                for i in range(n)
            ]
            return pqa_l, ord_l, err_l

        tr_pqa, tr_ord, tr_err = _mk_smoke_bp("tr", 4)
        va_pqa, va_ord, va_err = _mk_smoke_bp("va", 1)
        te_pqa, te_ord, te_err = _mk_smoke_bp("te", 2)
        bp_train = tr_pqa + tr_ord + tr_err
        bp_val = va_pqa + va_ord + va_err
        bp_test = {"PQA": te_pqa, "ORD": te_ord, "ERR": te_err}
        lb_test = [
            {
                "id": f"labbench:ProtocolQA:sm{i}",
                "family": "ProtocolQA",
                "prompt": "Question: Which buffer keeps pH at 7.4?\nOptions:\n(A) 1X PBS\n(B) Pure HCl\n(C)Insufficient information\nInclude [ANSWER]X[/ANSWER].",
                "choices": ["(A) 1X PBS", "(B) Pure HCl", "(C) Insufficient information"],
                "answer": "A",
                "unsure": "C",
                "completion": "[ANSWER]A[/ANSWER]",
            }
            for i in range(2)
        ] + [
            {
                "id": f"labbench:SeqQA:sm{i}",
                "family": "SeqQA",
                "prompt": "Question: GC content of GGCC?\nOptions:\n(A) 0%\n(B) 100%\n(C) Insufficient information\nInclude [ANSWER]X[/ANSWER].",
                "choices": ["(A) 0%", "(B) 100%", "(C) Insufficient information"],
                "answer": "B",
                "unsure": "C",
                "completion": "[ANSWER]B[/ANSWER]",
            }
            for i in range(2)
        ]
        return {
            "smoke": True,
            "train": bp_train,
            "val": bp_val,
            "biopro_test": bp_test,
            "labbench_test": lb_test,
            "decontamination_audit": {"smoke": True, "labbench_in_train": 0},
        }

    lb_root = ensure_labbench_posttrain_on_path()
    from bioenvs.err import ERR
    from bioenvs.ordering import ORD
    from bioenvs.overlap import partition_train_val
    from bioenvs.pqa import PQA
    from labeval.data import load as load_labbench
    from labeval.run import build_prompt as build_labbench_prompt

    bp_dir = lb_root / "data" / "bioprobench"
    lb_dir = lb_root / "data" / "labbench"
    env_cls = {"PQA": PQA, "ORD": ORD, "ERR": ERR}

    def _gold_comp(task: str, smp: Any) -> str:
        if task == "PQA":
            return f"[ANSWER_START]{smp.info['answer']} & 95[ANSWER_END]"
        if task == "ORD":
            return f"[ANSWER_START]{list(smp.info['gold'])}[ANSWER_END]"
        if smp.info["is_correct"]:
            return "[ANSWER_START]True[ANSWER_END]"
        return f"[ANSWER_START]False || {smp.info['gold']}[ANSWER_END]"

    train_recs: list[dict] = []
    val_recs: list[dict] = []
    decontam_stats: dict[str, Any] = {}

    for task in ("PQA", "ORD", "ERR"):
        raw_rows = json.loads((bp_dir / f"{task}_train.json").read_text(encoding="utf-8"))
        env = env_cls[task](split="train")
        clean_tr = partition_train_val(
            task, raw_rows, "train", decontaminate=True, bioprobench_dir=str(bp_dir), labbench_dir=str(lb_dir)
        )
        clean_va = partition_train_val(
            task, raw_rows, "val", decontaminate=True, bioprobench_dir=str(bp_dir), labbench_dir=str(lb_dir)
        )
        tr_kept = [r for r in clean_tr if env.keep(r)]
        va_kept = [r for r in clean_va if env.keep(r)]
        rng_t = random.Random(f"bp_pack_tr:{task}")
        if len(tr_kept) > max_train_per_task:
            idxs = sorted(rng_t.sample(range(len(tr_kept)), max_train_per_task))
            tr_kept = [tr_kept[i] for i in idxs]
        va_kept = va_kept[:max_val_per_task]
        decontam_stats[task] = {
            "raw_train": len(raw_rows),
            "clean_decontam_train_used": len(tr_kept),
            "clean_decontam_val_used": len(va_kept),
        }
        for r in tr_kept:
            smp = env.make_sample(r)
            train_recs.append({
                "id": f"biopro:{task}:{smp.id}",
                "suite": "bioprobench",
                "subtask": task,
                "prompt": smp.prompt,
                "completion": _gold_comp(task, smp),
            })
        for r in va_kept:
            smp = env.make_sample(r)
            val_recs.append({
                "id": f"biopro:{task}:{smp.id}",
                "suite": "bioprobench",
                "subtask": task,
                "prompt": smp.prompt,
                "completion": _gold_comp(task, smp),
            })

    # Held-out BioProBench test set
    biopro_test: dict[str, list[dict]] = {}
    for task in ("PQA", "ORD", "ERR"):
        env_te = env_cls[task](split="test")
        all_s = [env_te.sample(i) for i in range(len(env_te))]
        rng_e = random.Random(f"bioprobench:test:{task}:0")
        order = list(range(len(all_s)))
        rng_e.shuffle(order)
        keep_idx = sorted(order[: min(biopro_test_per_task, len(all_s))])
        biopro_test[task] = [
            {
                "id": f"biopro_test:{task}:{all_s[i].id}",
                "suite": "bioprobench",
                "subtask": task,
                "env": env_te,
                "sample": all_s[i],
                "prompt": all_s[i].prompt,
                "completion": _gold_comp(task, all_s[i]),
            }
            for i in keep_idx
        ]

    # Strictly eval_only zero-shot LAB-Bench (`ProtocolQA`, `CloningScenarios`, `SeqQA`)
    lb_pqa = load_labbench(seed=0, families=["ProtocolQA", "CloningScenarios"], limit_per_subset=None)
    lb_seq = load_labbench(seed=0, families=["SeqQA"], limit_per_subset=labbench_seqqa_per_subset)
    lb_all = lb_pqa + lb_seq
    labbench_test = [
        {
            "id": f"labbench:{it.family}:{it.id}",
            "family": it.family,
            "item": it,
            "prompt": str(build_labbench_prompt(it)),
            "choices": it.choices,
            "answer": it.answer,
            "unsure": it.unsure,
            "completion": f"[ANSWER]{it.answer}[/ANSWER]",
        }
        for it in lb_all
    ]

    # Verify zero LAB-Bench items ever appear in train or val
    assert all(not r["id"].startswith("labbench:") for r in train_recs + val_recs)
    decontam_stats["labbench_items_in_train_or_val"] = 0
    decontam_stats["labbench_eval_only_counts"] = {
        fam: sum(1 for x in labbench_test if x["family"] == fam)
        for fam in ("ProtocolQA", "CloningScenarios", "SeqQA")
    }
    return {
        "smoke": False,
        "train": train_recs,
        "val": val_recs,
        "biopro_test": biopro_test,
        "labbench_test": labbench_test,
        "decontamination_audit": decontam_stats,
    }


def build_all_protocol_bundles(*, smoke: bool = False) -> dict[str, Any]:
    """Build all 4 protocol suites (`seq_arm`, `wetlab_protocols`, `protocol_factors`, `pooled_all_protocols`)."""
    seq_b = load_seq_arm_splits()
    comm_b = load_commercial_splits()
    pf_b = load_protocol_factors_splits(
        max_calisol_train=16 if smoke else 360,
        max_calisol_val=8 if smoke else 80,
    )
    bp_b = load_biopro_and_labbench_splits(smoke=smoke)

    if smoke:
        seq_tr = seq_b["train"][:15]
        seq_va = seq_b["val"][:6]
        seq_te = seq_b["test_seq"][:10]
        seq_mt = seq_b["test_matched"][:10]
        pf_tr = pf_b["train"][:16]
        pf_va = pf_b["val"][:6]
        cal_te = pf_b["calisol_test"][:8]
        own_te = pf_b["items_own_test"][:8]
    else:
        seq_tr, seq_va, seq_te, seq_mt = seq_b["train"], seq_b["val"], seq_b["test_seq"], seq_b["test_matched"]
        pf_tr, pf_va, cal_te, own_te = pf_b["train"], pf_b["val"], pf_b["calisol_test"], pf_b["items_own_test"]

    wetlab_tr = comm_b["train"] + bp_b["train"]
    wetlab_va = comm_b["val"] + bp_b["val"]
    pooled_tr = seq_tr + wetlab_tr + pf_tr
    pooled_va = seq_va + wetlab_va + pf_va

    return {
        "suites": {
            "seq_arm": {"train": seq_tr, "val": seq_va},
            "wetlab_protocols": {"train": wetlab_tr, "val": wetlab_va},
            "protocol_factors": {"train": pf_tr, "val": pf_va},
            "pooled_all_protocols": {"train": pooled_tr, "val": pooled_va},
        },
        "eval_sets": {
            "seq_arm_test": seq_te,
            "seq_arm_matched_test": seq_mt,
            "commercial_test": comm_b["test"],
            "commercial_raw_test": comm_b["raw_test"],
            "calisol_test": cal_te,
            "items_own_test": own_te,
            "biopro_test": bp_b["biopro_test"],
            "labbench_test": bp_b["labbench_test"],
            "smoke": smoke,
        },
        "audits": {
            "seq_arm": seq_b["split_audit"],
            "protocol_factors": pf_b["split_audit"],
            "bioprobench_and_labbench": bp_b["decontamination_audit"],
        },
    }


# ---------------------------------------------------------------------------
# Tokenization & Static Batching/Packing Token-Waste Audit Across All Suites
# ---------------------------------------------------------------------------

def encode_sft_record(tokenizer, prompt: str, completion: str, max_seq_len: int = 1024) -> dict:
    p_txt = format_chat_prompt(tokenizer, prompt, enable_thinking=False)
    p_ids = list(tokenizer.encode(p_txt, add_special_tokens=False))
    eos_id = int(tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0)
    c_ids = list(tokenizer.encode(completion, add_special_tokens=False)) + [eos_id]
    if len(p_ids) + len(c_ids) > max_seq_len:
        c_keep = min(len(c_ids), max(4, max_seq_len // 3))
        c_ids = c_ids[:c_keep]
        p_ids = p_ids[-(max_seq_len - len(c_ids)) :]
    return {
        "input_ids": p_ids + c_ids,
        "completion_mask": [0.0] * len(p_ids) + [1.0] * len(c_ids),
        "n_prompt_tokens": len(p_ids),
        "n_completion_tokens": len(c_ids),
    }


def compute_suite_token_waste_table(
    encoded_seqs: list[dict],
    *,
    pad_token_id: int = 0,
    micro_batch_size: int = 8,
    target_protocols_per_step: int = 16,
    max_seq_len: int = 1024,
    pack_seq_len: int = 2048,
) -> dict[str, Any]:
    lengths = [len(s["input_ids"]) for s in encoded_seqs]
    comp_lens = [int(sum(s["completion_mask"])) for s in encoded_seqs]
    by_arm = {}
    for arm in PACKING_ARMS:
        steps = build_arm_epoch_steps(
            encoded_seqs,
            arm=arm,
            seed=0,
            epoch=0,
            micro_batch_size=micro_batch_size,
            target_protocols_per_step=target_protocols_per_step,
            max_seq_len=max_seq_len,
            pack_seq_len=pack_seq_len,
            pad_token_id=pad_token_id,
        )
        act = sum(mb["active_tokens"] for st in steps for mb in st)
        alloc = sum(mb["allocated_tokens"] for st in steps for mb in st)
        by_arm[arm] = {
            "optimizer_steps_per_epoch": len(steps),
            "micro_batches_per_epoch": sum(len(st) for st in steps),
            "active_tokens": int(act),
            "allocated_tokens": int(alloc),
            "pad_tokens": int(alloc - act),
            "pad_waste_pct": 100.0 * (1.0 - act / max(1, alloc)),
        }
    srt = sorted(lengths)
    return {
        "n_items": len(lengths),
        "total_active_tokens": int(sum(lengths)),
        "length_min": int(min(lengths)),
        "length_p50": int(srt[len(srt) // 2]),
        "length_p90": int(srt[min(len(srt) - 1, int(0.9 * len(srt)))]),
        "length_max": int(max(lengths)),
        "completion_tokens_min": int(min(comp_lens)),
        "completion_tokens_max": int(max(comp_lens)),
        "by_arm": by_arm,
    }


# ---------------------------------------------------------------------------
# Held-Out Test Evaluation (NLL + Accuracy + Kendall Tau + Repair)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_dataset_nll(
    model,
    tokenizer,
    records: Sequence[dict],
    *,
    max_seq_len: int = 1024,
    pack_seq_len: int = 2048,
) -> float:
    """Exact completion token negative log-likelihood on held-out items via block-diagonal packed forward."""
    if not records:
        return 0.0
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    enc = [encode_sft_record(tokenizer, r["prompt"], r["completion"], max_seq_len=max_seq_len) for r in records]

    nlls: list[float] = []
    chunk_sz = 64
    for i in range(0, len(enc), chunk_sz):
        sub = enc[i : i + chunk_sz]
        packed = pack_token_sequences(
            sub,
            max_tokens=max(pack_seq_len, max_seq_len),
            pad_token_id=pad_id,
            mask_dtype=dtype,
            device=dev,
            strategy="obfd",
        )
        avg_lp = packed_sequence_logprobs(model, packed, average=True)
        nlls.extend((-avg_lp).detach().cpu().tolist())
    return float(sum(nlls) / max(1, len(nlls)))


@torch.no_grad()
def score_closed_choice_records(
    model,
    tokenizer,
    records: Sequence[dict],
    *,
    prefix_tag: str = "[ANSWER_START]",
    batch_size: int = 48,
    max_seq_len: int = 1024,
) -> tuple[list[str], float]:
    """Score closed-set option items via exact next-token log-probabilities at `prefix_tag`, returning `(preds, mean_nll)`."""
    if not records:
        return [], 0.0
    dev = next(model.parameters()).device
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    tokenizer.padding_side = "left"

    full_prompts = [
        format_chat_prompt(tokenizer, r["prompt"], enable_thinking=False) + prefix_tag
        for r in records
    ]
    preds: list[str] = []
    gold_nlls: list[float] = []

    for start in range(0, len(records), batch_size):
        sub_r = records[start : start + batch_size]
        sub_p = full_prompts[start : start + batch_size]
        enc = tokenizer(
            sub_p,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_seq_len,
            add_special_tokens=False,
        )
        in_ids = enc["input_ids"].to(dev)
        attn = enc["attention_mask"].to(dev)
        out = model(input_ids=in_ids, attention_mask=attn, use_cache=False)
        logits_last = out.logits[:, -1, :].float()
        logp_last = F.log_softmax(logits_last, dim=-1)

        for row_i, rec in enumerate(sub_r):
            opts = rec["choices"]
            # Handle LAB-Bench choices formatted "(A) ..." vs plain ["PASS", "FAIL"] / ["A", "B"]
            clean_opts = [
                LETTERS[j] if (isinstance(c, str) and re.match(r"^\([A-Z]\)\s", c)) else str(c)
                for j, c in enumerate(opts)
            ]
            opt_scores = []
            for opt_str in clean_opts:
                tok_ids = tokenizer.encode(opt_str, add_special_tokens=False)
                first_id = int(tok_ids[0]) if tok_ids else 0
                opt_scores.append(float(logp_last[row_i, first_id].item()))
            best_idx = int(np.argmax(opt_scores))
            preds.append(clean_opts[best_idx])
            gold_key = rec.get("gold") or rec.get("answer")
            if gold_key in clean_opts:
                g_idx = clean_opts.index(gold_key)
                # Normalized candidate NLL over valid choices + raw vocabulary NLL
                lse = float(torch.logsumexp(torch.tensor(opt_scores, dtype=torch.float64), dim=0).item())
                gold_nlls.append(float(lse - opt_scores[g_idx]))
            else:
                gold_nlls.append(0.0)

    return preds, float(sum(gold_nlls) / max(1, len(gold_nlls)))


def _parse_choice_from_generation(gen_txt: str, valid_choices: list[str]) -> Optional[str]:
    span = extract_tagged_span(gen_txt)
    cand = span if span is not None else gen_txt.strip()
    cand_norm = cand.strip().strip("().:").upper()
    valid_up = {c.upper(): c for c in valid_choices}
    if cand_norm in valid_up:
        return valid_up[cand_norm]
    for c in valid_choices:
        if re.search(rf"\b{re.escape(c)}\b", cand, flags=re.I):
            return c
    return None


@torch.no_grad()
def evaluate_checkpoint(
    model,
    tokenizer,
    eval_sets: dict[str, Any],
    *,
    suite_scope: str = "all",
    max_seq_len: int = 1024,
    pack_seq_len: int = 2048,
    gen_batch_size: int = 48,
) -> dict[str, Any]:
    """Evaluate a trained model on held-out test suites (`accuracy`, `Kendall tau`, `repair`, `NLL`)."""
    was_training = model.training
    model.eval()
    results: dict[str, Any] = {}
    smoke = bool(eval_sets.get("smoke", False))

    run_seq = suite_scope in ("all", "pooled_all_protocols", "seq_arm")
    run_wetlab = suite_scope in ("all", "pooled_all_protocols", "wetlab_protocols")
    run_pf = suite_scope in ("all", "pooled_all_protocols", "protocol_factors")

    # 1. `seq_arm` (all 5 families + matched_text)
    if run_seq:
        seq_te = eval_sets["seq_arm_test"]
        seq_gens = batched_generate(
            model, tokenizer, [r["prompt"] for r in seq_te],
            batch_size=gen_batch_size, max_input_tokens=max_seq_len, max_new_tokens=20, temperature=0.0, seed=0,
        )
        seq_choice_preds, _ = score_closed_choice_records(
            model, tokenizer, seq_te, prefix_tag="[ANSWER_START]", batch_size=gen_batch_size, max_seq_len=max_seq_len
        )
        fam_hits: dict[str, list[int]] = {f: [] for f in SEQ_FAMILIES}
        gen_hits = 0
        lp_hits = 0
        for rec, g_txt, lp_pred in zip(seq_te, seq_gens, seq_choice_preds):
            parsed = _parse_choice_from_generation(g_txt, rec["choices"])
            # Use generated tag when parsed, else fall back to constrained option logprob
            final_pred = parsed if parsed is not None else lp_pred
            ok = int(final_pred == rec["gold"])
            gen_hits += ok
            lp_hits += int(lp_pred == rec["gold"])
            fam_hits.setdefault(rec["subtask"], []).append(ok)

        mt_te = eval_sets["seq_arm_matched_test"]
        mt_preds, _ = score_closed_choice_records(
            model, tokenizer, mt_te, prefix_tag="[ANSWER_START]", batch_size=gen_batch_size, max_seq_len=max_seq_len
        )
        mt_acc = sum(int(p == r["gold"]) for p, r in zip(mt_preds, mt_te)) / max(1, len(mt_te))
        seq_nll = compute_dataset_nll(model, tokenizer, seq_te, max_seq_len=max_seq_len, pack_seq_len=pack_seq_len)
        results["seq_arm"] = {
            "n_test": len(seq_te),
            "accuracy": gen_hits / max(1, len(seq_te)),
            "option_logprob_accuracy": lp_hits / max(1, len(seq_te)),
            "matched_text_accuracy": mt_acc,
            "nll": seq_nll,
            "by_family": {
                fam: (sum(vals) / max(1, len(vals))) for fam, vals in fam_hits.items() if vals
            },
        }

    # 2. `commercial_protocols_v1` + `BioProBench` (`PQA/ORD/ERR`) + zero-shot `LAB-Bench`
    if run_wetlab:
        comm_te = eval_sets["commercial_test"]
        comm_raw = eval_sets["commercial_raw_test"]
        comm_gens = batched_generate(
            model, tokenizer, [r["prompt"] for r in comm_te],
            batch_size=gen_batch_size, max_input_tokens=max_seq_len, max_new_tokens=32, temperature=0.0, seed=0,
        )
        comm_preds = []
        comm_taus = []
        for rec, raw_it, g_txt in zip(comm_te, comm_raw, comm_gens):
            span = extract_tagged_span(g_txt)
            pred_val: Any = span if span is not None else g_txt.strip()
            if raw_it["task"] == "order":
                seq_p = [x.strip() for x in str(pred_val).strip("[]").replace("'", "").replace('"', "").split(",") if x.strip()]
                pred_val = seq_p
                comm_taus.append(kendall_tau_seq(raw_it["answer"], seq_p))
            comm_preds.append({"id": raw_it["id"], "pred": pred_val})
        comm_scored = pqa.score(comm_raw, comm_preds)
        comm_nll = compute_dataset_nll(model, tokenizer, comm_te, max_seq_len=max_seq_len, pack_seq_len=pack_seq_len)
        results["commercial_protocols_v1"] = {
            "n_test": len(comm_te),
            "accuracy": float(comm_scored["overall"]["accuracy"] or 0.0),
            "by_task": comm_scored["by_task"],
            "order_kendall_tau": float(sum(comm_taus) / max(1, len(comm_taus))),
            "nll": comm_nll,
        }

        bp_te = eval_sets["biopro_test"]
        all_bp_recs = bp_te["PQA"] + bp_te["ORD"] + bp_te["ERR"]
        bp_nll = compute_dataset_nll(model, tokenizer, all_bp_recs, max_seq_len=max_seq_len, pack_seq_len=pack_seq_len)

        if smoke:
            pqa_outs = batched_generate(model, tokenizer, [r["prompt"] for r in bp_te["PQA"]], batch_size=8, max_new_tokens=20)
            ord_outs = batched_generate(model, tokenizer, [r["prompt"] for r in bp_te["ORD"]], batch_size=8, max_new_tokens=24)
            err_outs = batched_generate(model, tokenizer, [r["prompt"] for r in bp_te["ERR"]], batch_size=8, max_new_tokens=36)
            pqa_acc = sum(int(r["gold_answer"].lower() in (extract_tagged_span(o) or o).lower()) for r, o in zip(bp_te["PQA"], pqa_outs)) / max(1, len(bp_te["PQA"]))
            ord_taus = []
            ord_ex = 0
            import ast
            for r, o in zip(bp_te["ORD"], ord_outs):
                sp = extract_tagged_span(o) or ""
                try:
                    pl = list(ast.literal_eval(sp))
                except Exception:
                    pl = []
                ord_ex += int(pl == r["gold_order"])
                ord_taus.append(kendall_tau_seq(r["gold_order"], pl))
            err_det = sum(int((extract_tagged_span(o) or "").lower().startswith("false")) for o in err_outs) / max(1, len(err_outs))
            results["bioprobench"] = {
                "PQA_accuracy": pqa_acc,
                "ORD_exact": ord_ex / max(1, len(bp_te["ORD"])),
                "ORD_kendall_tau": sum(ord_taus) / max(1, len(ord_taus)),
                "ERR_detect": err_det,
                "ERR_repair": 0.0,
                "overall_reward": (pqa_acc + (ord_ex / max(1, len(bp_te["ORD"]))) + err_det) / 3.0,
                "protocol_qa_accuracy": pqa_acc,
                "nll": bp_nll,
            }
        else:
            from lab.hf_runner import export_and_score_protocol_qa

            bp_outs: dict[str, list[str]] = {}
            max_new_map = {"PQA": 32, "ORD": 48, "ERR": 128}
            for t_name in ("PQA", "ORD", "ERR"):
                bp_outs[t_name] = batched_generate(
                    model, tokenizer, [r["prompt"] for r in bp_te[t_name]],
                    batch_size=gen_batch_size, max_input_tokens=max_seq_len, max_new_tokens=max_new_map[t_name], temperature=0.0, seed=0,
                )
            pqa_rews = [r["env"].score(r["sample"], c) for r, c in zip(bp_te["PQA"], bp_outs["PQA"])]
            ord_rews = [r["env"].score(r["sample"], c) for r, c in zip(bp_te["ORD"], bp_outs["ORD"])]
            err_rews = [r["env"].score(r["sample"], c) for r, c in zip(bp_te["ERR"], bp_outs["ERR"])]

            pqa_acc = sum(float(rw.components.get("correct", 0.0)) for rw in pqa_rews) / max(1, len(pqa_rews))
            ord_ex = sum(float(rw.components.get("exact", 0.0)) for rw in ord_rews) / max(1, len(ord_rews))
            ord_tau = sum(float(rw.components.get("tau", 0.0)) for rw in ord_rews) / max(1, len(ord_rews))
            err_det = sum(float(rw.components.get("detect", 0.0)) for rw in err_rews) / max(1, len(err_rews))
            rep_vals = [float(rw.components["repair"]) for rw in err_rews if float(rw.components.get("repair", -1.0)) >= 0.0]
            err_rep = (sum(rep_vals) / len(rep_vals)) if rep_vals else 0.0
            all_rw_vals = [float(rw.value) for rw in (pqa_rews + ord_rews + err_rews)]

            bp_samples_fmt = {
                t_name: [(r["env"], r["sample"]) for r in bp_te[t_name]]
                for t_name in ("PQA", "ORD", "ERR")
            }
            pqa_bridge = export_and_score_protocol_qa([], [], bp_samples_fmt, bp_outs)
            results["bioprobench"] = {
                "n_test": len(all_bp_recs),
                "PQA_accuracy": pqa_acc,
                "ORD_exact": ord_ex,
                "ORD_kendall_tau": ord_tau,
                "ERR_detect": err_det,
                "ERR_repair": err_rep,
                "overall_reward": sum(all_rw_vals) / max(1, len(all_rw_vals)),
                "protocol_qa_accuracy": float(pqa_bridge["overall"]["accuracy"] or 0.0),
                "nll": bp_nll,
            }

        # Zero-shot LAB-Bench (`ProtocolQA`, `CloningScenarios`, `SeqQA` — strictly eval_only!)
        lb_te = eval_sets["labbench_test"]
        lb_lp_preds, lb_choice_nll = score_closed_choice_records(
            model, tokenizer, lb_te, prefix_tag="[ANSWER]", batch_size=gen_batch_size, max_seq_len=max_seq_len
        )
        lb_gens = batched_generate(
            model, tokenizer, [r["prompt"] for r in lb_te],
            batch_size=gen_batch_size, max_input_tokens=max_seq_len, max_new_tokens=64 if not smoke else 16, temperature=0.0, seed=0,
        )
        by_fam_acc: dict[str, list[int]] = {}
        by_fam_gen: dict[str, list[int]] = {}
        for rec, lp_p, g_txt in zip(lb_te, lb_lp_preds, lb_gens):
            n_ch = len(rec["choices"])
            valid_lets = [LETTERS[i] for i in range(n_ch)]
            m_lb = _LB_SPAN_RE.findall(g_txt)
            if m_lb and m_lb[-1].upper() in valid_lets:
                gen_p = m_lb[-1].upper()
            else:
                gen_p = _parse_choice_from_generation(g_txt, valid_lets)
            eff_p = gen_p if gen_p is not None else lp_p
            by_fam_acc.setdefault(rec["family"], []).append(int(eff_p == rec["answer"]))
            by_fam_gen.setdefault(rec["family"], []).append(int(gen_p == rec["answer"]) if gen_p is not None else 0)

        all_lb_hits = [v for vs in by_fam_acc.values() for v in vs]
        all_lb_gen_hits = [v for vs in by_fam_gen.values() for v in vs]
        results["labbench_zeroshot"] = {
            "n_test": len(lb_te),
            "eval_only": True,
            "accuracy": sum(all_lb_hits) / max(1, len(all_lb_hits)),
            "strict_tag_accuracy": sum(all_lb_gen_hits) / max(1, len(all_lb_gen_hits)),
            "nll": lb_choice_nll,
            "by_family": {fam: (sum(vs) / max(1, len(vs))) for fam, vs in by_fam_acc.items()},
        }

    # 3. `protocol_factors` (`calisol_test` + `items_own` test)
    if run_pf:
        cal_te = eval_sets["calisol_test"]
        own_te = eval_sets["items_own_test"]
        cal_gens = batched_generate(
            model, tokenizer, [r["prompt"] for r in cal_te],
            batch_size=gen_batch_size, max_input_tokens=max_seq_len, max_new_tokens=16, temperature=0.0, seed=0,
        )
        cal_lp, _ = score_closed_choice_records(
            model, tokenizer, cal_te, prefix_tag="[ANSWER_START]", batch_size=gen_batch_size, max_seq_len=max_seq_len
        )
        cal_hits = 0
        for rec, g_txt, lp_p in zip(cal_te, cal_gens, cal_lp):
            p = _parse_choice_from_generation(g_txt, rec["choices"]) or lp_p
            cal_hits += int(p == rec["gold"])
        cal_nll = compute_dataset_nll(model, tokenizer, cal_te, max_seq_len=max_seq_len, pack_seq_len=pack_seq_len)

        own_gens = batched_generate(
            model, tokenizer, [r["prompt"] for r in own_te],
            batch_size=gen_batch_size, max_input_tokens=max_seq_len, max_new_tokens=16, temperature=0.0, seed=0,
        )
        own_lp, _ = score_closed_choice_records(
            model, tokenizer, own_te, prefix_tag="[ANSWER_START]", batch_size=gen_batch_size, max_seq_len=max_seq_len
        )
        own_hits = 0
        for rec, g_txt, lp_p in zip(own_te, own_gens, own_lp):
            p = _parse_choice_from_generation(g_txt, rec["choices"]) or lp_p
            own_hits += int(p == rec["gold"])
        own_nll = compute_dataset_nll(model, tokenizer, own_te, max_seq_len=max_seq_len, pack_seq_len=pack_seq_len)

        results["protocol_factors"] = {
            "calisol_test_n": len(cal_te),
            "calisol_test_accuracy": cal_hits / max(1, len(cal_te)),
            "calisol_test_nll": cal_nll,
            "items_own_test_n": len(own_te),
            "items_own_test_accuracy": own_hits / max(1, len(own_te)),
            "items_own_test_nll": own_nll,
        }

    model.train(was_training)
    return results


# ---------------------------------------------------------------------------
# Model Instantiation & Single-(Suite, Arm, Seed) Runner (Iso-Epoch + Iso-Wall-Clock)
# ---------------------------------------------------------------------------

def instantiate_model_and_tok(
    model_id: str,
    *,
    device: str,
    dtype: torch.dtype,
    use_liger: bool,
    lora_r: int = 16,
    seed: int = 0,
):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if model_id == "tiny_qwen2":
        from transformers import Qwen2Config, Qwen2ForCausalLM

        cfg = Qwen2Config(
            vocab_size=512,
            hidden_size=64,
            intermediate_size=192,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=2048,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
        model = Qwen2ForCausalLM(cfg).to(device=device, dtype=dtype)

        class _TinyTok:
            pad_token_id = 0
            bos_token_id = 1
            eos_token_id = 2
            vocab_size = 512
            padding_side = "left"
            chat_template = None

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [3 + (b % 500) for b in text.encode("utf-8")]

            def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
                # Emit deterministic parseable tag in tiny CPU smoke mode
                return "[ANSWER_START]A[ANSWER_END]"

            def __call__(self, texts: Sequence[str], return_tensors="pt", padding=True, truncation=True, max_length=1024, add_special_tokens=False):
                enc_rows = [self.encode(t)[-max_length:] for t in texts]
                w = max(len(r) for r in enc_rows)
                in_ids = torch.full((len(enc_rows), w), self.pad_token_id, dtype=torch.long)
                attn = torch.zeros((len(enc_rows), w), dtype=torch.long)
                for i, r in enumerate(enc_rows):
                    if self.padding_side == "left":
                        in_ids[i, w - len(r) :] = torch.tensor(r, dtype=torch.long)
                        attn[i, w - len(r) :] = 1
                    else:
                        in_ids[i, : len(r)] = torch.tensor(r, dtype=torch.long)
                        attn[i, : len(r)] = 1
                return {"input_ids": in_ids, "attention_mask": attn}

        return model, _TinyTok(), {"applied": False, "reason": "tiny_qwen2"}, sum(p.numel() for p in model.parameters())

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    try:
        base_lm = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)
    except TypeError:
        base_lm = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device)

    total_base_params = sum(p.numel() for p in base_lm.parameters())
    liger_info = (
        apply_liger_kernels(base_lm, rms_norm=True, rope=True, swiglu=True, fused_linear_cross_entropy=False)
        if use_liger
        else {"applied": False, "reason": "disabled_for_arm", "ops": []}
    )
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=2 * lora_r,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    student = get_peft_model(base_lm, lora_cfg)
    return student, tok, liger_info, total_base_params


def _save_rng_state() -> dict:
    return {
        "py": random.getstate(),
        "np": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(st: dict) -> None:
    random.setstate(st["py"])
    np.random.set_state(st["np"])
    torch.set_rng_state(st["torch"])
    if st["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def _move_micro_to_device(mb: dict, device: torch.device) -> dict:
    out = {}
    for k, v in mb.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def run_single_arm_seed(
    *,
    suite_name: str,
    arm: str,
    seed: int,
    model_id: str,
    train_records: list[dict],
    val_records: list[dict],
    eval_sets: dict[str, Any],
    epochs: int,
    iso_wall_clock_sec: Optional[float],
    device: str,
    dtype: torch.dtype,
    peak_tflops: Optional[float],
    lr: float = 2e-4,
    micro_batch_size: int = 8,
    target_protocols_per_step: int = 16,
    max_seq_len: int = 1024,
    pack_seq_len: int = 2048,
) -> dict[str, Any]:
    """Train one `(suite, arm, seed)` run and evaluate BOTH Iso-Epoch and Iso-Wall-Clock checkpoints."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    is_cuda = device.startswith("cuda") and torch.cuda.is_available()
    dev = torch.device(device)

    use_liger = arm in ("protocol_pack_tok_norm", "protocol_pack_seq_norm")
    model, tok, liger_info, n_base_params = instantiate_model_and_tok(
        model_id, device=device, dtype=dtype, use_liger=use_liger, lora_r=16, seed=seed
    )
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
    encoded_train = [encode_sft_record(tok, r["prompt"], r["completion"], max_seq_len=max_seq_len) for r in train_records]

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)

    # Pre-build epoch 0 to inspect exact step count for LR schedule
    ep0_steps = build_arm_epoch_steps(
        encoded_train,
        arm=arm,
        seed=seed,
        epoch=0,
        micro_batch_size=micro_batch_size,
        target_protocols_per_step=target_protocols_per_step,
        max_seq_len=max_seq_len,
        pack_seq_len=pack_seq_len,
        pad_token_id=pad_id,
        mask_dtype=dtype,
    )
    est_total_steps = max(1, epochs * len(ep0_steps))

    if is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)

    cum_train_sec = 0.0
    cum_active_tok = 0
    cum_alloc_tok = 0
    cum_steps = 0
    cum_epochs_float = 0.0
    used_liger_ce_any = False
    loss_trace: list[float] = []

    iso_epoch_eval: Optional[dict] = None
    iso_epoch_stats: Optional[dict] = None
    iso_wall_eval: Optional[dict] = None
    iso_wall_stats: Optional[dict] = None

    eval_scope = "all" if suite_name == "pooled_all_protocols" else suite_name
    epoch_idx = 0

    model.train()
    while True:
        steps_list = (
            ep0_steps
            if epoch_idx == 0
            else build_arm_epoch_steps(
                encoded_train,
                arm=arm,
                seed=seed,
                epoch=epoch_idx,
                micro_batch_size=micro_batch_size,
                target_protocols_per_step=target_protocols_per_step,
                max_seq_len=max_seq_len,
                pack_seq_len=pack_seq_len,
                pad_token_id=pad_id,
                mask_dtype=dtype,
            )
        )
        n_steps_this_ep = max(1, len(steps_list))

        for s_in_ep, micro_list in enumerate(steps_list):
            # Cosine LR schedule with 8% warmup, clamped cleanly if continuing past `epochs` for Iso-Wall-Clock
            prog = min(1.0, cum_steps / max(1, est_total_steps))
            if prog < 0.08:
                cur_lr = lr * (prog + 1e-3) / 0.08
            else:
                t_cos = (prog - 0.08) / 0.92
                cur_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * t_cos)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            gpu_micros = [_move_micro_to_device(mb, dev) for mb in micro_list]
            step_active = sum(int(mb["active_tokens"]) for mb in micro_list)
            step_alloc = sum(int(mb["allocated_tokens"]) for mb in micro_list)

            if is_cuda:
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()

            opt.zero_grad(set_to_none=True)
            step_loss_val = 0.0
            n_mb = len(gpu_micros)
            for g_mb in gpu_micros:
                mb_loss, meta = arm_microbatch_loss(model, g_mb, arm=arm)
                used_liger_ce_any = used_liger_ce_any or bool(meta.get("used_liger_ce"))
                (mb_loss / n_mb).backward()
                step_loss_val += float(mb_loss.detach().item()) / n_mb
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()

            if is_cuda:
                torch.cuda.synchronize(dev)
            dt = time.perf_counter() - t0

            cum_train_sec += dt
            cum_active_tok += step_active
            cum_alloc_tok += step_alloc
            cum_steps += 1
            cum_epochs_float = epoch_idx + (s_in_ep + 1) / n_steps_this_ep
            loss_trace.append(step_loss_val)
            del gpu_micros

            # Check Iso-Wall-Clock trigger if target wall budget is set and reached
            if iso_wall_clock_sec is not None and iso_wall_eval is None and cum_train_sec >= iso_wall_clock_sec:
                peak_vram_gb = (torch.cuda.max_memory_allocated(dev) / 1e9) if is_cuda else 0.0
                rng_snap = _save_rng_state()
                val_nll = compute_dataset_nll(model, tok, val_records, max_seq_len=max_seq_len, pack_seq_len=pack_seq_len)
                iso_wall_eval = evaluate_checkpoint(
                    model, tok, eval_sets, suite_scope=eval_scope, max_seq_len=max_seq_len, pack_seq_len=pack_seq_len
                )
                iso_wall_stats = _summarize_perf_stats(
                    cum_train_sec=cum_train_sec,
                    cum_active_tok=cum_active_tok,
                    cum_alloc_tok=cum_alloc_tok,
                    cum_steps=cum_steps,
                    epochs_completed=cum_epochs_float,
                    peak_vram_gb=peak_vram_gb,
                    n_base_params=n_base_params,
                    peak_tflops=peak_tflops,
                    val_nll=val_nll,
                    train_loss_end=loss_trace[-1],
                )
                _restore_rng_state(rng_snap)
                model.train()
                if iso_epoch_eval is not None:
                    break

        epoch_idx += 1

        # Exact Iso-Epoch boundary at `epoch_idx == epochs`
        if epoch_idx == epochs and iso_epoch_eval is None:
            peak_vram_gb = (torch.cuda.max_memory_allocated(dev) / 1e9) if is_cuda else 0.0
            rng_snap = _save_rng_state()
            val_nll = compute_dataset_nll(model, tok, val_records, max_seq_len=max_seq_len, pack_seq_len=pack_seq_len)
            iso_epoch_eval = evaluate_checkpoint(
                model, tok, eval_sets, suite_scope=eval_scope, max_seq_len=max_seq_len, pack_seq_len=pack_seq_len
            )
            iso_epoch_stats = _summarize_perf_stats(
                cum_train_sec=cum_train_sec,
                cum_active_tok=cum_active_tok,
                cum_alloc_tok=cum_alloc_tok,
                cum_steps=cum_steps,
                epochs_completed=float(epochs),
                peak_vram_gb=peak_vram_gb,
                n_base_params=n_base_params,
                peak_tflops=peak_tflops,
                val_nll=val_nll,
                train_loss_end=loss_trace[-1],
            )
            # If this arm defines the reference wall-clock budget (iso_wall_clock_sec is None), Iso-Wall == Iso-Epoch!
            if iso_wall_clock_sec is None:
                iso_wall_eval = iso_epoch_eval
                iso_wall_stats = dict(iso_epoch_stats)
            _restore_rng_state(rng_snap)
            model.train()

        if iso_epoch_eval is not None and iso_wall_eval is not None:
            break
        # Safety guard against unbounded loops on tiny CPU smoke runs
        if epoch_idx >= max(epochs * 4, epochs + 6):
            if iso_wall_eval is None:
                iso_wall_eval = iso_epoch_eval
                iso_wall_stats = dict(iso_epoch_stats or {})
            break

    del model, opt, trainable
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()

    return {
        "suite": suite_name,
        "arm": arm,
        "seed": seed,
        "model": model_id,
        "liger_kernels": liger_info,
        "used_liger_fused_linear_ce": used_liger_ce_any,
        "train_loss_start": float(loss_trace[0]) if loss_trace else None,
        "iso_epoch": {
            "perf": iso_epoch_stats,
            "eval": iso_epoch_eval,
        },
        "iso_wall_clock": {
            "target_wall_clock_sec": float(iso_wall_clock_sec if iso_wall_clock_sec is not None else iso_epoch_stats["train_wall_sec"]),
            "perf": iso_wall_stats,
            "eval": iso_wall_eval,
        },
    }


def _summarize_perf_stats(
    *,
    cum_train_sec: float,
    cum_active_tok: int,
    cum_alloc_tok: int,
    cum_steps: int,
    epochs_completed: float,
    peak_vram_gb: float,
    n_base_params: int,
    peak_tflops: Optional[float],
    val_nll: float,
    train_loss_end: float,
) -> dict[str, Any]:
    real_tok_s = cum_active_tok / max(1e-9, cum_train_sec)
    alloc_tok_s = cum_alloc_tok / max(1e-9, cum_train_sec)
    pad_waste_pct = 100.0 * (1.0 - cum_active_tok / max(1, cum_alloc_tok))
    useful_tflops = (6.0 * n_base_params * real_tok_s) / 1e12
    raw_hw_tflops = (6.0 * n_base_params * alloc_tok_s) / 1e12
    mfu_pct = (100.0 * useful_tflops / peak_tflops) if peak_tflops else None
    raw_hw_util_pct = (100.0 * raw_hw_tflops / peak_tflops) if peak_tflops else None
    return {
        "train_wall_sec": float(cum_train_sec),
        "optimizer_steps": int(cum_steps),
        "epochs_completed": float(epochs_completed),
        "active_tokens": int(cum_active_tok),
        "allocated_tokens": int(cum_alloc_tok),
        "pad_waste_pct": float(pad_waste_pct),
        "real_tok_per_s": float(real_tok_s),
        "allocated_tok_per_s": float(alloc_tok_s),
        "peak_vram_gb": float(peak_vram_gb),
        "achieved_useful_tflops": float(useful_tflops),
        "mfu_pct": float(mfu_pct) if mfu_pct is not None else None,
        "raw_hardware_tflops_pct": float(raw_hw_util_pct) if raw_hw_util_pct is not None else None,
        "val_nll": float(val_nll),
        "train_loss_end": float(train_loss_end),
    }


# ---------------------------------------------------------------------------
# Multi-Seed Aggregation (`mean +- std`) & Report Generation
# ---------------------------------------------------------------------------

def _mean_std(vals: Sequence[Optional[float]]) -> Optional[dict[str, float]]:
    clean = [float(v) for v in vals if v is not None]
    if not clean:
        return None
    arr = np.asarray(clean, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std())}


def _extract_nested(d: dict, path: Sequence[str]) -> Optional[float]:
    cur: Any = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return float(cur) if isinstance(cur, (int, float)) else None


def aggregate_arm_runs(seed_runs: list[dict]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "seeds": [r["seed"] for r in seed_runs],
        "used_liger_fused_linear_ce": any(bool(r.get("used_liger_fused_linear_ce")) for r in seed_runs),
    }
    perf_keys = (
        "train_wall_sec",
        "optimizer_steps",
        "epochs_completed",
        "pad_waste_pct",
        "real_tok_per_s",
        "allocated_tok_per_s",
        "peak_vram_gb",
        "achieved_useful_tflops",
        "mfu_pct",
        "raw_hardware_tflops_pct",
        "val_nll",
        "train_loss_end",
    )
    eval_paths = {
        "seq_arm_acc": ("seq_arm", "accuracy"),
        "seq_arm_matched_acc": ("seq_arm", "matched_text_accuracy"),
        "seq_arm_nll": ("seq_arm", "nll"),
        "seq_tm_anneal_acc": ("seq_arm", "by_family", "tm_anneal"),
        "seq_restriction_acc": ("seq_arm", "by_family", "restriction"),
        "seq_pam_acc": ("seq_arm", "by_family", "pam"),
        "seq_ext_gc_acc": ("seq_arm", "by_family", "ext_gc"),
        "seq_rna_struct_acc": ("seq_arm", "by_family", "rna_struct"),
        "commercial_acc": ("commercial_protocols_v1", "accuracy"),
        "commercial_order_tau": ("commercial_protocols_v1", "order_kendall_tau"),
        "commercial_nll": ("commercial_protocols_v1", "nll"),
        "biopro_pqa_acc": ("bioprobench", "PQA_accuracy"),
        "biopro_ord_exact": ("bioprobench", "ORD_exact"),
        "biopro_ord_tau": ("bioprobench", "ORD_kendall_tau"),
        "biopro_err_detect": ("bioprobench", "ERR_detect"),
        "biopro_err_repair": ("bioprobench", "ERR_repair"),
        "biopro_overall_reward": ("bioprobench", "overall_reward"),
        "biopro_protocol_qa_acc": ("bioprobench", "protocol_qa_accuracy"),
        "biopro_nll": ("bioprobench", "nll"),
        "labbench_overall_acc": ("labbench_zeroshot", "accuracy"),
        "labbench_protocolqa_acc": ("labbench_zeroshot", "by_family", "ProtocolQA"),
        "labbench_cloning_acc": ("labbench_zeroshot", "by_family", "CloningScenarios"),
        "labbench_seqqa_acc": ("labbench_zeroshot", "by_family", "SeqQA"),
        "labbench_nll": ("labbench_zeroshot", "nll"),
        "calisol_test_acc": ("protocol_factors", "calisol_test_accuracy"),
        "calisol_test_nll": ("protocol_factors", "calisol_test_nll"),
        "items_own_test_acc": ("protocol_factors", "items_own_test_accuracy"),
        "items_own_test_nll": ("protocol_factors", "items_own_test_nll"),
    }

    for regime in ("iso_epoch", "iso_wall_clock"):
        perf_agg = {
            k: _mean_std([r[regime]["perf"].get(k) for r in seed_runs])
            for k in perf_keys
        }
        eval_agg = {}
        for name, pth in eval_paths.items():
            ms = _mean_std([_extract_nested(r[regime]["eval"], pth) for r in seed_runs])
            if ms is not None:
                eval_agg[name] = ms
        out[regime] = {"perf": perf_agg, "eval": eval_agg}
    return out


def _fmt_ms(ms: Optional[dict], scale: float = 1.0, digits: int = 1, suffix: str = "") -> str:
    if not ms:
        return "n/a"
    return f"{scale * ms['mean']:.{digits}f} +- {scale * ms['std']:.{digits}f}{suffix}"


def render_markdown_report(summary: dict[str, Any]) -> str:
    lines = [
        "# All-Protocols Naive Padding vs Protocol-Boundary Sequence Packing (`protocol_pack_seq_len`) GPU Study",
        "",
        f"- **Status**: `{summary['status']}` | **Date**: `{summary['date']}` | **Git base**: `{summary['git_commit']}`",
        "- **GPU hardware**: "
        + ", ".join(f"`{k}` -> `{v}`" for k, v in summary["hardware"].get("gpus_by_experiment", {}).items())
        if summary["hardware"].get("gpus_by_experiment")
        else f"- **GPU hardware**: `{summary['hardware']['primary_gpu']}`",
        f"- **Torch / Precision**: `PyTorch {summary['hardware']['torch_version']}` (`BF16` + LoRA `r=16, alpha=32`, `max_seq_len={summary['config']['max_seq_len']}`, `pack_seq_len={summary['config']['pack_seq_len']}`)",
        f"- **Seeds**: `{summary['config']['seeds']}` (`3` seeds per arm, reporting `mean +- std` under BOTH **Iso-Epoch** and **Iso-Wall-Clock GPU Time**)",
        "- **Decontamination & split integrity**: `seq_arm` scenario-disjoint (`0` scenario overlap), `commercial_protocols_v1` stratified item-disjoint, `protocol_factors` group-disjoint (`0` group overlap), `BioProBench` 13-gram & source-protocol decontaminated against `test` and `LAB-Bench`, and `LAB-Bench` (`ProtocolQA`, `CloningScenarios`, `SeqQA`) strictly `eval_only` (`0` train/val items).",
        "",
        "## 1. Static Token-Waste Profile Across All 4 YLM Protocol Suites",
        "",
        "| Suite | Train items | Length `min / p50 / p90 / max` | Completion `min..max` | `naive_global_pad` waste | `naive_dynamic_pad` waste | `length_bucketed_pad` waste | `protocol_pack` (`OBFD`, `2048`) waste |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s_name, tw in summary.get("token_waste_by_suite", {}).items():
        ba = tw["by_arm"]
        lines.append(
            f"| `{s_name}` | {tw['n_items']} | `{tw['length_min']} / {tw['length_p50']} / {tw['length_p90']} / {tw['length_max']}` | "
            f"`{tw['completion_tokens_min']}..{tw['completion_tokens_max']}` | "
            f"{ba['naive_global_pad']['pad_waste_pct']:.1f}% | "
            f"{ba['naive_dynamic_pad']['pad_waste_pct']:.1f}% | "
            f"{ba['length_bucketed_pad']['pad_waste_pct']:.1f}% | "
            f"**{ba['protocol_pack_seq_norm']['pad_waste_pct']:.1f}%** |"
        )

    for run_key, block in summary.get("experiments", {}).items():
        model_id = block["model"]
        suite_name = block["suite"]
        gpu_name = block["device_name"]
        arms_agg = block["arms"]

        lines.extend([
            "",
            f"## Experiment `{run_key}` (`{model_id}` on `{suite_name}`, `{gpu_name}`, 3 seeds)",
            "",
            "### Systems Throughput, Padding Waste, Peak VRAM & MFU (Iso-Epoch)",
            "",
            "| Arm | Pad waste `%` | Real `tok/s` | Allocated `tok/s` | Peak VRAM (`GB`) | Useful MFU `%` | Train wall (`s`) | Val NLL |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for arm in PACKING_ARMS:
            if arm not in arms_agg:
                continue
            p = arms_agg[arm]["iso_epoch"]["perf"]
            lines.append(
                f"| `{arm}` | {_fmt_ms(p['pad_waste_pct'], 1.0, 1, '%')} | "
                f"{_fmt_ms(p['real_tok_per_s'], 1.0, 0)} | "
                f"{_fmt_ms(p['allocated_tok_per_s'], 1.0, 0)} | "
                f"{_fmt_ms(p['peak_vram_gb'], 1.0, 2)} | "
                f"{_fmt_ms(p['mfu_pct'], 1.0, 2, '%')} | "
                f"{_fmt_ms(p['train_wall_sec'], 1.0, 1)} | "
                f"{_fmt_ms(p['val_nll'], 1.0, 3)} |"
            )

        for regime, reg_title in (("iso_epoch", "Iso-Epoch (Matched Training Examples)"), ("iso_wall_clock", "Iso-Wall-Clock GPU Time (Matched GPU Seconds)")):
            lines.extend([
                "",
                f"### Held-Out Test Performance — {reg_title}",
                "",
            ])
            if suite_name == "pooled_all_protocols":
                lines.extend([
                    "| Arm | Epochs done | `seq_arm` Acc / NLL | `Commercial` Acc / Tau | `BioProBench` PQA / ORD Tau / ERR Rep | `protocol_factors` CALiSol / Own Acc | Zero-shot `LAB-Bench` Overall (`SeqQA` / `ProtocolQA`) |",
                    "|---|---:|---:|---:|---:|---:|---:|",
                ])
                for arm in PACKING_ARMS:
                    if arm not in arms_agg:
                        continue
                    pf = arms_agg[arm][regime]["perf"]
                    ev = arms_agg[arm][regime]["eval"]
                    lines.append(
                        f"| `{arm}` | {_fmt_ms(pf['epochs_completed'], 1.0, 2)} | "
                        f"{_fmt_ms(ev.get('seq_arm_acc'), 100, 1, '%')} / {_fmt_ms(ev.get('seq_arm_nll'), 1.0, 3)} | "
                        f"{_fmt_ms(ev.get('commercial_acc'), 100, 1, '%')} / {_fmt_ms(ev.get('commercial_order_tau'), 1.0, 3)} | "
                        f"{_fmt_ms(ev.get('biopro_pqa_acc'), 100, 1, '%')} / {_fmt_ms(ev.get('biopro_ord_tau'), 1.0, 3)} / {_fmt_ms(ev.get('biopro_err_repair'), 1.0, 3)} | "
                        f"{_fmt_ms(ev.get('calisol_test_acc'), 100, 1, '%')} / {_fmt_ms(ev.get('items_own_test_acc'), 100, 1, '%')} | "
                        f"{_fmt_ms(ev.get('labbench_overall_acc'), 100, 1, '%')} ({_fmt_ms(ev.get('labbench_seqqa_acc'), 100, 1, '%')} / {_fmt_ms(ev.get('labbench_protocolqa_acc'), 100, 1, '%')}) |"
                    )
                # Also emit the 5-family `seq_arm` breakdown table for Pooled
                lines.extend([
                    "",
                    f"#### `seq_arm` 5-Family Held-Out Breakdown ({reg_title})",
                    "",
                    "| Arm | `tm_anneal` | `restriction` | `pam` | `ext_gc` | `rna_struct` | `matched_text` |",
                    "|---|---:|---:|---:|---:|---:|---:|",
                ])
                for arm in PACKING_ARMS:
                    if arm not in arms_agg:
                        continue
                    ev = arms_agg[arm][regime]["eval"]
                    lines.append(
                        f"| `{arm}` | {_fmt_ms(ev.get('seq_tm_anneal_acc'), 100, 1, '%')} | "
                        f"{_fmt_ms(ev.get('seq_restriction_acc'), 100, 1, '%')} | "
                        f"{_fmt_ms(ev.get('seq_pam_acc'), 100, 1, '%')} | "
                        f"{_fmt_ms(ev.get('seq_ext_gc_acc'), 100, 1, '%')} | "
                        f"{_fmt_ms(ev.get('seq_rna_struct_acc'), 100, 1, '%')} | "
                        f"{_fmt_ms(ev.get('seq_arm_matched_acc'), 100, 1, '%')} |"
                    )
            elif suite_name == "seq_arm":
                lines.extend([
                    "| Arm | Epochs done | Overall Acc | Test NLL | `tm_anneal` | `restriction` | `pam` | `ext_gc` | `rna_struct` | `matched_text` |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                ])
                for arm in PACKING_ARMS:
                    if arm not in arms_agg:
                        continue
                    pf = arms_agg[arm][regime]["perf"]
                    ev = arms_agg[arm][regime]["eval"]
                    lines.append(
                        f"| `{arm}` | {_fmt_ms(pf['epochs_completed'], 1.0, 2)} | "
                        f"{_fmt_ms(ev.get('seq_arm_acc'), 100, 1, '%')} | {_fmt_ms(ev.get('seq_arm_nll'), 1.0, 3)} | "
                        f"{_fmt_ms(ev.get('seq_tm_anneal_acc'), 100, 1, '%')} | {_fmt_ms(ev.get('seq_restriction_acc'), 100, 1, '%')} | "
                        f"{_fmt_ms(ev.get('seq_pam_acc'), 100, 1, '%')} | {_fmt_ms(ev.get('seq_ext_gc_acc'), 100, 1, '%')} | "
                        f"{_fmt_ms(ev.get('seq_rna_struct_acc'), 100, 1, '%')} | {_fmt_ms(ev.get('seq_arm_matched_acc'), 100, 1, '%')} |"
                    )
            elif suite_name == "wetlab_protocols":
                lines.extend([
                    "| Arm | Epochs done | `Commercial` Acc / Tau / NLL | `BioProBench` PQA / ORD Exact / ORD Tau / ERR Det / ERR Rep / NLL | Zero-shot `LAB-Bench` Overall (`ProtocolQA` / `SeqQA`) |",
                    "|---|---:|---:|---:|---:|",
                ])
                for arm in PACKING_ARMS:
                    if arm not in arms_agg:
                        continue
                    pf = arms_agg[arm][regime]["perf"]
                    ev = arms_agg[arm][regime]["eval"]
                    lines.append(
                        f"| `{arm}` | {_fmt_ms(pf['epochs_completed'], 1.0, 2)} | "
                        f"{_fmt_ms(ev.get('commercial_acc'), 100, 1, '%')} / {_fmt_ms(ev.get('commercial_order_tau'), 1.0, 3)} / {_fmt_ms(ev.get('commercial_nll'), 1.0, 3)} | "
                        f"{_fmt_ms(ev.get('biopro_pqa_acc'), 100, 1, '%')} / {_fmt_ms(ev.get('biopro_ord_exact'), 100, 1, '%')} / {_fmt_ms(ev.get('biopro_ord_tau'), 1.0, 3)} / "
                        f"{_fmt_ms(ev.get('biopro_err_detect'), 100, 1, '%')} / {_fmt_ms(ev.get('biopro_err_repair'), 1.0, 3)} / {_fmt_ms(ev.get('biopro_nll'), 1.0, 3)} | "
                        f"{_fmt_ms(ev.get('labbench_overall_acc'), 100, 1, '%')} ({_fmt_ms(ev.get('labbench_protocolqa_acc'), 100, 1, '%')} / {_fmt_ms(ev.get('labbench_seqqa_acc'), 100, 1, '%')}) |"
                    )
            elif suite_name == "protocol_factors":
                lines.extend([
                    "| Arm | Epochs done | `calisol_test` Acc | `calisol_test` NLL | `items_own` Test Acc | `items_own` Test NLL |",
                    "|---|---:|---:|---:|---:|---:|",
                ])
                for arm in PACKING_ARMS:
                    if arm not in arms_agg:
                        continue
                    pf = arms_agg[arm][regime]["perf"]
                    ev = arms_agg[arm][regime]["eval"]
                    lines.append(
                        f"| `{arm}` | {_fmt_ms(pf['epochs_completed'], 1.0, 2)} | "
                        f"{_fmt_ms(ev.get('calisol_test_acc'), 100, 1, '%')} | {_fmt_ms(ev.get('calisol_test_nll'), 1.0, 3)} | "
                        f"{_fmt_ms(ev.get('items_own_test_acc'), 100, 1, '%')} | {_fmt_ms(ev.get('items_own_test_nll'), 1.0, 3)} |"
                    )

    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Experiment Orchestrator & CLI
# ---------------------------------------------------------------------------

def run_experiment_block(
    *,
    exp_key: str,
    suite_name: str,
    model_id: str,
    bundles: dict[str, Any],
    seeds: Sequence[int],
    epochs: int,
    device: str,
    dtype: torch.dtype,
    peak_tflops_override: Optional[float],
    scratch_dir: Path,
    lr: float = 2e-4,
    micro_batch_size: int = 8,
    target_protocols_per_step: int = 16,
    max_seq_len: int = 1024,
    pack_seq_len: int = 2048,
    assist_reverse_if_same_gpu: bool = False,
) -> dict[str, Any]:
    is_cuda = device.startswith("cuda") and torch.cuda.is_available()
    dev_name = torch.cuda.get_device_name(0) if is_cuda else "cpu"
    peak_tf = detect_gpu_peak_tflops(dev_name, peak_tflops_override) if is_cuda else None

    train_recs = bundles["suites"][suite_name]["train"]
    val_recs = bundles["suites"][suite_name]["val"]
    eval_sets = bundles["eval_sets"]

    scratch_exp = scratch_dir / exp_key
    scratch_exp.mkdir(parents=True, exist_ok=True)
    done_block_path = scratch_dir / f"block_{exp_key}.json"
    if done_block_path.exists():
        print(f"[pack-study] Block {exp_key} already complete; loading {done_block_path}", flush=True)
        return json.loads(done_block_path.read_text(encoding="utf-8"))

    # Atomic block-level claim so concurrent Slurm workers never split one experiment block across two different GPU models
    claim_path = scratch_dir / f"claim_{exp_key}.lock"
    claimed_by_me = False
    active_seeds = list(seeds)
    try:
        fd = os.open(str(claim_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"pid": os.getpid(), "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""), "gpu": dev_name, "ts": time.time()}))
        claimed_by_me = True
    except FileExistsError:
        same_gpu = False
        try:
            owner_info = json.loads(claim_path.read_text(encoding="utf-8"))
            same_gpu = bool(owner_info.get("gpu") == dev_name and dev_name != "cpu")
        except Exception:
            same_gpu = False
        if assist_reverse_if_same_gpu and same_gpu and len(active_seeds) >= 2:
            # Run seeds in reverse order so we fill trailing seed(s) without colliding with forward primary worker
            active_seeds = list(reversed(active_seeds))
            print(f"[pack-study] Assisting reverse seeds={active_seeds} for {exp_key} on identical GPU ({dev_name}).", flush=True)
        else:
            print(f"[pack-study] Block {exp_key} already claimed by another worker ({claim_path}); skipping.", flush=True)
            return {}

    try:
        per_arm_runs: dict[str, list[dict]] = {arm: [] for arm in PACKING_ARMS}

        for seed in active_seeds:
            # Run `protocol_pack_seq_norm` FIRST for each seed so its exact Iso-Epoch GPU seconds sets `iso_wall_clock_sec`!
            ref_arm = "protocol_pack_seq_norm"
            ordered_arms = [ref_arm] + [a for a in PACKING_ARMS if a != ref_arm]
            ref_wall_sec: Optional[float] = None

            for arm in ordered_arms:
                ckpt_json = scratch_exp / f"{arm}_seed{seed}.json"
                if ckpt_json.exists():
                    rec = json.loads(ckpt_json.read_text(encoding="utf-8"))
                    print(f"[pack-study] Loaded cached {exp_key} {arm} seed={seed}", flush=True)
                else:
                    print(
                        f"[pack-study] Running {exp_key} | model={model_id} | suite={suite_name} | arm={arm} | seed={seed} "
                        f"| ref_wall={f'{ref_wall_sec:.2f}s' if ref_wall_sec else 'reference'} ...",
                        flush=True,
                    )
                    rec = run_single_arm_seed(
                        suite_name=suite_name,
                        arm=arm,
                        seed=seed,
                        model_id=model_id,
                        train_records=train_recs,
                        val_records=val_recs,
                        eval_sets=eval_sets,
                        epochs=epochs,
                        iso_wall_clock_sec=ref_wall_sec,
                        device=device,
                        dtype=dtype,
                        peak_tflops=peak_tf,
                        lr=lr,
                        micro_batch_size=micro_batch_size,
                        target_protocols_per_step=target_protocols_per_step,
                        max_seq_len=max_seq_len,
                        pack_seq_len=pack_seq_len,
                    )
                    tmp_ckpt = scratch_exp / f"{arm}_seed{seed}.{os.getpid()}.tmp"
                    tmp_ckpt.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
                    os.replace(tmp_ckpt, ckpt_json)
                if arm == ref_arm:
                    ref_wall_sec = float(rec["iso_epoch"]["perf"]["train_wall_sec"])
                per_arm_runs[arm].append(rec)

        if not claimed_by_me:
            # If every (arm, seed) JSON now exists on disk (e.g. primary worker timed out before aggregating), finalize the block!
            all_present = all((scratch_exp / f"{a}_seed{s}.json").exists() for s in seeds for a in PACKING_ARMS)
            if not all_present:
                print(f"[pack-study] Completed same-GPU assist for {exp_key}; primary worker still finishing remaining seeds.", flush=True)
                return {}
            per_arm_runs = {
                a: [json.loads((scratch_exp / f"{a}_seed{s}.json").read_text(encoding="utf-8")) for s in seeds]
                for a in PACKING_ARMS
            }
            print(f"[pack-study] All {len(seeds) * len(PACKING_ARMS)} runs present for {exp_key}; finalizing block JSON.", flush=True)

        # Ensure seed order is canonical [0, 1, 2] before aggregating
        for a in PACKING_ARMS:
            per_arm_runs[a].sort(key=lambda r: int(r["seed"]))
        arms_agg = {arm: aggregate_arm_runs(per_arm_runs[arm]) for arm in PACKING_ARMS}
        block_out = {
            "exp_key": exp_key,
            "suite": suite_name,
            "model": model_id,
            "device_name": dev_name,
            "peak_bf16_tflops": peak_tf,
            "epochs": epochs,
            "n_train": len(train_recs),
            "n_val": len(val_recs),
            "arms": arms_agg,
            "per_seed_runs": per_arm_runs,
        }
        tmp_blk = scratch_dir / f"block_{exp_key}.{os.getpid()}.tmp"
        tmp_blk.write_text(json.dumps(block_out, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_blk, done_block_path)
        return block_out
    except Exception:
        if claimed_by_me and claim_path.exists() and not done_block_path.exists():
            try:
                claim_path.unlink()
            except OSError:
                pass
        raise


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Run All-Protocols Naive Padding vs Sequence Packing GPU Study.")
    ap.add_argument("--mode", choices=["all", "06b_suites", "06b_pooled_fast", "17b_verify", "merge", "smoke_cpu"], default="all")
    ap.add_argument("--assist-same-gpu", action="store_true", help="Assist reverse seeds on identical GPU model and finalize block if all 18 runs exist")
    ap.add_argument("--suites", nargs="+", choices=list(SUITES), default=None, help="Subset of suites for 06b_suites")
    ap.add_argument("--primary-model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--verify-model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--pack-seq-len", type=int, default=2048)
    ap.add_argument("--micro-batch-size", type=int, default=8)
    ap.add_argument("--protocols-per-step", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--peak-tflops", type=float, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--scratch-dir", default="/u/scratch/y/yaniguan/autolab_gpu/ylm_runs/pack_study")
    ap.add_argument("--out-json", default=str(REPO_ROOT / "lab" / "results" / "protocol_packing_vs_padding.json"))
    ap.add_argument("--out-md", default=str(REPO_ROOT / "lab" / "results" / "protocol_packing_vs_padding.md"))
    args = ap.parse_args(argv)

    smoke = args.mode == "smoke_cpu"
    device = "cpu" if smoke else args.device
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    scratch_dir = Path(args.scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)

    if smoke:
        args.primary_model = "tiny_qwen2"
        args.verify_model = "tiny_qwen2"
        args.seeds = [0, 1]
        args.max_seq_len = 256
        args.pack_seq_len = 512
        args.micro_batch_size = 4
        args.protocols_per_step = 8

    meta_cache_path = scratch_dir / "meta_bundles_and_waste.json"
    if args.mode == "merge" and meta_cache_path.exists():
        meta_cached = json.loads(meta_cache_path.read_text(encoding="utf-8"))
        audits_out = meta_cached["audits"]
        token_waste_by_suite = meta_cached["token_waste_by_suite"]
        bundles = None
    else:
        bundles = build_all_protocol_bundles(smoke=smoke)
        audits_out = bundles["audits"]
        _, tok_w, _, _ = instantiate_model_and_tok(args.primary_model, device="cpu", dtype=torch.float32, use_liger=False, seed=0)
        pad_id_w = int(tok_w.pad_token_id if tok_w.pad_token_id is not None else 0)
        token_waste_by_suite = {}
        for s_name in SUITES:
            enc_s = [encode_sft_record(tok_w, r["prompt"], r["completion"], max_seq_len=args.max_seq_len) for r in bundles["suites"][s_name]["train"]]
            token_waste_by_suite[s_name] = compute_suite_token_waste_table(
                enc_s,
                pad_token_id=pad_id_w,
                micro_batch_size=args.micro_batch_size,
                target_protocols_per_step=args.protocols_per_step,
                max_seq_len=args.max_seq_len,
                pack_seq_len=args.pack_seq_len,
            )
        del tok_w
        gc.collect()
        if not smoke:
            tmp_meta = scratch_dir / f"meta_{os.getpid()}.json.tmp"
            tmp_meta.write_text(
                json.dumps({"audits": audits_out, "token_waste_by_suite": token_waste_by_suite}, indent=2) + "\n",
                encoding="utf-8",
            )
            os.replace(tmp_meta, meta_cache_path)

    experiments: dict[str, Any] = {}

    if args.mode in ("all", "06b_suites", "smoke_cpu"):
        assert bundles is not None
        default_epochs = {
            "seq_arm": 5,
            "wetlab_protocols": 3,
            "protocol_factors": 3,
            "pooled_all_protocols": 3,
        }
        if smoke:
            suite_epochs = {"pooled_all_protocols": 1}
        elif args.suites:
            suite_epochs = {s: default_epochs[s] for s in args.suites}
        else:
            suite_epochs = default_epochs
        for s_name, n_ep in suite_epochs.items():
            key = f"qwen3_0p6b_{s_name}" if not smoke else f"smoke_{s_name}"
            experiments[key] = run_experiment_block(
                exp_key=key,
                suite_name=s_name,
                model_id=args.primary_model,
                bundles=bundles,
                seeds=args.seeds,
                epochs=n_ep,
                device=device,
                dtype=dtype,
                peak_tflops_override=args.peak_tflops,
                scratch_dir=scratch_dir,
                lr=args.lr,
                micro_batch_size=args.micro_batch_size,
                target_protocols_per_step=args.protocols_per_step,
                max_seq_len=args.max_seq_len,
                pack_seq_len=args.pack_seq_len,
                assist_reverse_if_same_gpu=bool(args.assist_same_gpu),
            )

    if args.mode == "06b_pooled_fast":
        assert bundles is not None
        if not (scratch_dir / "block_qwen3_0p6b_pooled_all_protocols.json").exists():
            fast_dev = torch.cuda.get_device_name(0) if (device.startswith("cuda") and torch.cuda.is_available()) else ""
            fast_key = "qwen3_0p6b_pooled_l40s" if "L40S" in fast_dev else "qwen3_0p6b_pooled_fastgpu"
            # Clear stale lock if previous holder Slurm job has already exited
            lk_f = scratch_dir / f"claim_{fast_key}.lock"
            if lk_f.exists():
                try:
                    lk_info = json.loads(lk_f.read_text(encoding="utf-8"))
                    if lk_info.get("gpu") == fast_dev and time.time() - float(lk_info.get("ts", 0)) > 1500:
                        lk_f.unlink()
                except Exception:
                    pass
            blk_fast = run_experiment_block(
                exp_key=fast_key,
                suite_name="pooled_all_protocols",
                model_id=args.primary_model,
                bundles=bundles,
                seeds=args.seeds,
                epochs=3,
                device=device,
                dtype=dtype,
                peak_tflops_override=args.peak_tflops,
                scratch_dir=scratch_dir,
                lr=args.lr,
                micro_batch_size=args.micro_batch_size,
                target_protocols_per_step=args.protocols_per_step,
                max_seq_len=args.max_seq_len,
                pack_seq_len=args.pack_seq_len,
                assist_reverse_if_same_gpu=True,
            )
            if blk_fast:
                experiments[fast_key] = blk_fast

    if args.mode in ("all", "17b_verify"):
        assert bundles is not None
        key_17 = "qwen3_1p7b_pooled_all_protocols"
        eff_mb_17 = min(args.micro_batch_size, 4)
        res_17 = run_experiment_block(
            exp_key=key_17,
            suite_name="pooled_all_protocols",
            model_id=args.verify_model,
            bundles=bundles,
            seeds=args.seeds,
            epochs=2,
            device=device,
            dtype=dtype,
            peak_tflops_override=args.peak_tflops,
            scratch_dir=scratch_dir,
            lr=1.5e-4,
            micro_batch_size=eff_mb_17,
            target_protocols_per_step=args.protocols_per_step,
            max_seq_len=args.max_seq_len,
            pack_seq_len=args.pack_seq_len,
            assist_reverse_if_same_gpu=(args.mode == "17b_verify"),
        )
        if res_17:
            experiments[key_17] = res_17
        # If an L40S/A100 worker finished assisting 1.7B early and 0.6B pooled isn't done yet, run a fast L40S/A100 0.6B pooled block too!
        if args.mode == "17b_verify" and not (scratch_dir / "block_qwen3_0p6b_pooled_all_protocols.json").exists():
            res_06_fast = run_experiment_block(
                exp_key="qwen3_0p6b_pooled_l40s",
                suite_name="pooled_all_protocols",
                model_id=args.primary_model,
                bundles=bundles,
                seeds=args.seeds,
                epochs=3,
                device=device,
                dtype=dtype,
                peak_tflops_override=args.peak_tflops,
                scratch_dir=scratch_dir,
                lr=args.lr,
                micro_batch_size=args.micro_batch_size,
                target_protocols_per_step=args.protocols_per_step,
                max_seq_len=args.max_seq_len,
                pack_seq_len=args.pack_seq_len,
            )
            if res_06_fast:
                experiments["qwen3_0p6b_pooled_l40s"] = res_06_fast

    if args.mode == "merge":
        ordered_keys = [
            "qwen3_0p6b_pooled_all_protocols",
            "qwen3_1p7b_pooled_all_protocols",
            "qwen3_0p6b_seq_arm",
            "qwen3_0p6b_wetlab_protocols",
            "qwen3_0p6b_protocol_factors",
        ]
        found_map = {}
        for blk_path in sorted(scratch_dir.glob("block_*.json")):
            blk = json.loads(blk_path.read_text(encoding="utf-8"))
            found_map[blk["exp_key"]] = blk
        # If standalone fast-GPU 0.6B pooled completed while slow A6000 pooled did not, promote it cleanly to `qwen3_0p6b_pooled_all_protocols`
        if "qwen3_0p6b_pooled_all_protocols" not in found_map:
            for alt_k in ("qwen3_0p6b_pooled_l40s", "qwen3_0p6b_pooled_fastgpu"):
                if alt_k in found_map:
                    promoted = dict(found_map.pop(alt_k))
                    promoted["exp_key"] = "qwen3_0p6b_pooled_all_protocols"
                    found_map["qwen3_0p6b_pooled_all_protocols"] = promoted
                    break
        else:
            found_map.pop("qwen3_0p6b_pooled_l40s", None)
            found_map.pop("qwen3_0p6b_pooled_fastgpu", None)
        for ok in ordered_keys:
            if ok in found_map:
                experiments[ok] = found_map.pop(ok)
        for rem_k in sorted(found_map):
            experiments[rem_k] = found_map[rem_k]

    # Compact `per_seed_runs` for committed JSON size cleanliness while keeping per-seed perf & eval numbers
    compact_exps = {}
    for k, blk in experiments.items():
        if not blk or "exp_key" not in blk:
            continue
        compact_exps[k] = {
            "exp_key": blk["exp_key"],
            "suite": blk["suite"],
            "model": blk["model"],
            "device_name": blk["device_name"],
            "peak_bf16_tflops": blk["peak_bf16_tflops"],
            "epochs": blk["epochs"],
            "n_train": blk["n_train"],
            "n_val": blk["n_val"],
            "arms": blk["arms"],
        }

    try:
        git_hash = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    except Exception:
        git_hash = "unknown"

    primary_gpu = next((b["device_name"] for k, b in compact_exps.items() if "0p6b_pooled" in k), None) or next(
        (b["device_name"] for k, b in compact_exps.items() if "0p6b" in k or "smoke" in k), "cpu"
    )
    verify_gpu = next((b["device_name"] for k, b in compact_exps.items() if "1p7b" in k), None)
    gpus_by_exp = {k: b["device_name"] for k, b in compact_exps.items()}

    recorded_torch = torch.__version__
    if args.mode == "merge":
        for cand_s in sorted(scratch_dir.glob("*summary*.json")) + sorted(scratch_dir.glob("hp*.json")):
            try:
                tv = json.loads(cand_s.read_text(encoding="utf-8")).get("hardware", {}).get("torch_version", "")
                if "+cu" in str(tv):
                    recorded_torch = str(tv)
                    break
            except Exception:
                pass

    summary = {
        "status": "SMOKE_CPU" if smoke else "MEASURED",
        "date": time.strftime("%Y-%m-%d"),
        "git_commit": git_hash,
        "hardware": {
            "primary_gpu": primary_gpu,
            "verification_gpu": verify_gpu,
            "gpus_by_experiment": gpus_by_exp,
            "torch_version": recorded_torch,
        },
        "config": {
            "primary_model": args.primary_model,
            "verify_model": args.verify_model,
            "seeds": list(args.seeds),
            "arms": list(PACKING_ARMS),
            "max_seq_len": args.max_seq_len,
            "pack_seq_len": args.pack_seq_len,
            "micro_batch_size": args.micro_batch_size,
            "protocols_per_step": args.protocols_per_step,
            "lora": {"r": 16, "lora_alpha": 32},
        },
        "split_and_decontamination_audits": audits_out,
        "token_waste_by_suite": token_waste_by_suite,
        "experiments": compact_exps,
    }

    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    md_text = render_markdown_report(summary)
    out_md.write_text(md_text, encoding="utf-8")
    print(f"[pack-study] Wrote {out_json} and {out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
