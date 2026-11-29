"""Offline CPU unit tests for M1-M4 config, OCSR context builder, paired statistics, and protocol_qa bridge."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from lab import distill, molecule_context as mc, protocol_qa as pqa, run_m2_molecule_context as m2

ROOT = Path(__file__).resolve().parents[1]


def test_m1_baselines_config_has_teachers_and_students():
    cfg_path = ROOT / "lab" / "configs" / "m1_baselines.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert 2 <= len(cfg["teachers"]) <= 3
    assert 2 <= len(cfg["students"]) <= 3
    for st in cfg["students"]:
        assert 0.5 <= float(st["params_b"]) <= 8.0
    assert set(cfg["labbench"]["families"]) == {"ProtocolQA", "CloningScenarios", "SeqQA"}
    assert set(cfg["bioprobench"]["tasks"]) == {"PQA", "ORD", "ERR"}


def test_distill_protocol_config_populates_real_models_and_passes_dry_run():
    cfg_path = ROOT / "lab" / "configs" / "distill_protocol.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert "TBD" not in cfg["teacher"]["model"]
    assert "TBD" not in cfg["student"]["model"]
    assert 1 <= cfg["student"]["min_params_b"] <= cfg["student"]["params_b"] <= cfg["student"]["max_params_b"] <= 8
    assert distill.main(["--config", str(cfg_path), "--dry-run"]) == 0


def test_m2_chemical_detection_ocsr_v1_filtering_and_paired_stats(tmp_path: Path):
    chems = m2.detect_chemicals("Add 20 uL DMSO and purge headspace with dry argon before adding ethanol.")
    cids = {c[0] for c in chems}
    assert {"dmso", "argon", "ethanol"} <= cids

    ocsr_out = tmp_path / "ocsr_v1.jsonl"
    ok_refs = m2.build_ocsr_v1_jsonl(
        [
            ("ethanol", "CCO", 0.92, True),
            ("iptg", "CC(C)S[C@@H]1O[C@H](CO)[C@H](O)[C@H](O)[C@H]1O", 0.88, True),
            ("low_conf_reject", "c1ccccc1", 0.15, False),
        ],
        ocsr_out,
    )
    assert [r.source_id for r in ok_refs] == ["ethanol", "iptg"]
    assert "stereo" in ok_refs[1].flags

    block = mc.context_block(ok_refs)
    item = {"id": "p1", "task": "mcq", "question": "Which solvent?", "choices": ["Water", "Ethanol"], "answer": "B"}
    p_no = pqa.build_prompt(item)
    p_yes = pqa.build_prompt(item, molecule_block=block, physics_lines=["[physics] argon: 20 of 20 steps."])
    assert "Molecules (from OCSR" not in p_no
    assert p_yes.index("Molecules (from OCSR") < p_yes.index("[physics]") < p_yes.index("Question:")

    # Paired bootstrap & McNemar stats
    y0 = [0, 0, 1, 0, 1, 0, 0, 1, 0, 1]
    y1 = [1, 1, 1, 1, 1, 1, 0, 1, 1, 1]
    st = m2.paired_bootstrap_ci(y0, y1, n_boot=500, seed=0)
    assert st["gained_with_context"] == 5 and st["lost_with_context"] == 0
    assert st["delta_with_minus_without"] == pytest.approx(0.5)
    assert st["mcnemar_p_two_sided"] < 0.10
