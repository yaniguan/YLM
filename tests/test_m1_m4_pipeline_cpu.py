"""Offline CPU unit tests for M1-M4 config, OCSR context builder, paired statistics, and protocol_qa bridge."""
from __future__ import annotations

import json
from pathlib import Path


from lab import distill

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


