"""Tests for GroupProgModel, shipped generative <vec> checkpoint, and measured scaling/interface studies."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

import src  # noqa: F401
from src.tasks.tokenizer import CharTokenizer
from src.toolkit.ingest import StructureFrame
from src.toolkit.probe import YLMProbe
from src.ylm_lm import YLMCausalLM, YLMConfig

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def float64_default():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)


def test_load_v0_encoder_into_ylm_causal_lm():
    tok = CharTokenizer()
    cfg = YLMConfig(
        mode="xattnA",
        lm="tiny",
        vocab_size=tok.vocab_size,
        n_positions=128,
        n_layer=2,
        n_embd=64,
        n_head=2,
        encoder="small",
        n_elements=100,
        vec_readout=True,
        vec_token_id=tok.vec_id,
    )
    model = YLMCausalLM(cfg)
    scale = model.load_v0_encoder(str(REPO_ROOT / "checkpoints" / "v0" / "ylm_minilm_s0.pt"), freeze=True)
    assert scale.shape == (2,)
    assert not any(p.requires_grad for p in model.irreps.encoder.parameters())


def test_shipped_generative_v0_checkpoint_and_o3_probe():
    ckpt_dir = REPO_ROOT / "checkpoints" / "generative_v0"
    assert (ckpt_dir / "model.pt").exists()
    assert (ckpt_dir / "config.json").exists()
    res_json = json.loads((ckpt_dir / "results.json").read_text(encoding="utf-8"))
    assert res_json["status"] == "MEASURED"
    assert res_json["test"]["vec_emission_rate"] >= 0.95
    assert res_json["test"]["dipole"]["cosine"] > 0.95
    assert res_json["test"]["force"]["cosine"] > 0.20

    probe = YLMProbe.from_checkpoint(ckpt_dir, device="cpu")
    water = StructureFrame(
        Z=[8, 1, 1],
        pos_bohr=[[0.0, 0.0, 0.0], [1.81, 0.0, 0.0], [-0.45, 1.75, 0.0]],
        label="water",
    )
    out = probe.ask(water, "What is the dipole moment of the molecule?", verify_o3=True)
    assert out.engine == "causal_lm"
    assert "<vec>" in out.answer
    assert len(out.vectors) >= 1
    assert out.vectors[0].unit == "Debye"
    assert out.o3_check is not None and out.o3_check.passed


def test_measured_interface_and_scaling_artifacts_present():
    ig = json.loads((REPO_ROOT / "results" / "interface_generalization" / "results.json").read_text(encoding="utf-8"))
    assert ig["status"] == "MEASURED"
    assert ig["ood_templates_file"] == "data/ood_templates_v1.json"
    assert len(ig["data_seeds"]) >= 3
    assert len(ig["model_seeds"]) >= 3
    assert len(ig["seeds"]) >= 9

    for mode in ("native", "matched", "output_only"):
        assert mode in ig
        block = ig[mode]
        assert "supervision_by_arm" in block
        assert "per_template_ood" in block
        assert len(block["per_template_ood"]) >= 40
        for arm in ("rule_exec", "rule_exec+syn", "optA_cont", "optBC_cont", "group_prog"):
            assert arm in block["supervision_by_arm"]
            assert arm in block["interfaces"]
            for split_name, stats in block["interfaces"][arm].items():
                assert stats["n_runs"] >= 9
                lo, hi = stats["cosine_ci95"]
                assert lo <= stats["cosine_mean"] + 1e-6
                assert stats["cosine_mean"] <= hi + 1e-6

    matched_if = ig["matched"]["interfaces"]
    out_only_if = ig["output_only"]["interfaces"]
    assert matched_if["rule_exec"]["rigid_single"]["parse_rate"] > 0.90
    assert matched_if["rule_exec+syn"]["ood_synonym_single"]["parse_rate"] > 0.90
    assert matched_if["rule_exec+syn"]["group_ood"]["parse_rate"] > 0.85
    assert matched_if["rule_exec+syn"]["ood_synonym_single"]["cosine_mean"] > 0.80

    # Auxiliary pointer + per-atom force supervision lifts both continuous and neuro-symbolic arms,
    # and two-pointer interfaces beat single-pointer optA_cont on two-atom compositional queries.
    assert matched_if["optBC_cont"]["ood_synonym_single"]["cosine_mean"] > (
        out_only_if["optBC_cont"]["ood_synonym_single"]["cosine_mean"] + 0.20
    )
    assert matched_if["group_prog"]["ood_synonym_single"]["cosine_mean"] > (
        out_only_if["group_prog"]["ood_synonym_single"]["cosine_mean"] + 0.20
    )
    assert matched_if["optBC_cont"]["ood_synonym_comp"]["cosine_mean"] > (
        matched_if["optA_cont"]["ood_synonym_comp"]["cosine_mean"] + 0.10
    )
    assert matched_if["group_prog"]["ood_synonym_comp"]["cosine_mean"] > (
        matched_if["optA_cont"]["ood_synonym_comp"]["cosine_mean"] + 0.10
    )

    sc = json.loads((REPO_ROOT / "results" / "scaling" / "results.json").read_text(encoding="utf-8"))
    assert sc["status"] == "MEASURED"
    fc_p = sc["models"]["Option C (fully_connected)"]["cross_attn_params"]
    cw_p = sc["models"]["Option C (channelwise)"]["cross_attn_params"]
    assert fc_p > 10 * cw_p


def test_same_split_eval_ids_and_issue_117_docs():
    import importlib.util

    ckpt_dir = REPO_ROOT / "checkpoints" / "generative_v0"
    eval_ids_file = ckpt_dir / "eval_ids.json"
    comp_file = ckpt_dir / "same_split_comparison.json"
    assert eval_ids_file.exists()
    assert comp_file.exists()

    eval_ids = json.loads(eval_ids_file.read_text(encoding="utf-8"))
    comp = json.loads(comp_file.read_text(encoding="utf-8"))
    assert comp["status"] == "MEASURED"
    assert len(eval_ids["splits"]["test"]) == 200
    assert len(eval_ids["splits"]["test_heldout"]) == 200
    assert "generative_v0" in comp["models"]
    assert "ylm_matscibert_s0" in comp["models"]
    assert comp["models"]["ylm_matscibert_s0"]["eval_rotations_1"]["test"]["dipole"]["n"] == 100
    assert comp["models"]["ylm_matscibert_s0"]["eval_rotations_1"]["test"]["force"]["n"] == 100
    assert comp["models"]["ylm_matscibert_s0"]["eval_rotations_1"]["force_cosine_test"] if "force_cosine_test" in comp["models"]["ylm_matscibert_s0"]["eval_rotations_1"] else comp["models"]["ylm_matscibert_s0"]["eval_rotations_1"]["test"]["force"]["cosine"] > 0.90

    s09_path = REPO_ROOT / "scripts" / "09_eval_checkpoint.py"
    spec = importlib.util.spec_from_file_location("eval09", s09_path)
    assert spec is not None and spec.loader is not None
    eval09 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eval09)

    id_space, parsed = eval09.parse_eval_ids_payload(eval_ids)
    assert id_space == "global"
    assert len(parsed["test"]) == 200

    fake_questions = [
        {"split": "train", "task": "dipole", "question": "q0"},
        {"split": "test", "task": "dipole", "question": "q1"},
        {"split": "test", "task": "force", "question": "q2"},
        {"split": "test", "task": "force", "question": "q3"},
    ]
    fake_split = {"mol": torch.tensor([10, 20, 30]), "task": torch.tensor([0, 1, 1])}
    sub_global = eval09.subset_split_by_ids(fake_split, fake_questions, "test", [3, 1], id_space="global")
    assert sub_global["mol"].tolist() == [30, 10]
    sub_local = eval09.subset_split_by_ids(fake_split, fake_questions, "test", [2, 0], id_space="split_index")
    assert sub_local["mol"].tolist() == [30, 10]

    for rel_doc in (
        "README.md",
        "checkpoints/generative_v0/README.md",
    ):
        txt = (REPO_ROOT / rel_doc).read_text(encoding="utf-8")
        assert "Issues #56, #58" not in txt
        assert "#56, #58" not in txt
