"""Tests for GroupProgModel, shipped generative <vec> checkpoint, and measured scaling/interface studies."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

import src  # noqa: F401
from e3nn import o3
from src.prog import GroupProgModel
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


def test_group_prog_model_o3_equivariance_and_permutation(float64_default):
    g = torch.Generator().manual_seed(7)
    B, N, T, d = 3, 6, 5, 16
    Z = torch.randint(1, 10, (B, N), generator=g)
    pos = torch.randn((B, N, 3), generator=g, dtype=torch.float64) * 2.5
    mask = torch.ones((B, N), dtype=torch.bool)
    mask[0, -1] = False
    text = torch.randn((B, T, d), generator=g, dtype=torch.float64)
    tmask = torch.ones((B, T), dtype=torch.bool)

    model = GroupProgModel(
        text_dim=d,
        hidden_irreps="8x0e + 2x0o + 4x1o + 2x1e + 2x2e",
        n_layers=2,
        d=32,
        key=16,
    )
    # Bias task head toward the 4th operator ("group") on at least one sample
    with torch.no_grad():
        model.task_head[-1].bias.copy_(torch.tensor([-2.0, -2.0, -2.0, 3.0], dtype=torch.float64))

    for training in (True, False):
        model.train(training)
        R = -o3.rand_matrix()
        assert torch.det(R) < 0
        y0, aux0 = model(Z, pos, mask, text, tmask)
        yr, _ = model(Z, pos @ R.T, mask, text, tmask)
        assert "group_logits" in aux0
        assert (yr - y0 @ R.T).abs().max() < 1e-8

        perm = torch.tensor([2, 0, 1, 4, 3, 5])
        yp, _ = model(Z[:, perm], pos[:, perm], mask[:, perm], text, tmask)
        assert (yp - y0).abs().max() < 1e-8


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


def test_interface_study_models_supervision_and_synonym_rules(float64_default):
    import importlib.util

    s64_path = REPO_ROOT / "scripts" / "64_interface_generalization_study.py"
    spec = importlib.util.spec_from_file_location("study64", s64_path)
    assert spec is not None and spec.loader is not None
    study64 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study64)

    assert "ylm_matscibert_s0.pt" in (study64.__doc__ or "")
    assert "ylm_minilm_s0.pt" not in (study64.__doc__ or "")

    ood_spec, ood_sha = study64.load_ood_templates(REPO_ROOT / "data" / "ood_templates_v1.json")
    ig = json.loads((REPO_ROOT / "results" / "interface_generalization" / "results.json").read_text(encoding="utf-8"))
    assert ood_sha == ig["ood_templates_sha256"]
    for task_k in ("force", "diff", "proj", "group"):
        assert len(ood_spec["templates"][task_k]) >= 10

    # Check synonym + group rule parser on methanol (CH3OH) in bohr
    methanol_Z = [6, 8, 1, 1, 1, 1]
    methanol_pos = [
        [0.0, 0.0, 0.0],
        [2.68, 0.0, 0.0],
        [-1.02, 1.77, 0.0],
        [-1.02, -0.88, 1.53],
        [-1.02, -0.88, -1.53],
        [3.60, 1.55, 0.0],
    ]
    mol = study64.connectivity_mol(methanol_Z, methanol_pos)
    lex = ood_spec["synonym_lexicon"]
    t_frc, a_frc, _ = study64.resolve_program_with_synonyms(
        "Compute the instantaneous force vector acting upon the oxygen center connected to one carbon and one hydrogen.",
        mol,
        lex,
    )
    assert t_frc == 0 and a_frc[0] == 1
    t_grp, _, gm_grp = study64.resolve_program_with_synonyms(
        "Sum the force vectors acting on all hydrogen centers in the structure.",
        mol,
        lex,
    )
    assert t_grp == 3
    assert gm_grp[:6].tolist() == [0.0, 0.0, 1.0, 1.0, 1.0, 1.0]

    # Check return_aux, fast-path parity, O(3) equivariance, and matched/output_only losses
    g = torch.Generator().manual_seed(11)
    B, N, T, d_txt = 3, 5, 4, 16
    irreps = o3.Irreps("6x0e + 2x0o + 4x1o + 2x1e")
    x = irreps.randn(B, N, -1)
    pos = torch.randn((B, N, 3), generator=g, dtype=torch.float64)
    amask = torch.ones((B, N), dtype=torch.bool)
    amask[0, -1] = False
    t_pad = torch.randn((B, T, d_txt), generator=g, dtype=torch.float64)
    t_mask = torch.ones((B, T), dtype=torch.bool)

    inv_x = study64.invariants(x, irreps)
    x_1o_t = study64.extract_1o_transposed(x, irreps)
    R = -o3.rand_matrix()
    D = irreps.D_from_matrix(R)
    x_rot = torch.einsum("ij,bnj->bni", D, x)

    for cls in (study64.FrozenOptA, study64.FrozenOptBCLite):
        m = cls(d_txt, irreps).eval()
        y_std, aux_std = m(x, pos, amask, t_pad, t_mask, return_aux=True)
        y_fast, aux_fast = m(
            x, pos, amask, t_pad, t_mask, inv_x=inv_x, x_1o_t=x_1o_t, return_aux=True
        )
        assert (y_std - y_fast).abs().max() < 1e-10
        assert (aux_std["per_atom_V"] - aux_fast["per_atom_V"]).abs().max() < 1e-10
        assert len(aux_std["ptr_logits"]) >= 1

        y_rot, aux_rot = m(x_rot, pos @ R.T, amask, t_pad, t_mask, return_aux=True)
        assert (y_rot - y_std @ R.T).abs().max() < 1e-8
        assert (aux_rot["per_atom_V"] - aux_std["per_atom_V"] @ R.T).abs().max() < 1e-8

        b_target = torch.randn((B, 3), generator=g, dtype=torch.float64)
        b_task = torch.tensor([0, 1, 3], dtype=torch.long)
        b_atoms = torch.tensor([[0, 1], [1, 2], [-1, -1]], dtype=torch.long)
        b_gmask = torch.zeros((B, N), dtype=torch.float64)
        b_gmask[2, :2] = 1.0
        b_forces = torch.randn((B, N, 3), generator=g, dtype=torch.float64)
        b_fknown = amask.clone()

        l_out = study64.compute_arm_loss(
            "optBC_cont", "output_only", y_std, aux_std, b_target, b_task, b_atoms, b_gmask, amask, b_fknown, b_forces, 1.0
        )
        l_mat = study64.compute_arm_loss(
            "optBC_cont", "matched", y_std, aux_std, b_target, b_task, b_atoms, b_gmask, amask, b_fknown, b_forces, 1.0
        )
        assert l_mat.item() > l_out.item()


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
        "results_baselines.md",
        "checkpoints/generative_v0/README.md",
        "docs/notes/README.md",
    ):
        txt = (REPO_ROOT / rel_doc).read_text(encoding="utf-8")
        assert "Issues #56, #58" not in txt
        assert "#56, #58" not in txt
