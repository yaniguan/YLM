"""Regression tests for audit follow-up Issues #118, #119, #120, and #121."""
from __future__ import annotations

import importlib.util
import io
import json
import math
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tarfile

import numpy as np
import pytest
import torch

import src  # noqa: F401
from src.baselines import zero_vector_metrics
from src.toolkit.cli import build_parser, main as cli_main
from src.toolkit.ingest import ANGSTROM_TO_BOHR, StructureFrame
from src.toolkit.probe import (
    DEFAULT_QM9_TRAINED_ELEMENTS,
    YLMProbe,
    _check_and_prepare_elements,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(rel_path: str, mod_name: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Issue #118: Fail-closed HF text encoder loading, --allow-text-fallback, --allow-download
# ---------------------------------------------------------------------------


def test_issue_118_offline_empty_hf_cache_fails_closed_and_allow_text_fallback_marks_degraded(
    tmp_path: Path, monkeypatch, capsys
):
    empty_hf = tmp_path / "empty_hf_cache"
    empty_hf.mkdir()
    monkeypatch.setenv("HF_HOME", str(empty_hf))
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(empty_hf / "hub"))
    monkeypatch.setenv("TRANSFORMERS_CACHE", str(empty_hf / "transformers"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

    # 1) Default probe load raises RuntimeError naming the missing HF encoder
    with pytest.raises(RuntimeError, match=r"m3rg-iitd/matscibert"):
        YLMProbe.default()

    with pytest.raises(RuntimeError, match=r"sentence-transformers/all-MiniLM-L6-v2"):
        YLMProbe.from_checkpoint(REPO_ROOT / "checkpoints" / "v0" / "ylm_minilm_s0.pt")

    # 2) Subprocess CLI invocation exits non-zero naming the missing encoder
    env = dict(os.environ)
    env["HF_HOME"] = str(empty_hf)
    env["HUGGINGFACE_HUB_CACHE"] = str(empty_hf / "hub")
    env["TRANSFORMERS_CACHE"] = str(empty_hf / "transformers")
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.toolkit.cli",
            "ask",
            str(REPO_ROOT / "examples" / "water.xyz"),
            "What is the force on the oxygen atom?",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "m3rg-iitd/matscibert" in proc.stderr

    # 3) Explicit --allow-text-fallback succeeds, prints warning to stderr, sets degraded=True,
    #    and labels o3_check as "symmetry check only" in both JSON and HTML report.
    capsys.readouterr()
    html_out = tmp_path / "degraded_water.html"
    json_out = tmp_path / "degraded_water.json"
    rc = cli_main([
        "ask",
        str(REPO_ROOT / "examples" / "water.xyz"),
        "What is the force on the oxygen atom?",
        "--allow-text-fallback",
        "--verify-o3",
        "--html",
        str(html_out),
        "--json",
        str(json_out),
    ])
    captured = capsys.readouterr()
    assert rc == 0
    assert "WARNING:" in captured.err
    assert "m3rg-iitd/matscibert" in captured.err

    printed = json.loads(captured.out)
    assert printed["degraded"] is True
    assert any("m3rg-iitd/matscibert" in w for w in printed["warnings"])
    assert printed["o3_check"]["note"] == "symmetry check only"

    saved_json = json.loads(json_out.read_text(encoding="utf-8"))
    assert saved_json["degraded"] is True
    assert saved_json["o3_check"]["note"] == "symmetry check only"

    html_doc = html_out.read_text(encoding="utf-8")
    assert "DEGRADED" in html_doc
    assert "symmetry check only" in html_doc
    assert "m3rg-iitd/matscibert" in html_doc


def test_issue_118_allow_download_flag_wired_across_all_probe_subcommands(monkeypatch):
    parser = build_parser()
    subcommands_with_args = [
        ["ask", "examples/water.xyz", "What is the dipole?", "--allow-download"],
        ["solvation", "examples/li_ec_shell.xyz", "--allow-download"],
        ["drug", "examples/indole_pocket.xyz", "--allow-download"],
        ["scan-traj", "examples/proton_transfer_traj.extxyz", "--allow-download"],
        ["verify-o3", "examples/water.xyz", "--allow-download"],
        ["audit-physics", "water_c2v", "--allow-download"],
        ["serve", "--allow-download"],
    ]
    for argv in subcommands_with_args:
        ns = parser.parse_args(argv)
        assert ns.allow_download is True

    # Verify allow_download=True forwards local_files_only=False to Hugging Face loaders
    recorded_calls: list[tuple[str, bool]] = []

    class _DummyTokenizer:
        def __call__(self, q, return_tensors="pt"):
            return {"input_ids": torch.tensor([[101, 200, 102]])}

        def convert_ids_to_tokens(self, ids):
            return ["[CLS]", "word", "[SEP]"]

    class _DummyModel:
        class config:
            hidden_size = 768

        def eval(self):
            return self

        def __call__(self, **enc):
            class _Out:
                last_hidden_state = torch.zeros(1, 3, 768)

            return _Out()

    import transformers

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda repo_id, local_files_only=True: (recorded_calls.append(("tok", local_files_only)) or _DummyTokenizer()),
    )
    monkeypatch.setattr(
        transformers.AutoModel,
        "from_pretrained",
        lambda repo_id, local_files_only=True: (recorded_calls.append(("mdl", local_files_only)) or _DummyModel()),
    )

    from src.toolkit import cli as cli_mod

    probe = cli_mod._load_probe(None, "cpu", allow_download=True)
    assert probe.text_encoder is not None
    assert probe.text_encoder.using_fallback is False
    assert recorded_calls == [("tok", False), ("mdl", False)]


# ---------------------------------------------------------------------------
# Issue #119: v0 NaN forces / energy documentation, 06b_unpack_release, and group_stats
# ---------------------------------------------------------------------------


def test_issue_119_unpack_release_marks_unasked_forces_and_energy_nan_and_datacard_documents_coverage(
    tmp_path: Path, monkeypatch
):
    mod06b = _load_script("scripts/06b_unpack_release.py", "unpack_06b_test")

    # Build a 2-molecule synthetic v0.1.0 tarball:
    # Mol 0 (water, 3 atoms): dipole + force on atom 0 only (atoms 1 and 2 unasked -> must stay NaN)
    # Mol 1 (CO, 2 atoms): dipole only (atoms 0 and 1 unasked -> must stay NaN)
    split_rows = {
        "train": [
            {
                "id": 0,
                "qm9_index": 10,
                "split": "train",
                "task": "dipole",
                "atom_index": -1,
                "atomic_numbers": [8, 1, 1],
                "positions_bohr": [[0.0, 0.0, 0.0], [1.8, 0.0, 0.0], [-0.4, 1.7, 0.0]],
                "question": "What is the dipole moment?",
                "answer": [0.1, 0.2, -0.3],
            },
            {
                "id": 1,
                "qm9_index": 10,
                "split": "train",
                "task": "force",
                "atom_index": 0,
                "atomic_numbers": [8, 1, 1],
                "positions_bohr": [[0.0, 0.0, 0.0], [1.8, 0.0, 0.0], [-0.4, 1.7, 0.0]],
                "question": "What is the force on the oxygen atom?",
                "answer": [0.05, -0.02, 0.01],
            },
        ],
        "val": [
            {
                "id": 2,
                "qm9_index": 25,
                "split": "val",
                "task": "dipole",
                "atom_index": -1,
                "atomic_numbers": [6, 8],
                "positions_bohr": [[0.0, 0.0, 0.0], [2.1, 0.0, 0.0]],
                "question": "Give the dipole vector.",
                "answer": [-0.4, 0.0, 0.0],
            }
        ],
        "test": [
            {
                "id": 3,
                "qm9_index": 10,
                "split": "test",
                "task": "dipole",
                "atom_index": -1,
                "atomic_numbers": [8, 1, 1],
                "positions_bohr": [[0.0, 0.0, 0.0], [1.8, 0.0, 0.0], [-0.4, 1.7, 0.0]],
                "question": "Predict the dipole.",
                "answer": [0.1, 0.2, -0.3],
            }
        ],
        "test_heldout": [
            {
                "id": 4,
                "qm9_index": 25,
                "split": "test_heldout",
                "task": "dipole",
                "atom_index": -1,
                "atomic_numbers": [6, 8],
                "positions_bohr": [[0.0, 0.0, 0.0], [2.1, 0.0, 0.0]],
                "question": "Report total dipole.",
                "answer": [-0.4, 0.0, 0.0],
            }
        ],
    }

    tar_path = tmp_path / "mini_v0.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        for sp_name, items in split_rows.items():
            raw = ("\n".join(json.dumps(r) for r in items) + "\n").encode("utf-8")
            ti = tarfile.TarInfo(name=f"tensorqa_v0/{sp_name}.jsonl")
            ti.size = len(raw)
            tar.addfile(ti, io.BytesIO(raw))

    monkeypatch.setattr(mod06b, "OFFICIAL_V0_MOLECULE_COUNT", 2)
    monkeypatch.setattr(
        mod06b,
        "verify_official_v0_questions",
        lambda p: {"n_questions": 5, "n_unique_strings": 5, "file_sha256": mod06b.file_sha256(p)},
    )
    labels_out = tmp_path / "qm9_xtb.pkl"
    qs_out = tmp_path / "tensorqa_v0.json"

    # Match dynamic hash check on unpacked synthetic questions
    expected_qs = [
        {"mol": 0, "split": "train", "task": "dipole", "atom": -1, "question": "What is the dipole moment?"},
        {"mol": 0, "split": "train", "task": "force", "atom": 0, "question": "What is the force on the oxygen atom?"},
        {"mol": 1, "split": "val", "task": "dipole", "atom": -1, "question": "Give the dipole vector."},
        {"mol": 0, "split": "test", "task": "dipole", "atom": -1, "question": "Predict the dipole."},
        {"mol": 1, "split": "test_heldout", "task": "dipole", "atom": -1, "question": "Report total dipole."},
    ]
    import hashlib

    synth_sha = hashlib.sha256((json.dumps(expected_qs, indent=0) + "\n").encode("utf-8")).hexdigest()
    monkeypatch.setattr(mod06b, "OFFICIAL_V0_UNPACKED_JSON_SHA256", synth_sha)

    mod06b.unpack_v0_tarball(tar_path, labels_out=labels_out, questions_out=qs_out)
    unpacked = pickle.loads(labels_out.read_bytes())
    assert len(unpacked) == 2

    # Every energy is NaN; dipole is finite; only asked atom 0 of mol 0 has finite forces!
    for lab in unpacked:
        assert math.isnan(lab["energy"])
        assert np.isfinite(lab["dipole"]).all()

    f_mol0 = np.asarray(unpacked[0]["forces"], dtype=np.float64)
    np.testing.assert_allclose(f_mol0[0], [0.05, -0.02, 0.01])
    assert np.isnan(f_mol0[1]).all()
    assert np.isnan(f_mol0[2]).all()

    f_mol1 = np.asarray(unpacked[1]["forces"], dtype=np.float64)
    assert np.isnan(f_mol1).all()

    # Check DATA_CARD.md and script docstrings document exact coverage numbers
    card = (REPO_ROOT / "DATA_CARD.md").read_text(encoding="utf-8")
    assert "57,211" in card
    assert "356,749" in card
    assert "16.0%" in card
    assert "19,843" in card
    assert "NaN" in card
    assert "57,211" in (mod06b.__doc__ or "") and "NaN" in (mod06b.__doc__ or "")


def test_issue_119_group_stats_present_and_min_class_count_guard():
    ig = json.loads((REPO_ROOT / "results" / "interface_generalization" / "results.json").read_text(encoding="utf-8"))
    assert "group_stats" in ig
    gs = ig["group_stats"]
    assert gs["splits"]["group_ood"]["n_items"] == 156
    assert gs["splits"]["group_ood"]["mask_size_histogram"] == {"2": 147, "3": 9}
    assert gs["splits"]["group_ood"]["class_counts"] == {
        "heteroatom": 109,
        "oxygen": 31,
        "nitrogen": 14,
        "carbon": 2,
    }
    assert gs["candidate_molecules_by_class"]["carbon"]["dropped_for_missing_nan_forces"] == 1318

    study64 = _load_script("scripts/64_interface_generalization_study.py", "study64_119")
    assert "2-3 N/O/F" in (study64.__doc__ or "")

    # Verify --min-group-class-count fails loudly when a class has fewer than N items
    fake_labels = [{"numbers": [8, 8, 6, 6], "forces": [[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0], [math.nan] * 3, [math.nan] * 3]}]
    fake_splits = {
        "train": [
            {
                "task_name": "group",
                "question": "Sum forces on all oxygen atoms.",
                "group_mask": np.array([1.0, 1.0] + [0.0] * 27, dtype=np.float32),
                "group_class": "oxygen",
            }
        ],
        "val": [],
        "group_ood": [
            {
                "task_name": "group",
                "question": "Combined force on oxygen centers?",
                "group_mask": np.array([1.0, 1.0] + [0.0] * 27, dtype=np.float32),
                "group_class": "oxygen",
            }
        ],
    }
    with pytest.raises(ValueError, match="min_group_class_count"):
        study64.compute_group_stats({0: ([0], fake_splits)}, fake_labels, min_group_class_count=1)


# ---------------------------------------------------------------------------
# Issue #120: zero_vector_metrics helper and honest zero-vector reporting
# ---------------------------------------------------------------------------


def test_issue_120_zero_vector_metrics_and_committed_zero_rows():
    fixture = np.array([[3.0, -6.0, 0.0], [0.0, 0.0, 9.0]], dtype=np.float64)
    zm = zero_vector_metrics(fixture)
    assert zm["n"] == 2
    assert zm["mae"] == pytest.approx(3.0, abs=1e-12)
    assert zm["mae_orig_frame"] == pytest.approx(3.0, abs=1e-12)
    assert zm["cosine"] is None
    assert zm["cosine_status"] == "undefined"
    assert zm["eq_err_max"] == 0.0

    zm_scaled = zero_vector_metrics(fixture, scale=2.0, n_rot=8, seed=0)
    assert zm_scaled["mae_orig_frame"] == pytest.approx(6.0, abs=1e-12)
    assert zm_scaled["mae"] > 0.0
    assert zm_scaled["cosine"] is None

    # Check results.md, checkpoints/generative_v0/results.json, same_split_comparison.json, and READMEs
    results_md = (REPO_ROOT / "results.md").read_text(encoding="utf-8")
    assert "Zero vector (always 0)" in results_md
    assert "0.04175" in results_md
    assert "undefined" in results_md

    gen_res = json.loads((REPO_ROOT / "checkpoints" / "generative_v0" / "results.json").read_text(encoding="utf-8"))
    assert gen_res["test"]["force"]["zero_vector_mae_ev_ang"] == pytest.approx(2.05, abs=1e-3)
    assert gen_res["test_heldout"]["force"]["zero_vector_mae_ev_ang"] == pytest.approx(2.1998, abs=1e-3)
    assert gen_res["test"]["dipole"]["zero_vector_mae_debye"] == pytest.approx(1.4428, abs=1e-3)
    assert gen_res["test_heldout"]["dipole"]["zero_vector_mae_debye"] == pytest.approx(1.4817, abs=1e-3)

    same_comp = json.loads(
        (REPO_ROOT / "checkpoints" / "generative_v0" / "same_split_comparison.json").read_text(encoding="utf-8")
    )
    assert "zero_vector" in same_comp["models"]

    ig = json.loads((REPO_ROOT / "results" / "interface_generalization" / "results.json").read_text(encoding="utf-8"))
    assert "zero_vector" in ig
    assert ig["zero_vector"]["group_ood"]["cosine_status"] == "undefined"
    assert ig["zero_vector"]["group_ood"]["mae_mean"] == pytest.approx(0.0476, abs=1e-4)

    gen_readme = (REPO_ROOT / "checkpoints" / "generative_v0" / "README.md").read_text(encoding="utf-8")
    assert "Zero vector (always 0)" in gen_readme
    assert "2.0500" in gen_readme and "2.1998" in gen_readme
    assert "not learned a measurable signal" in gen_readme

    root_readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "0.04175" in root_readme
    assert "not learned a measurable force signal" in root_readme


# ---------------------------------------------------------------------------
# Issue #121: Guard untrained elements (Li, S, Cl, etc.) in YLMProbe & CLI
# ---------------------------------------------------------------------------


def test_issue_121_untrained_elements_li_s_cl_warn_degrade_and_never_remap_to_untrained_rows(capsys):
    gen_cfg = json.loads((REPO_ROOT / "checkpoints" / "generative_v0" / "config.json").read_text(encoding="utf-8"))
    assert gen_cfg["trained_elements"] == [1, 6, 7, 8, 9]

    # Never map Na/K -> Li (3), Mg/Ca -> Be (4), Al/Ga -> B (5), or any untrained element into another untrained row
    raw_z = np.array([3, 11, 12, 13, 16, 17, 19], dtype=np.int64)
    mapped_v0, warn_v0 = _check_and_prepare_elements(raw_z, n_elements=10, trained_elements=DEFAULT_QM9_TRAINED_ELEMENTS)
    assert warn_v0 is not None
    assert int(mapped_v0[0]) == 3  # Li stays at Z=3 (never moved to another untrained row)
    for z_out in mapped_v0[1:].tolist():
        assert z_out in set(DEFAULT_QM9_TRAINED_ELEMENTS)  # Z>=10 clamped strictly to trained rows only

    mapped_lm, warn_lm = _check_and_prepare_elements(raw_z, n_elements=100, trained_elements=DEFAULT_QM9_TRAINED_ELEMENTS)
    assert warn_lm is not None
    np.testing.assert_array_equal(mapped_lm, raw_z)  # All Z < 100 kept verbatim, never remapped
    assert "YLMCausalLM" not in warn_lm

    v0_probe = YLMProbe.from_checkpoint(
        REPO_ROOT / "checkpoints" / "v0" / "ylm_minilm_s0.pt",
        allow_text_fallback=True,
    )
    gen_probe = YLMProbe.from_checkpoint(REPO_ROOT / "checkpoints" / "generative_v0")

    s_frame = StructureFrame(
        Z=[6, 16, 1, 1, 1, 1],
        pos_bohr=np.array([
            [0.0, 0.0, 0.0],
            [1.82, 0.0, 0.0],
            [-0.5, 0.9, 0.0],
            [-0.5, -0.5, 0.8],
            [-0.5, -0.5, -0.8],
            [2.3, 1.2, 0.0],
        ]) * ANGSTROM_TO_BOHR,
        label="methanethiol",
    )
    cl_frame = StructureFrame(
        Z=[6, 17, 1, 1, 1],
        pos_bohr=np.array([
            [0.0, 0.0, 0.0],
            [1.78, 0.0, 0.0],
            [-0.5, 0.9, 0.0],
            [-0.5, -0.5, 0.8],
            [-0.5, -0.5, -0.8],
        ]) * ANGSTROM_TO_BOHR,
        label="chloromethane",
    )

    for probe in (v0_probe, gen_probe):
        res_li = probe.ask(REPO_ROOT / "examples" / "li_ec_shell.xyz", "What is the dipole moment?")
        assert res_li.degraded is True
        assert res_li.to_dict()["degraded"] is True
        assert any("Li(Z=3)" in w for w in res_li.warnings)
        assert all("YLMCausalLM" not in w for w in res_li.warnings)

        res_s = probe.ask(s_frame, "What is the dipole moment?")
        assert res_s.degraded is True
        assert any("S(Z=16)" in w for w in res_s.warnings)

        res_cl = probe.ask(cl_frame, "What is the dipole moment?")
        assert res_cl.degraded is True
        assert any("Cl(Z=17)" in w for w in res_cl.warnings)

        with pytest.raises(ValueError, match=r"Li\(Z=3\)"):
            probe.ask(
                REPO_ROOT / "examples" / "li_ec_shell.xyz",
                "What is the dipole moment?",
                strict_elements=True,
            )

    # Verify CLI prints warning for examples/li_ec_shell.xyz and honors --strict-elements
    capsys.readouterr()
    rc_warn = cli_main([
        "ask",
        str(REPO_ROOT / "examples" / "li_ec_shell.xyz"),
        "What is the dipole moment?",
        "--ckpt",
        str(REPO_ROOT / "checkpoints" / "generative_v0"),
    ])
    cap_warn = capsys.readouterr()
    assert rc_warn == 0
    assert "Li(Z=3)" in cap_warn.err
    cli_payload = json.loads(cap_warn.out)
    assert cli_payload["degraded"] is True
    assert any("Li(Z=3)" in w for w in cli_payload["warnings"])

    rc_strict = cli_main([
        "ask",
        str(REPO_ROOT / "examples" / "li_ec_shell.xyz"),
        "What is the dipole moment?",
        "--ckpt",
        str(REPO_ROOT / "checkpoints" / "generative_v0"),
        "--strict-elements",
    ])
    cap_strict = capsys.readouterr()
    assert rc_strict != 0
    assert "Li(Z=3)" in cap_strict.err
