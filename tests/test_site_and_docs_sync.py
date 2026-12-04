"""Regression tests keeping GitHub Pages (site/) and paper/main.tex synchronized with Wave-2 artifacts."""
from __future__ import annotations

import json
from pathlib import Path
import re

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_site_benchmark_data_matches_committed_wave2_jsons():
    """Issue #133: site/assets/benchmark-data.json must mirror committed Wave-2 JSON metrics verbatim."""
    site_data = json.loads((REPO_ROOT / "site" / "assets" / "benchmark-data.json").read_text(encoding="utf-8"))
    views = {v["key"]: v for v in site_data["views"]}

    for required_key in (
        "chem_semantic_qa",
        "v0_equivariant_comparison",
        "generative_vec_optc",
        "options_abc",
        "scaling_test",
        "scaling_heldout",
    ):
        assert required_key in views, f"Missing benchmark explorer view: {required_key}"

    chem = json.loads((REPO_ROOT / "results" / "chem_semantic_qa" / "results.json").read_text(encoding="utf-8"))
    chem_bars = {b["name"]: b for b in views["chem_semantic_qa"]["bars"]}
    optc_bar = chem_bars["YLM Option C (channelwise)"]["values"]
    assert optc_bar[0] == pytest.approx(chem["matched"]["interfaces"]["ylm_optC_ctx"]["chem_id_single"]["cosine_mean"], abs=1e-4)
    assert optc_bar[1] == pytest.approx(chem["matched"]["interfaces"]["ylm_optC_ctx"]["chem_ood_single"]["cosine_mean"], abs=1e-4)
    assert optc_bar[2] == pytest.approx(chem["matched"]["interfaces"]["ylm_optC_ctx"]["chem_ood_comp"]["cosine_mean"], abs=1e-4)
    assert optc_bar[3] == pytest.approx(chem["output_only"]["interfaces"]["ylm_optC_ctx"]["chem_ood_single"]["cosine_mean"], abs=1e-4)

    v0eq = json.loads((REPO_ROOT / "results" / "v0_equivariant_comparison" / "summary.json").read_text(encoding="utf-8"))["arms"]
    v0_bars = {b["name"]: b for b in views["v0_equivariant_comparison"]["bars"]}
    cw_minilm = v0_bars["YLM Opt C cw + ptr (MiniLM)"]["values"]
    assert cw_minilm[0] == pytest.approx(v0eq["ylm_optC_cw_attn0p1_minilm"]["test"]["force_cos"]["mean"], abs=1e-4)
    assert cw_minilm[1] == pytest.approx(v0eq["ylm_optC_cw_attn0p1_minilm"]["test"]["atom_acc"]["mean"], abs=1e-4)
    assert cw_minilm[2] == pytest.approx(v0eq["ylm_optC_cw_attn0p1_minilm"]["test_heldout"]["force_cos"]["mean"], abs=1e-4)
    assert cw_minilm[3] == pytest.approx(v0eq["ylm_optC_cw_attn0p1_minilm"]["test_heldout"]["atom_acc"]["mean"], abs=1e-4)

    gen = json.loads((REPO_ROOT / "results" / "generative_qwen05b_optC_sup" / "summary.json").read_text(encoding="utf-8"))
    gen_bars = {b["name"]: b for b in views["generative_vec_optc"]["bars"]}
    qwen_bar = gen_bars["Qwen2.5-0.5B + Opt C + <vec> ptr"]["values"]
    assert qwen_bar[0] == pytest.approx(gen["test"]["force_cosine"]["mean"], abs=1e-4)
    assert qwen_bar[1] == pytest.approx(gen["test_heldout"]["force_cosine"]["mean"], abs=1e-4)
    assert qwen_bar[2] == pytest.approx(gen["test_heldout"]["dipole_cosine"]["mean"], abs=1e-4)
    assert qwen_bar[3] == pytest.approx(gen["test_heldout"]["force_atom_acc"]["mean"], abs=1e-4)


def test_site_html_and_recipes_free_of_removed_cli_commands():
    """Issue #133: site/index.html and site/app.js must not advertise removed pre-slim CLI subcommands."""
    html = (REPO_ROOT / "site" / "index.html").read_text(encoding="utf-8")
    app_js = (REPO_ROOT / "site" / "app.js").read_text(encoding="utf-8")

    for removed in ("ylm serve", "ylm audit-physics", "ylm from-ouroboros", "results/cpu_smoke_nov12"):
        assert removed not in html, f"Stale command/path {removed!r} found in site/index.html"
        assert removed not in app_js, f"Stale command/path {removed!r} found in site/app.js"

    pill_keys = set(re.findall(r'data-recipe="([a-z0-9_]+)"', html))
    assert len(pill_keys) >= 5
    for key in pill_keys:
        assert re.search(rf"\b{re.escape(key)}\s*:\s*`", app_js), f"Missing CLI_RECIPES[{key!r}] in site/app.js"


def test_paper_manuscript_has_no_todos_and_all_citations_resolve():
    """Issue #134: paper/main.tex must have zero unresolved TODOs and valid BibTeX keys."""
    tex = (REPO_ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    bib = (REPO_ROOT / "paper" / "refs.bib").read_text(encoding="utf-8")

    assert "\\TODO" not in tex
    assert "[TODO" not in tex

    bib_keys = set(re.findall(r"@\w+\{\s*([^,\s]+)\s*,", bib))
    cited_keys: set[str] = set()
    for match in re.finditer(r"\\cite[tp]?\{([^}]+)\}", tex):
        for raw_key in match.group(1).split(","):
            cited_keys.add(raw_key.strip())
    assert cited_keys, "Expected citations in paper/main.tex"
    missing = sorted(cited_keys - bib_keys)
    assert not missing, f"Undefined BibTeX keys in paper/main.tex: {missing}"
