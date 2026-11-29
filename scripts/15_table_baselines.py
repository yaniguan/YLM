"""Post-v0 baselines and compositional results -> results_baselines.md (reads runs_uge/*/results.json).

  python scripts/15_table_baselines.py
"""
import json
import os

import numpy as np

R = "results/cluster_logs/runs_uge" if os.path.exists("results/cluster_logs/runs_uge") else "runs_uge"


def load(names):
    return [json.load(open(f"{R}/{n}/results.json", encoding="utf-8")) for n in names if os.path.exists(f"{R}/{n}/results.json")]


def ms(v):
    return f"{np.mean(v):.4f} ± {np.std(v):.4f}" if len(v) > 1 else f"{v[0]:.4f}"


def fmt_ig_cell(entry: dict) -> str:
    if "cosine_ci95" in entry:
        lo, hi = entry["cosine_ci95"]
        return f"{entry['cosine_mean']:.4f} [{lo:.4f}, {hi:.4f}]"
    return f"{entry['cosine_mean']:.4f} ± {entry['cosine_std']:.4f}"


def main():
    out = [
        "# Post-v0 baselines (not part of the v0.1.0 release)",
        "",
        "Mean ± std over seeds (n = number of runs). MAE: force in hartree/bohr, dipole in e·bohr.",
        "",
        "## v0 questions (test)",
        "",
        "| Model | n | force MAE | force cos | dipole cos | rotation error (mean) |",
        "|---|---|---|---|---|---|",
        "| Zero vector (always 0, unrotated / 32-rot) | - | 0.04175 / 0.0425 | undefined | undefined | 0.0e+00 |",
    ]
    rows = [
        ("Pipeline: rule parser -> atom index -> equivariant force model", [f"pipe_s{s}" for s in range(3)]),
        ("Scalar collapse (invariants only, rotation-augmented)", [f"scalar_s{s}" for s in range(3)]),
        ("Qwen2.5-0.5B coordinates as text, no hint, no aug (v1)", ["llm05_noaug"]),
        ("Qwen2.5-0.5B coordinates as text, no hint, aug (v1)", ["llm05_aug"]),
        ("Qwen2.5-0.5B, no hint, lr 5e-5, 5 epochs (v2)", ["llm06_long_noaug"]),
        ("Qwen2.5-0.5B, atom hint, no aug (v2)", ["llm06_hint_noaug"]),
        ("Qwen2.5-0.5B, atom hint, aug (v2)", ["llm06_hint_aug"]),
        ("Qwen2.5-0.5B, atom hint, lr 2e-5 / head 1e-4 (v3)", ["llm07_hint_noaug"]),
        ("Qwen2.5-0.5B, no hint, lr 2e-5 / head 1e-4 (v3)", ["llm07_nohint_noaug"]),
    ]
    for label, names in rows:
        rs = load(names)
        if not rs:
            out.append(f"| {label} | 0 | not run (not scheduled) | - | - | - |")
            continue
        t = [r["test"] for r in rs]
        eq = [x["force"]["eq_err_mean"] for x in t if x["force"]["eq_err_mean"] is not None]
        out.append(
            f"| {label} | {len(rs)} | {ms([x['force']['mae'] for x in t])} | "
            f"{np.mean([x['force']['cosine'] for x in t]):.3f} | "
            f"{np.mean([x['dipole']['cosine'] for x in t]):.3f} | {np.mean(eq):.1e} |"
        )
    pa = load([f"pipe_s{s}" for s in range(3)])
    if pa:
        out += ["", f"Parser accuracy (force questions): {pa[0]['parser_accuracy']}", ""]
    out += [
        "",
        "## Compositional questions (T4 diff = F_A - F_B, T5 proj = signed projection of F_A along A->B)",
        "",
        "| Model | split | n | T4 cos | T4 MAE | T5 cos | T5 MAE |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, m in [("Option B/C-lite", "bc"), ("Option A", "optA")]:
        rs = load([f"comp_{m}_s{s}" for s in range(3)])
        for sp in ["test", "test_heldout"]:
            if not rs:
                continue
            c = lambda t, k: [r[sp][t][k] for r in rs]  # noqa: E731
            out.append(
                f"| {label} | {sp} | {len(rs)} | {ms(c('diff', 'cosine'))} | {ms(c('diff', 'mae'))} | "
                f"{ms(c('proj', 'cosine'))} | {ms(c('proj', 'mae'))} |"
            )

    ig_path = "results/interface_generalization/results.json"
    if os.path.exists(ig_path):
        ig = json.load(open(ig_path, encoding="utf-8"))
        n_ds = len(ig.get("data_seeds", [0]))
        n_ms = len(ig.get("model_seeds", ig.get("seeds", [0, 1, 2])))
        out += [
            "",
            f"## Language-geometry interface generalization (`scripts/64_interface_generalization_study.py`, {n_ds} data seeds x {n_ms} model seeds)",
            "",
            "All five interfaces share the same frozen 60-epoch QM9 `Encoder` (`checkpoints/v0/ylm_matscibert_s0.pt`) and frozen `MiniLM-L6-v2` token embeddings on molecule-disjoint official `TensorQA-v0.1.0` GFN2-xTB splits, evaluated on frozen held-out templates (`data/ood_templates_v1.json`). Because unpacked `v0.1.0` carries forces only on asked target atoms (`57,211 / 356,749 = 16.0%`), `group_ood` covers net force on `2`–`3` `N/O/F` atoms of one element class (`147` two-atom and `9` three-atom masks per seed; `group_stats` in `results/interface_generalization/results.json`). Trivial `zero_vector` baseline MAEs are `0.03945`, `0.03945`, `0.04235`, and `0.04760` hartree/bohr across the four splits (`cosine = undefined`). Cells report mean cosine similarity and 95% bootstrap confidence intervals `[lo, hi]` over test items:",
        ]
        labels_ig = [
            ("Rule parser + O(3) executor (`rule_exec`)", "rule_exec"),
            ("Rule parser + OOD synonyms & group rule (`rule_exec+syn`)", "rule_exec+syn"),
            ("Option A continuous (`optA_cont`)", "optA_cont"),
            ("Option B/C-lite continuous (`optBC_cont`)", "optBC_cont"),
            ("Neuro-symbolic + O(3) executor (`GroupProgModel`)", "group_prog"),
        ]
        mode_titles = [
            ("matched", "### Matched supervision (`--supervision matched`: pointer CE + per-atom force MSE across all learned arms)"),
            ("output_only", "### Output-only supervision (`--supervision output_only`: final 3D vector MSE only)"),
            ("native", "### Historical native supervision (`--supervision native`: auxiliary losses on `group_prog` only)"),
        ]
        rendered_any_mode = False
        for mode_key, heading in mode_titles:
            if mode_key not in ig:
                continue
            rendered_any_mode = True
            block = ig[mode_key]["interfaces"]
            out += [
                "",
                heading,
                "",
                "| Interface | `rigid_single` cos | `ood_synonym_single` cos | `ood_synonym_comp` cos | `group_ood` cos | Rule parse rate (ID / OOD single / group) |",
                "|---|---|---|---|---|---|",
            ]
            for title, key in labels_ig:
                if key not in block:
                    continue
                d = block[key]
                pr = (
                    f"{d['rigid_single']['parse_rate']:.3f} / {d['ood_synonym_single']['parse_rate']:.3f} / {d['group_ood']['parse_rate']:.3f}"
                    if "parse_rate" in d["rigid_single"]
                    else "learned"
                )
                out.append(
                    f"| {title} | {fmt_ig_cell(d['rigid_single'])} | "
                    f"{fmt_ig_cell(d['ood_synonym_single'])} | "
                    f"{fmt_ig_cell(d['ood_synonym_comp'])} | "
                    f"{fmt_ig_cell(d['group_ood'])} | {pr} |"
                )
        if not rendered_any_mode:
            out += [
                "",
                "| Interface | `rigid_single` cos | `ood_synonym_single` cos | `ood_synonym_comp` cos | `group_ood` cos | Rule parse rate (ID / OOD) |",
                "|---|---|---|---|---|---|",
            ]
            for title, key in labels_ig:
                if key not in ig["interfaces"]:
                    continue
                d = ig["interfaces"][key]
                pr = (
                    f"{d['rigid_single']['parse_rate']:.3f} / {d['ood_synonym_single']['parse_rate']:.3f}"
                    if "parse_rate" in d["rigid_single"]
                    else "learned"
                )
                out.append(
                    f"| {title} | {fmt_ig_cell(d['rigid_single'])} | "
                    f"{fmt_ig_cell(d['ood_synonym_single'])} | "
                    f"{fmt_ig_cell(d['ood_synonym_comp'])} | "
                    f"{fmt_ig_cell(d['group_ood'])} | {pr} |"
                )

    sc_path = "results/scaling/results.json"
    if os.path.exists(sc_path):
        sc = json.load(open(sc_path, encoding="utf-8"))
        lat = {row["n_atoms"]: row["median_ms"] for row in sc["latency_ms"]}
        out += [
            "",
            "## Cross-attention parameter & system-size scaling (`scripts/66_scaling_benchmark.py`)",
            "",
            "| Architecture | Cross-attn params | Checkpoint (fp32) | `N=15` ms | `N=64` ms | `N=180` ms | `N=400` ms |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for mname in ("Option A", "Option C (channelwise)", "Option C (fully_connected)"):
            info = sc["models"][mname]
            out.append(
                f"| {mname} | {info['cross_attn_params']:,} | {info['checkpoint_mb_fp32']:.2f} MB | "
                f"{lat[15][mname]:.2f} | {lat[64][mname]:.2f} | {lat[180][mname]:.2f} | {lat[400][mname]:.2f} |"
            )

    quad_runs = load([f"quad_s{s}" for s in range(3)])
    if quad_runs:
        out += [
            "",
            "## Quadrupole `l=2` (`2e`) symmetric traceless tensor (`scripts/52_train_quad_v1.py`, 8 rotations)",
            "",
            "| Model | n | `test` MAE | `test` cos | `test` rel RMSE | `test_heldout` cos | rotation error (mean) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for q_label, q_prefix in [
            ("Equivariant `l=2` readout (`QuadModel`)", "quad"),
            ("Scalar invariants -> MLP (no aug)", "quadsc"),
            ("Scalar invariants -> MLP (rotation aug)", "quadsca"),
        ]:
            qrs = load([f"{q_prefix}_s{s}" for s in range(3)])
            if not qrs:
                continue
            out.append(
                f"| {q_label} | {len(qrs)} | {ms([r['test']['mae'] for r in qrs])} | "
                f"{ms([r['test']['cosine'] for r in qrs])} | {ms([r['test']['rel_rmse'] for r in qrs])} | "
                f"{ms([r['test_heldout']['cosine'] for r in qrs])} | "
                f"{np.mean([r['test']['eq_err_mean'] for r in qrs]):.1e} |"
            )

    pol_runs = load([f"pol_s{s}" for s in range(3)])
    if pol_runs:
        out += [
            "",
            "## Polarizability `0e + 2e` tensor (`scripts/59_train_pol.py`, QM7b LR-CCSD/d-aug-cc-pVDZ, 3 seeds)",
            "",
            "| Program / Reference | Split | `pol_iso` MAE | `pol_aniso` MAE (cos) | `pol_dir` MAE | `pol_ind` MAE (cos) | O(3) rot / ref err |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for sp_name in ("test", "test_heldout"):
            for arm_key, arm_title in [
                ("learned", "PolModel (`learned` program + `0e+2e`)"),
                ("rule", "PolModel (`rule` parser + `0e+2e`)"),
                ("oracle", "PolModel (`oracle` program + `0e+2e`)"),
                ("b3lyp", "DFT reference (`B3LYP` tensor + `oracle`)"),
            ]:
                iso_m = ms([r[sp_name]["pol_iso"][arm_key]["mae"] for r in pol_runs])
                ani_m = ms([r[sp_name]["pol_aniso"][arm_key]["mae"] for r in pol_runs])
                ani_c = np.mean([r[sp_name]["pol_aniso"][arm_key]["cosine"] for r in pol_runs])
                dir_m = ms([r[sp_name]["pol_dir"][arm_key]["mae"] for r in pol_runs])
                ind_m = ms([r[sp_name]["pol_ind"][arm_key]["mae"] for r in pol_runs])
                ind_c = np.mean([r[sp_name]["pol_ind"][arm_key]["cosine"] for r in pol_runs])
                eq_str = (
                    f"{np.mean([r[sp_name]['eq_err_rotation'] for r in pol_runs]):.1e} / "
                    f"{np.mean([r[sp_name]['eq_err_reflection'] for r in pol_runs]):.1e}"
                    if arm_key != "b3lyp"
                    else "exact"
                )
                out.append(
                    f"| {arm_title} | `{sp_name}` | {iso_m} | {ani_m} ({ani_c:.4f}) | "
                    f"{dir_m} | {ind_m} ({ind_c:.4f}) | {eq_str} |"
                )

    open("results_baselines.md", "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
