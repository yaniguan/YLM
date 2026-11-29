# Post-v0 baselines (not part of the v0.1.0 release)

Mean ± std over seeds (n = number of runs). MAE: force in hartree/bohr, dipole in e·bohr.

## v0 questions (test)

| Model | n | force MAE | force cos | dipole cos | rotation error (mean) |
|---|---|---|---|---|---|
| Zero vector (always 0, unrotated / 32-rot) | - | 0.04175 / 0.0425 | undefined | undefined | 0.0e+00 |
| Pipeline: rule parser -> atom index -> equivariant force model | 3 | 0.0057 ± 0.0001 | 0.970 | 0.978 | 2.6e-06 |
| Scalar collapse (invariants only, rotation-augmented) | 3 | 0.0426 ± 0.0000 | -0.000 | 0.024 | 1.3e+00 |
| Qwen2.5-0.5B coordinates as text, no hint, no aug (v1) | 1 | 0.0425 | 0.005 | 0.461 | 1.7e+00 |
| Qwen2.5-0.5B coordinates as text, no hint, aug (v1) | 1 | 0.0425 | -0.000 | 0.052 | 1.7e+00 |
| Qwen2.5-0.5B, no hint, lr 5e-5, 5 epochs (v2) | 1 | 0.0425 | 0.004 | 0.105 | 1.9e+00 |
| Qwen2.5-0.5B, atom hint, no aug (v2) | 1 | 0.0425 | -0.000 | 0.015 | 1.4e+00 |
| Qwen2.5-0.5B, atom hint, aug (v2) | 1 | 0.0425 | -0.003 | -0.019 | 1.4e+00 |
| Qwen2.5-0.5B, atom hint, lr 2e-5 / head 1e-4 (v3) | 1 | 0.0425 | 0.007 | 0.172 | 1.6e+00 |
| Qwen2.5-0.5B, no hint, lr 2e-5 / head 1e-4 (v3) | 1 | 0.0425 | -0.001 | 0.435 | 1.7e+00 |

Parser accuracy (force questions): {'val': 1.0, 'test': 1.0, 'test_heldout': 1.0}


## Compositional questions (T4 diff = F_A - F_B, T5 proj = signed projection of F_A along A->B)

| Model | split | n | T4 cos | T4 MAE | T5 cos | T5 MAE |
|---|---|---|---|---|---|---|
| Option B/C-lite | test | 3 | 0.8897 ± 0.0918 | 0.0190 ± 0.0096 | 0.7808 ± 0.1064 | 0.0087 ± 0.0047 |
| Option B/C-lite | test_heldout | 3 | 0.0451 ± 0.0082 | 0.0672 ± 0.0028 | 0.5743 ± 0.3741 | 0.0148 ± 0.0116 |
| Option A | test | 3 | 0.7586 ± 0.0057 | 0.0344 ± 0.0005 | 0.5597 ± 0.0040 | 0.0196 ± 0.0002 |
| Option A | test_heldout | 3 | -0.3835 ± 0.2445 | 0.1094 ± 0.0124 | 0.1629 ± 0.2369 | 0.0303 ± 0.0066 |

## Language-geometry interface generalization (`scripts/64_interface_generalization_study.py`, 3 data seeds x 3 model seeds)

All five interfaces share the same frozen 60-epoch QM9 `Encoder` (`checkpoints/v0/ylm_matscibert_s0.pt`) and frozen `MiniLM-L6-v2` token embeddings on molecule-disjoint official `TensorQA-v0.1.0` GFN2-xTB splits, evaluated on frozen held-out templates (`data/ood_templates_v1.json`). Because unpacked `v0.1.0` carries forces only on asked target atoms (`57,211 / 356,749 = 16.0%`), `group_ood` covers net force on `2`–`3` `N/O/F` atoms of one element class (`147` two-atom and `9` three-atom masks per seed; `group_stats` in `results/interface_generalization/results.json`). Trivial `zero_vector` baseline MAEs are `0.03945`, `0.03945`, `0.04235`, and `0.04760` hartree/bohr across the four splits (`cosine = undefined`). Cells report mean cosine similarity and 95% bootstrap confidence intervals `[lo, hi]` over test items:

### Matched supervision (`--supervision matched`: pointer CE + per-atom force MSE across all learned arms)

| Interface | `rigid_single` cos | `ood_synonym_single` cos | `ood_synonym_comp` cos | `group_ood` cos | Rule parse rate (ID / OOD single / group) |
|---|---|---|---|---|---|
| Rule parser + O(3) executor (`rule_exec`) | 0.8825 [0.8627, 0.9044] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.989 / 0.000 / 0.000 |
| Rule parser + OOD synonyms & group rule (`rule_exec+syn`) | 0.8825 [0.8627, 0.9044] | 0.8825 [0.8627, 0.9044] | 0.8522 [0.8314, 0.8715] | 0.8413 [0.8151, 0.8671] | 0.989 / 0.989 / 0.917 |
| Option A continuous (`optA_cont`) | 0.8156 [0.7926, 0.8371] | 0.6430 [0.6119, 0.6736] | 0.2081 [0.1793, 0.2358] | 0.8467 [0.8259, 0.8669] | learned |
| Option B/C-lite continuous (`optBC_cont`) | 0.8494 [0.8276, 0.8709] | 0.7610 [0.7348, 0.7880] | 0.4178 [0.3866, 0.4477] | 0.8582 [0.8394, 0.8761] | learned |
| Neuro-symbolic + O(3) executor (`GroupProgModel`) | 0.8360 [0.8119, 0.8590] | 0.6942 [0.6675, 0.7224] | 0.3798 [0.3494, 0.4099] | 0.8569 [0.8376, 0.8757] | learned |

### Output-only supervision (`--supervision output_only`: final 3D vector MSE only)

| Interface | `rigid_single` cos | `ood_synonym_single` cos | `ood_synonym_comp` cos | `group_ood` cos | Rule parse rate (ID / OOD single / group) |
|---|---|---|---|---|---|
| Rule parser + O(3) executor (`rule_exec`) | 0.8825 [0.8627, 0.9044] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.989 / 0.000 / 0.000 |
| Rule parser + OOD synonyms & group rule (`rule_exec+syn`) | 0.8825 [0.8627, 0.9044] | 0.8825 [0.8627, 0.9044] | 0.8522 [0.8314, 0.8715] | 0.8413 [0.8151, 0.8671] | 0.989 / 0.989 / 0.917 |
| Option A continuous (`optA_cont`) | 0.5040 [0.4718, 0.5373] | 0.4106 [0.3756, 0.4457] | 0.1478 [0.1226, 0.1743] | 0.8013 [0.7768, 0.8235] | learned |
| Option B/C-lite continuous (`optBC_cont`) | 0.5141 [0.4850, 0.5447] | 0.4775 [0.4465, 0.5074] | 0.1817 [0.1566, 0.2049] | 0.7842 [0.7609, 0.8050] | learned |
| Neuro-symbolic + O(3) executor (`GroupProgModel`) | 0.3172 [0.2894, 0.3436] | 0.2805 [0.2536, 0.3074] | 0.0783 [0.0579, 0.0982] | 0.5884 [0.5593, 0.6167] | learned |

### Historical native supervision (`--supervision native`: auxiliary losses on `group_prog` only)

| Interface | `rigid_single` cos | `ood_synonym_single` cos | `ood_synonym_comp` cos | `group_ood` cos | Rule parse rate (ID / OOD single / group) |
|---|---|---|---|---|---|
| Rule parser + O(3) executor (`rule_exec`) | 0.8825 [0.8627, 0.9044] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.989 / 0.000 / 0.000 |
| Rule parser + OOD synonyms & group rule (`rule_exec+syn`) | 0.8825 [0.8627, 0.9044] | 0.8825 [0.8627, 0.9044] | 0.8522 [0.8314, 0.8715] | 0.8413 [0.8151, 0.8671] | 0.989 / 0.989 / 0.917 |
| Option A continuous (`optA_cont`) | 0.5040 [0.4718, 0.5373] | 0.4106 [0.3756, 0.4457] | 0.1478 [0.1226, 0.1743] | 0.8013 [0.7768, 0.8235] | learned |
| Option B/C-lite continuous (`optBC_cont`) | 0.5141 [0.4850, 0.5447] | 0.4775 [0.4465, 0.5074] | 0.1817 [0.1566, 0.2049] | 0.7842 [0.7609, 0.8050] | learned |
| Neuro-symbolic + O(3) executor (`GroupProgModel`) | 0.8360 [0.8119, 0.8590] | 0.6942 [0.6675, 0.7224] | 0.3798 [0.3494, 0.4099] | 0.8569 [0.8376, 0.8757] | learned |

## Cross-attention parameter & system-size scaling (`scripts/66_scaling_benchmark.py`)

| Architecture | Cross-attn params | Checkpoint (fp32) | `N=15` ms | `N=64` ms | `N=180` ms | `N=400` ms |
|---|---:|---:|---:|---:|---:|---:|
| Option A | 85,600 | 1.30 MB | 20.64 | 78.32 | 314.12 | 652.06 |
| Option C (channelwise) | 684,960 | 3.59 MB | 28.93 | 84.75 | 280.15 | 688.71 |
| Option C (fully_connected) | 12,881,568 | 50.12 MB | 39.71 | 97.89 | 273.40 | 603.42 |

## Quadrupole `l=2` (`2e`) symmetric traceless tensor (`scripts/52_train_quad_v1.py`, 8 rotations)

| Model | n | `test` MAE | `test` cos | `test` rel RMSE | `test_heldout` cos | rotation error (mean) |
|---|---:|---:|---:|---:|---:|---:|
| Equivariant `l=2` readout (`QuadModel`) | 3 | 0.4143 ± 0.0058 | 0.9875 ± 0.0005 | 0.1309 ± 0.0020 | 0.9875 ± 0.0005 | 2.2e-06 |
| Scalar invariants -> MLP (no aug) | 3 | 3.4012 ± 0.0079 | 0.0055 ± 0.0033 | 1.0437 ± 0.0028 | 0.0055 ± 0.0033 | 1.4e+00 |
| Scalar invariants -> MLP (rotation aug) | 3 | 3.2645 ± 0.0003 | -0.0017 ± 0.0023 | 1.0004 ± 0.0002 | -0.0017 ± 0.0023 | 1.5e+00 |

## Polarizability `0e + 2e` tensor (`scripts/59_train_pol.py`, QM7b LR-CCSD/d-aug-cc-pVDZ, 3 seeds)

| Program / Reference | Split | `pol_iso` MAE | `pol_aniso` MAE (cos) | `pol_dir` MAE | `pol_ind` MAE (cos) | O(3) rot / ref err |
|---|---|---:|---:|---:|---:|---:|
| PolModel (`learned` program + `0e+2e`) | `test` | 0.6829 ± 0.0338 | 0.6407 ± 0.0667 (0.9940) | 1.5548 ± 0.4620 | 1.4382 ± 0.6123 (0.9854) | 5.3e-07 / 5.3e-07 |
| PolModel (`rule` parser + `0e+2e`) | `test` | 0.6829 ± 0.0338 | 0.6407 ± 0.0667 (0.9940) | 2.1465 ± 0.1009 | 3.8471 ± 0.0596 (0.9358) | 5.3e-07 / 5.3e-07 |
| PolModel (`oracle` program + `0e+2e`) | `test` | 0.6829 ± 0.0338 | 0.6407 ± 0.0667 (0.9940) | 1.0487 ± 0.1028 | 0.6612 ± 0.0636 (0.9999) | 5.3e-07 / 5.3e-07 |
| DFT reference (`B3LYP` tensor + `oracle`) | `test` | 1.8287 ± 0.0000 | 0.9164 ± 0.0000 (0.9989) | 2.8829 ± 0.0000 | 1.4553 ± 0.0000 (1.0000) | exact |
| PolModel (`learned` program + `0e+2e`) | `test_heldout` | 0.6829 ± 0.0338 | 0.7549 ± 0.1950 (0.9886) | 3.7962 ± 0.9514 | 2.6873 ± 1.4765 (0.9611) | 5.3e-07 / 5.3e-07 |
| PolModel (`rule` parser + `0e+2e`) | `test_heldout` | 0.6829 ± 0.0338 | 1.6585 ± 0.0630 (0.9419) | 1.0487 ± 0.1028 | 3.1257 ± 0.0616 (0.9508) | 5.3e-07 / 5.3e-07 |
| PolModel (`oracle` program + `0e+2e`) | `test_heldout` | 0.6829 ± 0.0338 | 0.6407 ± 0.0667 (0.9940) | 1.0487 ± 0.1028 | 0.6612 ± 0.0636 (0.9999) | 5.3e-07 / 5.3e-07 |
| DFT reference (`B3LYP` tensor + `oracle`) | `test_heldout` | 1.8287 ± 0.0000 | 0.9164 ± 0.0000 (0.9989) | 2.8829 ± 0.0000 | 1.4553 ± 0.0000 (1.0000) | exact |
