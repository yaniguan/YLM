# Chiral (`0o`) + Multi-Rank (`0e + 1o + 2e`) Foundation Model Benchmark ($K=32$ $O(3)$ Rotations + Reflections)

Dataset splits (`ouroboros_enantiomers.extxyz` + `.manifest.jsonl`): `train=576`, `val=84`, `test=84`, `test_heldout=84`, `test_zero_shot_scaffold=112`. Seeds: `42, 43, 44` (`mean ± std`); baseline widths: size-matched (`--match_params`).

## Table 1: Stereochemical Chirality (`0o` Pseudoscalar) & Symmetry Audit

Models whose language readout receives only `0e` parity-even scalars (`GraphMVP`, `Uni-Mol`, `EquiLLM`) assign identical features to `(R)` and `(S)` mirror images and are marked `cannot represent` rather than scored.

| Model Family | Params | Enantiomer Acc (Test) ↑ | Held-out Wording Acc ↑ | Zero-Shot Scaffold Acc ↑ | `0o` Parity Err ↓ | Achiral Planar `|f(X)|` ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **GraphMVP / 3D-InfoMax** | 2,444,040 | cannot represent | cannot represent | cannot represent | cannot represent | 4.15e-01 ± 2.03e-01 |
| **Uni-Mol (3D Dist-Transformer)** | 2,508,382 | cannot represent | cannot represent | cannot represent | cannot represent | 4.85e-01 ± 4.28e-02 |
| **EquiLLM (Inv-Bridge + 1o)** | 2,534,725 | cannot represent | cannot represent | cannot represent | cannot represent | 7.30e-01 ± 3.42e-01 |
| **Uni-Mol + Signed-Volume (0o)** | 2,529,870 | 48.4 ± 3.8% | 48.9 ± 3.2% | 51.7 ± 1.1% | 5.86e-06 ± 4.05e-06 | 1.51e-06 ± 1.06e-06 |
| **YLM-Universe FM (Ours)** | 2,504,518 | 100.0 ± 0.0% | 100.0 ± 0.0% | 83.3 ± 23.6% | 5.48e-07 ± 6.25e-08 | 7.35e-08 ± 4.70e-08 |

## Table 2: Simultaneous Scalar (`0e`), Vector (`1o`), Tensor (`0e+2e`) & Routing Performance

| Model Family | Params | Scalar MAE (`0e`) ↓ | Vec Cos (`1o`) ↑ | Vec $O(3)$ Eq Err ↓ | Tensor Cos (`0e+2e`) ↑ | Routing Acc ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **GraphMVP / 3D-InfoMax** | 2,444,040 | 0.2610 ± 0.0015 | +0.0356 ± 0.0146 | 1.35e+00 ± 2.47e-02 | +0.7666 ± 0.0020 | 0.896 ± 0.034 |
| **Uni-Mol (3D Dist-Transformer)** | 2,508,382 | 0.2605 ± 0.0033 | +0.0025 ± 0.0115 | 1.32e+00 ± 1.78e-02 | +0.7701 ± 0.0044 | 0.611 ± 0.143 |
| **EquiLLM (Inv-Bridge + 1o)** | 2,534,725 | 0.1177 ± 0.0287 | +0.6734 ± 0.0270 | 1.19e-06 ± 1.29e-07 | +0.9804 ± 0.0073 | 0.778 ± 0.020 |
| **Uni-Mol + Signed-Volume (0o)** | 2,529,870 | 0.2589 ± 0.0030 | -0.0007 ± 0.0063 | 1.32e+00 ± 7.44e-03 | +0.7719 ± 0.0041 | 0.625 ± 0.061 |
| **YLM-Universe FM (Ours)** | 2,504,518 | 0.0886 ± 0.0068 | +0.7314 ± 0.0720 | 9.67e-07 ± 1.53e-07 | +0.9986 ± 0.0001 | 0.812 ± 0.017 |
