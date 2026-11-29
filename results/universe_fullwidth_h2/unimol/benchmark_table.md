# 3D Model Comparison ($K=32$ Random $O(3)$ Rotations + Mirror Flips)

Seeds: `42, 43, 44` (`mean ± std`); baseline widths: size-matched (`--match_params`).

## Table A: Invariant Scalar (`0e`) & Language-to-Atom Routing Performance

| Model Family | Params | Scalar MAE (`0e`) ↓ | Scalar Rot-Inv Err ↓ | Routing Acc (Test) ↑ | Routing Acc (Held-out) ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **GraphMVP / 3D-InfoMax** | 2,702,600 | 0.1687 ± 0.0077 | 0.00e+00 ± 0.00e+00 | 0.921 ± 0.024 | 0.870 ± 0.026 |
| **Uni-Mol (3D Dist-Transformer)** | 2,673,502 | 0.1904 ± 0.0048 | 2.53e-09 ± 1.18e-09 | 0.778 ± 0.030 | 0.778 ± 0.011 |
| **EquiLLM (Inv-Bridge + 1o)** | 2,652,781 | 0.1769 ± 0.0069 | 1.53e-08 ± 7.10e-09 | 0.718 ± 0.033 | 0.708 ± 0.049 |
| **YLM-Universe FM (Ours)** | 2,669,638 | 0.1501 ± 0.0155 | 5.89e-08 ± 1.03e-08 | 0.866 ± 0.040 | 0.866 ± 0.029 |

## Table B: Covariant Vector (`1o`: T1/T3/T4/T5) & Symmetric Tensor (`0e+2e`: T2) Performance

| Model Family | Params | Vec Cos (`1o`) ↑ | Force Cos (T3) ↑ | Comp Diff/Proj Cos ↑ | Vec $O(3)$ Eq Err ↓ | Tensor Cos (`0e+2e`) ↑ | Held-out Vec Cos ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **GraphMVP / 3D-InfoMax** | 2,702,600 | +0.0154 ± 0.0079 | +0.0075 ± 0.0136 | +0.0051 ± 0.0077 | 1.36e+00 ± 6.50e-03 | +0.6593 ± 0.0150 | +0.0001 ± 0.0016 |
| **Uni-Mol (3D Dist-Transformer)** | 2,673,502 | +0.0139 ± 0.0033 | +0.0143 ± 0.0059 | -0.0029 ± 0.0085 | 1.35e+00 ± 8.45e-03 | +0.6958 ± 0.0067 | +0.0051 ± 0.0003 |
| **EquiLLM (Inv-Bridge + 1o)** | 2,652,781 | +0.5713 ± 0.0280 | +0.3509 ± 0.0636 | +0.5855 ± 0.0119 | 1.24e-06 ± 6.84e-08 | +0.9563 ± 0.0061 | +0.5182 ± 0.0250 |
| **YLM-Universe FM (Ours)** | 2,669,638 | +0.5922 ± 0.0656 | +0.4831 ± 0.0505 | +0.5053 ± 0.1170 | 1.03e-06 ± 5.45e-08 | +0.9972 ± 0.0011 | +0.5739 ± 0.0524 |
