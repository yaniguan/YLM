# Results: TensorQA-v0

Mean ± std over seeds. 32 random rotations per test question (8 for the LLM baseline).
MAE units: dipole e·bohr, force hartree/bohr. eq_err = max over test questions of ||f(Rx) - R f(x)|| / ||f(x)||.
Zero-vector row reports exact unrotated target MAE (`mean(|target|)`, cosine `undefined`); averaged over the 32 random rotations (`seed=0`), `mean_R(|R target|)` is `0.612` (`dipole`) and `0.0425` (`force`).

## Test (wordings seen in training)

| Model | data | seeds | dipole MAE | dipole cos | force MAE | force cos | atom acc | dipole MAE, orig. frame | eq_err |
|---|---|---|---|---|---|---|---|---|---|
| YLM (Option A) + MiniLM | 100% | 5 | 0.083 ± 0.003 | 0.980 ± 0.002 | 0.0075 ± 0.0006 | 0.946 ± 0.006 | 0.591 ± 0.336 | - | 7e-04 |
| YLM (Option A) + MiniLM | 30% | 3 | 0.090 ± 0.004 | 0.976 ± 0.003 | 0.0089 ± 0.0021 | 0.930 ± 0.024 | 0.648 ± 0.403 | - | 1e-03 |
| YLM (Option A) + MiniLM | 10% | 3 | 0.126 ± 0.005 | 0.955 ± 0.006 | 0.0148 ± 0.0036 | 0.850 ± 0.053 | 0.798 ± 0.150 | - | 4e-04 |
| YLM (Option A) + MiniLM | 3% | 3 | 0.181 ± 0.015 | 0.916 ± 0.014 | 0.0340 ± 0.0042 | 0.528 ± 0.081 | 0.449 ± 0.073 | - | 8e-04 |
| YLM (Option A) + MatSciBERT | 100% | 5 | 0.082 ± 0.002 | 0.980 ± 0.001 | 0.0064 ± 0.0003 | 0.960 ± 0.004 | 0.941 ± 0.023 | - | 1e-03 |
| YLM (Option A) + MatSciBERT | 30% | 3 | 0.093 ± 0.005 | 0.975 ± 0.002 | 0.0106 ± 0.0039 | 0.909 ± 0.046 | 0.694 ± 0.325 | - | 9e-04 |
| YLM (Option A) + MatSciBERT | 10% | 3 | 0.127 ± 0.007 | 0.953 ± 0.008 | 0.0244 ± 0.0062 | 0.709 ± 0.088 | 0.386 ± 0.256 | - | 3e-04 |
| YLM (Option A) + MatSciBERT | 3% | 3 | 0.198 ± 0.012 | 0.901 ± 0.009 | 0.0405 ± 0.0007 | 0.360 ± 0.015 | 0.178 ± 0.032 | - | 2e-04 |
| Baseline v: task ID instead of text | 100% | 4 | 0.067 ± 0.003 | 0.986 ± 0.001 | 0.0424 ± 0.0000 | 0.113 ± 0.004 | 0.042 ± 0.060 | - | 2e-04 |
| Baseline v: task ID instead of text | 30% | 3 | 0.097 ± 0.001 | 0.972 ± 0.001 | 0.0427 ± 0.0001 | 0.085 ± 0.009 | 0.074 ± 0.053 | - | 2e-04 |
| Baseline v: task ID instead of text | 10% | 3 | 0.125 ± 0.007 | 0.958 ± 0.004 | 0.0430 ± 0.0002 | 0.062 ± 0.005 | 0.046 ± 0.043 | - | 2e-04 |
| Baseline v: task ID instead of text | 3% | 3 | 0.174 ± 0.011 | 0.923 ± 0.010 | 0.0440 ± 0.0005 | 0.043 ± 0.004 | 0.011 ± 0.012 | - | 2e-04 |
| Zero vector (always 0) | - | - | 0.603 | undefined | 0.04175 | undefined | - | 0.603 | 0e+00 |

## Test, held-out wordings

| Model | data | seeds | dipole MAE | dipole cos | force MAE | force cos | atom acc | dipole MAE, orig. frame | eq_err |
|---|---|---|---|---|---|---|---|---|---|
| YLM (Option A) + MiniLM | 100% | 5 | 0.301 ± 0.059 | 0.726 ± 0.140 | 0.0136 ± 0.0021 | 0.859 ± 0.040 | 0.533 ± 0.303 | - | 5e-04 |
| YLM (Option A) + MiniLM | 30% | 3 | 0.308 ± 0.025 | 0.801 ± 0.032 | 0.0123 ± 0.0021 | 0.886 ± 0.028 | 0.615 ± 0.381 | - | 3e-04 |
| YLM (Option A) + MiniLM | 10% | 3 | 0.291 ± 0.061 | 0.810 ± 0.101 | 0.0174 ± 0.0032 | 0.813 ± 0.048 | 0.783 ± 0.139 | - | 2e-04 |
| YLM (Option A) + MiniLM | 3% | 3 | 0.304 ± 0.030 | 0.806 ± 0.054 | 0.0346 ± 0.0036 | 0.499 ± 0.070 | 0.445 ± 0.071 | - | 2e-04 |
| YLM (Option A) + MatSciBERT | 100% | 5 | 0.179 ± 0.048 | 0.941 ± 0.032 | 0.0092 ± 0.0012 | 0.917 ± 0.021 | 0.911 ± 0.008 | - | 8e-04 |
| YLM (Option A) + MatSciBERT | 30% | 3 | 0.247 ± 0.077 | 0.881 ± 0.076 | 0.0148 ± 0.0048 | 0.849 ± 0.058 | 0.643 ± 0.315 | - | 4e-04 |
| YLM (Option A) + MatSciBERT | 10% | 3 | 0.238 ± 0.027 | 0.881 ± 0.038 | 0.0265 ± 0.0057 | 0.659 ± 0.090 | 0.365 ± 0.240 | - | 4e-04 |
| YLM (Option A) + MatSciBERT | 3% | 3 | 0.311 ± 0.038 | 0.791 ± 0.063 | 0.0400 ± 0.0004 | 0.354 ± 0.007 | 0.177 ± 0.028 | - | 5e-04 |
| Baseline v: task ID instead of text | 100% | 4 | 0.067 ± 0.003 | 0.986 ± 0.001 | 0.0424 ± 0.0000 | 0.113 ± 0.004 | 0.042 ± 0.060 | - | 2e-04 |
| Baseline v: task ID instead of text | 30% | 3 | 0.097 ± 0.001 | 0.972 ± 0.001 | 0.0427 ± 0.0001 | 0.085 ± 0.009 | 0.074 ± 0.053 | - | 2e-04 |
| Baseline v: task ID instead of text | 10% | 3 | 0.125 ± 0.007 | 0.958 ± 0.004 | 0.0430 ± 0.0002 | 0.062 ± 0.005 | 0.046 ± 0.043 | - | 2e-04 |
| Baseline v: task ID instead of text | 3% | 3 | 0.174 ± 0.011 | 0.923 ± 0.010 | 0.0440 ± 0.0005 | 0.043 ± 0.004 | 0.011 ± 0.012 | - | 2e-04 |
| Zero vector (always 0) | - | - | 0.603 | undefined | 0.04175 | undefined | - | 0.603 | 0e+00 |

