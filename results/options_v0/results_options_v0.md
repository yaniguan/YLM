# Options A / B / C on Official TensorQA-v0

Official TensorQA-v0 (`84,757` questions, `584` unique strings; SHA-256 `76cf64ea621b…`), `32` random SO(3) rotations per test question, mean ± std over seeds.
Kept separate from the Oct 30–31 single-seed 4-rotation + reflection Colab table in `docs/results_options_abc.md`.

## Test (wordings seen in training)

| Option | text | seeds | dipole MAE | dipole cos | force MAE | force cos | atom acc | eq_err |
|---|---|---|---|---|---|---|---|---|
| Option A | minilm | 3 | 0.081 ± 0.003 | 0.979 ± 0.002 | 0.0078 ± 0.0006 | 0.945 ± 0.006 | 0.581 ± 0.360 | 2e-03 |
| Option B | minilm | 3 | 0.084 ± 0.002 | 0.980 ± 0.002 | 0.0075 ± 0.0010 | 0.949 ± 0.014 | 0.398 ± 0.200 | 6e-04 |
| Option B (`--attn_sup 0.1`) | minilm | 3 | 0.084 ± 0.001 | 0.979 ± 0.001 | 0.0056 ± 0.0001 | 0.973 ± 0.001 | 1.000 ± 0.000 | 6e-04 |
| Option C | minilm | 3 | 0.074 ± 0.002 | 0.983 ± 0.000 | 0.0053 ± 0.0003 | 0.973 ± 0.002 | 0.826 ± 0.161 | 7e-04 |
| Option C (`channelwise`) | minilm | 3 | 0.076 ± 0.003 | 0.983 ± 0.002 | 0.0054 ± 0.0005 | 0.972 ± 0.004 | 0.772 ± 0.211 | 4e-04 |

## Test, held-out wordings

| Option | text | seeds | dipole MAE | dipole cos | force MAE | force cos | atom acc | eq_err |
|---|---|---|---|---|---|---|---|---|
| Option A | minilm | 3 | 0.316 ± 0.039 | 0.651 ± 0.099 | 0.0116 ± 0.0009 | 0.896 ± 0.006 | 0.555 ± 0.348 | 3e-04 |
| Option B | minilm | 3 | 0.343 ± 0.021 | 0.671 ± 0.054 | 0.0153 ± 0.0019 | 0.840 ± 0.030 | 0.322 ± 0.149 | 4e-04 |
| Option B (`--attn_sup 0.1`) | minilm | 3 | 0.212 ± 0.086 | 0.864 ± 0.081 | 0.0110 ± 0.0044 | 0.887 ± 0.065 | 0.928 ± 0.068 | 6e-04 |
| Option C | minilm | 3 | 0.601 ± 0.354 | 0.600 ± 0.278 | 0.0166 ± 0.0071 | 0.871 ± 0.034 | 0.770 ± 0.142 | 9e-04 |
| Option C (`channelwise`) | minilm | 3 | 0.282 ± 0.088 | 0.782 ± 0.163 | 0.0093 ± 0.0020 | 0.934 ± 0.022 | 0.756 ± 0.209 | 5e-04 |

