# Controlled Symmetry-Preserving Comparison on Packaged `TensorQA-v0` (`scripts/68_v0_equivariant_comparison.py`)

Three-seed (`0, 1, 2`) comparison across `21` runs (`7` architectures x `3` seeds) on the exact official `TensorQA-v0` benchmark (`84,757` questions across `19,843` QM9 molecules; `61,619` `train`, `7,650` `val`, `7,744` `test`, `7,744` `test_heldout`, verified via `src.provenance.build_provenance`), evaluated under `32` random SO(3) rotations + improper O(3) reflections (`64` group elements per question in `test_o3` / `test_heldout_o3`).

All irreps-based arms (`EquiLLMBaseline` and `YLM`) share the exact same frozen 60-epoch official-v0 `Encoder` (`checkpoints/v0/ylm_matscibert_s0.pt`, trained strictly on `TensorQA-v0` `train`), rotated during training (`25` epochs) and 32-rotation O(3) evaluation via exact Wigner-$D$ matrices `enc.irreps_out.D_from_matrix(Q)`. `FrameAveragingBaseline` (`15` epochs, `8` PCA canonical frames per molecule = `8x` forward passes) operates directly on rotated atomic coordinates.

## In-Distribution (`test`, `n=7,744` x 32 Rotations) & Unseen Paraphrases (`test_heldout`, `n=7,744` x 32 Rotations)

| Architecture (3 seeds `0, 1, 2`) | Trainable params | `test` Force MAE (Ha/Bohr) | `test` Force cos | `test` Atom acc | `test_heldout` Force MAE | `test_heldout` Force cos | `test_heldout` Atom acc | O(3) eq err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero vector (`pred = [0, 0, 0]`) | `0` | `0.04250` | `undefined` | n/a | `0.04250` | `undefined` | n/a | `0` |
| `FrameAveragingBaseline` (8 PCA frames, MiniLM) | `417,412` | `0.03879 ± 0.00090` | `0.2500 ± 0.0357` | `0.167 ± 0.084` | `0.03924 ± 0.00093` | `0.2390 ± 0.0383` | `0.171 ± 0.085` | `6.69e-06` |
| `EquiLLMBaseline` (invariant bridge + `1o` bypass, MiniLM) | `346,498` | `0.00714 ± 0.00087` | `0.9501 ± 0.0111` | `0.829 ± 0.118` | `0.00827 ± 0.00161` | `0.9362 ± 0.0219` | `0.828 ± 0.118` | `4.38e-06` |
| `EquiLLMBaseline` (invariant bridge + `1o` bypass, MatSciBERT) | `397,186` | `0.00632 ± 0.00027` | `0.9621 ± 0.0024` | `0.930 ± 0.017` | `0.00710 ± 0.00048` | `0.9519 ± 0.0055` | `0.929 ± 0.023` | `4.35e-06` |
| `YLM Option A` (unsupervised routing, MiniLM) | `185,985` | `0.01693 ± 0.00587` | `0.8162 ± 0.0830` | `0.297 ± 0.386` | `0.02179 ± 0.00297` | `0.7431 ± 0.0322` | `0.251 ± 0.318` | `4.87e-06` |
| **`YLM Option C (channelwise)` + `--attn_sup 0.1` (MiniLM)** | `785,345` | `0.00597 ± 0.00004` | `0.9693 ± 0.0008` | `0.999 ± 0.000` | `0.00700 ± 0.00017` | `0.9550 ± 0.0038` | `0.996 ± 0.001` | `4.27e-06` |
| **`YLM Option C (channelwise)` + `--attn_sup 0.1` (MatSciBERT)** | `885,185` | `0.00609 ± 0.00005` | `0.9685 ± 0.0002` | `0.999 ± 0.000` | `0.00823 ± 0.00041` | `0.9434 ± 0.0004` | `0.982 ± 0.004` | `4.26e-06` |
| **`YLM Option C (channelwise, K=2)` + `--attn_sup 0.1` (MatSciBERT)** | `1,988,737` | `0.00647 ± 0.00028` | `0.9656 ± 0.0025` | `0.998 ± 0.001` | `0.00778 ± 0.00012` | `0.9541 ± 0.0007` | `0.995 ± 0.001` | `4.28e-06` |

## Dipole Summary (`test` & `test_heldout`, e·Bohr)

| Architecture (3 seeds `0, 1, 2`) | `test` Dipole MAE | `test` Dipole cos | `test_heldout` Dipole MAE | `test_heldout` Dipole cos |
|---|---:|---:|---:|---:|
| `FrameAveragingBaseline` (8 PCA frames, MiniLM) | `0.17395 ± 0.02078` | `0.9136 ± 0.0172` | `0.18029 ± 0.01887` | `0.9106 ± 0.0170` |
| `EquiLLMBaseline` (invariant bridge + `1o` bypass, MiniLM) | `0.08311 ± 0.00100` | `0.9790 ± 0.0002` | `0.14588 ± 0.04015` | `0.9715 ± 0.0043` |
| `EquiLLMBaseline` (invariant bridge + `1o` bypass, MatSciBERT) | `0.08213 ± 0.00111` | `0.9792 ± 0.0005` | `0.16229 ± 0.01784` | `0.9714 ± 0.0070` |
| `YLM Option A` (unsupervised routing, MiniLM) | `0.08650 ± 0.00034` | `0.9772 ± 0.0003` | `0.17331 ± 0.03135` | `0.9314 ± 0.0151` |
| **`YLM Option C (channelwise)` + `--attn_sup 0.1` (MiniLM)** | `0.08414 ± 0.00041` | `0.9788 ± 0.0012` | `0.21381 ± 0.03269` | `0.9460 ± 0.0312` |
| **`YLM Option C (channelwise)` + `--attn_sup 0.1` (MatSciBERT)** | `0.08584 ± 0.00034` | `0.9802 ± 0.0006` | `0.16336 ± 0.00860` | `0.9611 ± 0.0009` |
| **`YLM Option C (channelwise, K=2)` + `--attn_sup 0.1` (MatSciBERT)** | `0.08206 ± 0.00126` | `0.9811 ± 0.0003` | `0.14510 ± 0.00821` | `0.9625 ± 0.0048` |
