# Generative `<vec>` Checkpoint (`checkpoints/generative_v0`)

Compact offline-loadable `YLMCausalLM` (`mode="xattnA"`, `vec_readout=True`, `CharTokenizer`, `2.76M` total parameters) trained by [`scripts/65_train_generative_ylm.py`](../../scripts/65_train_generative_ylm.py) on the official `TensorQA-v0.1.0` QM9 GFN2-xTB splits (`4,800` train examples, frozen 60-epoch QM9 equivariant `Encoder`, `trained_elements = [1, 6, 7, 8, 9]` covering `H, C, N, O, F` only).

## Same-Test-Set Comparison (`results.json` & `same_split_comparison.json`)

All rows below are evaluated on the **exact same 200 `test` (`100` dipole + `100` force) and 200 `test_heldout` (`100` dipole + `100` force) question IDs** pinned in [`eval_ids.json`](eval_ids.json) (`python scripts/09_eval_checkpoint.py --ckpt <ckpt> --eval-ids checkpoints/generative_v0/eval_ids.json --eval_rotations 1`; zero-vector rows computed by `src.baselines.zero_vector_metrics` via `scripts/65_train_generative_ylm.py --update-zero-baseline`):

| Model | Train budget | Split (`n=200`) | `<vec>` emission | Dipole cosine | Dipole MAE (Debye) | Force cosine | Force MAE (eV/A) | O(3) / rot err |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `Zero vector (always 0)` | `0` | `test` | n/a | `undefined` | `1.4428` | `undefined` | `2.0500` | `0` |
| `generative_v0` (`CharTokenizer` GPT-2 + `<vec>`) | `4,800` (16 ep) | `test` | `0.995` | `0.9830` | `0.2691` | `0.2468` | `2.0097` | `2.64e-6` |
| `Qwen2.5-0.5B + <vec>` (`xattnA`, seed 0 / 3-seed mean, [`results/generative_qwen05b_v0`](../../results/generative_qwen05b_v0/README.md)) | `4,800` (5 ep) | `test` | `1.000` / `1.000` | `0.9790` / `0.9726` | `0.2447` / `0.2646` | `0.4457` / `0.5176` | `1.7019` / `1.5800` | `2.34e-6` |
| **`Qwen2.5-0.5B + Option C (cw) + <vec>`** (`--attn-sup 0.5`, seed 0 / 3-seed, [`results/generative_qwen05b_optC_sup`](../../results/generative_qwen05b_optC_sup/README.md)) | `12,000` (7 ep) | `test` | **`1.000` / `1.000`** | `0.9708` / `0.9650` | `0.3069` / `0.3293` | **`0.9650` / `0.9471`** | **`0.4343` / `0.4121`** | `3.22e-6` |
| `ylm_minilm_s0.pt` (frozen `MiniLM-L6-v2`) | `61,619` (60 ep) | `test` | n/a (direct head) | `0.9828` | `0.2195` | `0.9447` | `0.3839` | `1.78e-6`–`2.98e-6` |
| `ylm_matscibert_s0.pt` (frozen `MatSciBERT`) | `61,619` (60 ep) | `test` | n/a (direct head) | **0.9840** | **0.2322** | **0.9708** | **0.3265** | `2.04e-6`–`2.72e-6` |
| `Zero vector (always 0)` | `0` | `test_heldout` | n/a | `undefined` | `1.4817` | `undefined` | `2.1998` | `0` |
| `generative_v0` (`CharTokenizer` GPT-2 + `<vec>`) | `4,800` (16 ep) | `test_heldout` | `0.950` | `0.9161` | `0.4847` | `0.1096` | `2.2552` | `2.50e-6` |
| `Qwen2.5-0.5B + <vec>` (`xattnA`, seed 0 / 3-seed mean, [`results/generative_qwen05b_v0`](../../results/generative_qwen05b_v0/README.md)) | `4,800` (5 ep) | `test_heldout` | `1.000` / `0.9967` | **0.9569** / **0.9639** | **0.2387** / **0.2473** | `0.5222` / `0.5255` | `1.8102` / `1.5678` | `2.10e-6` |
| **`Qwen2.5-0.5B + Option C (cw) + <vec>`** (`--attn-sup 0.5`, seed 0 / 3-seed, [`results/generative_qwen05b_optC_sup`](../../results/generative_qwen05b_optC_sup/README.md)) | `12,000` (7 ep) | `test_heldout` | **`1.000` / `0.9967`** | `0.9436` / `0.9558` | `0.3141` / `0.3201` | **`0.9627` / `0.9414`** | **`0.4617` / `0.4291`** | `2.91e-6` |
| `ylm_minilm_s0.pt` (frozen `MiniLM-L6-v2`) | `61,619` (60 ep) | `test_heldout` | n/a (direct head) | `0.8338` | `0.6480` | `0.8918` | `0.5895` | `2.29e-6`–`3.25e-6` |
| `ylm_matscibert_s0.pt` (frozen `MatSciBERT`) | `61,619` (60 ep) | `test_heldout` | n/a (direct head) | `0.8678` | `0.6025` | `0.9085` | `0.5366` | `2.51e-6`–`2.85e-6` |

### Scope & Honest Takeaway
- **Molecular dipole & `<vec>` syntax**: Autoregressive text decoding emits `<vec>` on `99.5%` of `test` and `95.0%` of `test_heldout` prompts, predicts molecular dipole vectors well below the zero-vector baseline (`0.2691` vs `1.4428` Debye MAE on `test`, `0.4847` vs `1.4817` Debye MAE on `test_heldout`; `0.9830` / `0.9161` cosine), and preserves exact O(3) rotation + reflection symmetry (`~2.6e-6` float32 round-off; symmetry check only) with zero external Hugging Face downloads.
- **Character-level force head has not learned a measurable signal (`generative_v0` vs `Qwen2.5-0.5B` vs 60-epoch direct v0)**: On per-atom forces, the shipped character-level `generative_v0` gets `2.0097` eV/A MAE on `test` (`0.2468` cosine) and `2.2552` eV/A MAE on `test_heldout` (`0.1096` cosine), sitting right at the trivial always-zero baseline (`2.0500` eV/A on `test`, `2.1998` eV/A on `test_heldout` — only `2.0%` below zero on `test` and `2.5%` worse than zero on `test_heldout`). Replacing the character-level decoder with pretrained BPE `hf:Qwen/Qwen2.5-0.5B` (`xattnA`, no pointer supervision, `4,800` questions; [`results/generative_qwen05b_v0/`](../../results/generative_qwen05b_v0/README.md)) lifts force cosine to `0.5176 ± 0.0578` on `test` and `0.5255 ± 0.0100` on `test_heldout`. Upgrading the adapter to **`Option C (channelwise)` + `<vec>` atom-pointer supervision (`--attn-sup 0.5`, `--vec-loss-weight 2.5`)** on `12,000` training questions ([`results/generative_qwen05b_optC_sup/`](../../results/generative_qwen05b_optC_sup/README.md)) reaches **`100.0%` (`test`) / `98.67%` (`test_heldout`) `<vec>` atom-pointer accuracy**, **`0.9471 ± 0.0206` (`test`) / `0.9414 ± 0.0179` (`test_heldout`) force cosine**, and **`0.4121 ± 0.0312` (`test`) / `0.4291 ± 0.0322` (`test_heldout`) eV/A force MAE** — approaching 60-epoch full-dataset (`61,619`-question) `ylm_matscibert_s0.pt` in-distribution (`0.3265` eV/A) and **surpassing both `ylm_matscibert_s0.pt` (`0.5366` eV/A, `0.9085` cos) and `ylm_minilm_s0.pt` (`0.5895` eV/A, `0.8918` cos) on unseen held-out wordings** ([`same_split_comparison.json`](same_split_comparison.json)).
- **Element coverage (`H, C, N, O, F` only)**: Although `model_cfg.n_elements` is `100`, only rows `[1, 6, 7, 8, 9]` were copied from the QM9 v0 encoder and trained (`config.json` `"trained_elements"`). Rows `0, 2..5` and `10..99` remain untrained; `YLMProbe` marks any structure containing other elements (such as `Li`, `S`, `P`, or `Cl`) as `"degraded": true` and emits an explicit warning (or exits non-zero with `--strict-elements`).

## Usage

```python
from src.toolkit.ingest import StructureFrame
from src.toolkit.probe import YLMProbe

probe = YLMProbe.from_checkpoint("checkpoints/generative_v0", device="cpu")
water = StructureFrame(Z=[8, 1, 1], pos_bohr=[[0.0, 0.0, 0.0], [1.81, 0.0, 0.0], [-0.45, 1.75, 0.0]], label="water")
out = probe.ask(water, "What is the dipole moment of the molecule?", verify_o3=True)
print(out.answer, out.vectors[0].vector_physical, out.o3_check.passed)  # o3_check is a symmetry check only
```
