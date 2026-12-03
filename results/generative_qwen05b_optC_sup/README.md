# Generative `<vec>` with Option C (`channelwise`) & Pointer Supervision (`hf:Qwen/Qwen2.5-0.5B`)

Three-seed (`0, 1, 2`) training and evaluation of `YLMCausalLM` (`mode="xattnC"`, `c_tp_mode="channelwise"`, `--attn-sup 0.5`, `--vec-loss-weight 2.5`, `sparse_lm_loss=True`, `hf:Qwen/Qwen2.5-0.5B`, `--freeze-lm-below 20`, `196.1M` trainable / `494.5M` total parameters) via [`scripts/65_train_generative_ylm.py`](../../scripts/65_train_generative_ylm.py) on the official `TensorQA-v0.1.0` QM9 GFN2-xTB splits (`12,000` train, `200` val, `200` `test`, `200` `test_heldout`; `7` epochs on UCLA Hoffman2 AMD EPYC 9634 node `g19`).

## Controlled Progression on Exact Same 200-Item Splits (`s0` & 3-Seed Mean ± Std)

`seed=0` ([`s0/results.json`](s0/results.json)) evaluates on the **exact same 200 `test` and 200 `test_heldout` question IDs** as [`checkpoints/generative_v0`](../../checkpoints/generative_v0/README.md) and [`results/generative_qwen05b_v0`](../generative_qwen05b_v0/README.md) (verified by identical zero-vector MAEs: `1.4428` / `1.4817` Debye and `2.0500` / `2.1998` eV/A). Mean ± std over seeds `0, 1, 2` is aggregated in [`summary.json`](summary.json):

| Model | Train budget | Split (`n=200`) | `<vec>` emission | `<vec>` atom acc | Dipole cosine | Dipole MAE (Debye) | Force cosine | Force MAE (eV/A) | O(3) rot / ref err |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `Zero vector (always 0)` (seed 0 / 3-seed) | `0` | `test` | n/a | n/a | `undefined` | `1.4428` / `1.5173` | `undefined` | `2.0500` / `2.1021` | `0` |
| `generative_v0` (`CharTokenizer` GPT-2, `xattnA`) | `4,800` (16 ep) | `test` | `0.995` | n/a | **0.9830** | `0.2691` | `0.2468` | `2.0097` | `2.64e-6` |
| `Qwen2.5-0.5B + <vec>` (`xattnA`, no `attn_sup`, 3 seeds) | `4,800` (5 ep) | `test` | `1.000 ± 0.000` | n/a | `0.9726 ± 0.0104` | **0.2646 ± 0.0201** | `0.5176 ± 0.0578` | `1.5800 ± 0.0862` | `2.34e-6` |
| **`Qwen2.5-0.5B + Option C (cw) + <vec>` (seed 0)** | `12,000` (7 ep) | `test` | **1.000** | **1.0000** | `0.9708` | `0.3069` | **0.9650** | **0.4343** | `1.46e-06` |
| **`Qwen2.5-0.5B + Option C (cw) + <vec>` (3 seeds `0, 1, 2`)** | `12,000` (7 ep) | `test` | **1.0000 ± 0.0000** | **1.0000 ± 0.0000** | `0.9650 ± 0.0094` | `0.3293 ± 0.0324` | **0.9471 ± 0.0206** | **0.4121 ± 0.0312** | `3.22e-06` |
| `Zero vector (always 0)` (seed 0 / 3-seed) | `0` | `test_heldout` | n/a | n/a | `undefined` | `1.4817` / `1.5267` | `undefined` | `2.1998` / `2.0697` | `0` |
| `generative_v0` (`CharTokenizer` GPT-2, `xattnA`) | `4,800` (16 ep) | `test_heldout` | `0.950` | n/a | `0.9161` | `0.4847` | `0.1096` | `2.2552` | `2.50e-6` |
| `Qwen2.5-0.5B + <vec>` (`xattnA`, no `attn_sup`, 3 seeds) | `4,800` (5 ep) | `test_heldout` | `0.9967 ± 0.0047` | n/a | `0.9639 ± 0.0139` | **0.2473 ± 0.0249** | `0.5255 ± 0.0100` | `1.5678 ± 0.1748` | `2.10e-6` |
| **`Qwen2.5-0.5B + Option C (cw) + <vec>` (seed 0)** | `12,000` (7 ep) | `test_heldout` | **1.000** | **0.9900** | `0.9436` | `0.3141` | **0.9627** | **0.4617** | `3.22e-06` |
| **`Qwen2.5-0.5B + Option C (cw) + <vec>` (3 seeds `0, 1, 2`)** | `12,000` (7 ep) | `test_heldout` | **0.9967 ± 0.0047** | **0.9867 ± 0.0047** | `0.9558 ± 0.0168` | `0.3201 ± 0.0169` | **0.9414 ± 0.0179** | **0.4291 ± 0.0322** | `2.91e-06` |

## Key Takeaways & Checkpoint Receipts

- **Closing the generative `<vec>` force gap**: Upgrading the adapter from `xattnA` (unsupervised routing) to `xattnC (channelwise)` + `<vec>` atom-pointer supervision (`--attn-sup 0.5`, `--vec-loss-weight 2.5`) on `12,000` official v0 training questions raises `<vec>` force atom-pointer accuracy to **`100.00%`** on `test` and **`98.67%`** on `test_heldout`, lifting autoregressive `<vec>` force cosine from `0.5176` to **`0.9471 ± 0.0206`** on `test` (`0.4121 ± 0.0312` eV/A MAE) and from `0.5255` to **`0.9414 ± 0.0179`** on `test_heldout` (`0.4291 ± 0.0322` eV/A MAE).
- **Surpassing frozen-encoder direct v0 checkpoints on held-out wordings (`test_heldout`)**: On the exact same `seed=0` `test_heldout` split, autoregressive `Qwen2.5-0.5B + Option C (channelwise) + <vec>` achieves **`0.4617` eV/A force MAE (`0.9627` cosine) and `0.3141` Debye dipole MAE (`0.9436` cosine)** at `12,000` training examples — outperforming the 60-epoch full-dataset (`61,619`-question) frozen-encoder `ylm_matscibert_s0.pt` (`0.5366` eV/A force MAE / `0.9085` cosine, `0.6025` Debye dipole MAE / `0.8678` cosine; [`checkpoints/generative_v0/same_split_comparison.json`](../../checkpoints/generative_v0/same_split_comparison.json)), because fine-tuning the upper causal BPE layers (`20..23`) co-adapts semantic paraphrase resolution directly with the equivariant `<vec>` side stream.
- **External Hoffman2 scratch checkpoints (multi-GB weights excluded from git)**:
  - `seed=0`: SHA-256 `aef4a1ed7c66872aded12a12254eaef81d67c85a62ca6f48c63118837b026c79` ([`s0/results.json`](s0/results.json))
  - `seed=1`: SHA-256 `721c848100346185c51c58196b84db3045aeb3a43acdda97519cbd4aba007b77` ([`s1/results.json`](s1/results.json))
  - `seed=2`: SHA-256 `7d4700f63e4a03b073997e4fb5f47c644d0d8ad0151d0f84cc04045f64e11d99` ([`s2/results.json`](s2/results.json))
