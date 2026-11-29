# Pretrained BPE Generative `<vec>` Benchmark (`hf:Qwen/Qwen2.5-0.5B`)

Three-seed (`0, 1, 2`) training and evaluation of `YLMCausalLM` (`mode="xattnA"`, `vec_readout=True`, `hf:Qwen/Qwen2.5-0.5B`, `--freeze-lm-below 20`, `196.2M` trainable / `494.6M` total parameters) via [`scripts/65_train_generative_ylm.py`](../../scripts/65_train_generative_ylm.py) on the official `TensorQA-v0.1.0` QM9 GFN2-xTB splits (`4,800` train, `160` val, `200` `test`, `200` `test_heldout`; `5` epochs on UCLA Hoffman2 node `g19`).

## Controlled Comparison at Equal `4,800`-Question Training Budget

`seed=0` (`s0/results.json`) evaluates on the **exact same 200 `test` and 200 `test_heldout` items** as [`checkpoints/generative_v0`](../../checkpoints/generative_v0/README.md) (verified by identical zero-vector MAEs: `1.4428` / `1.4817` Debye and `2.0500` / `2.1998` eV/A). Mean ± std over seeds `0, 1, 2` is aggregated in [`summary.json`](summary.json):

| Model | Train budget | Split (`n=200`) | `<vec>` emission | Dipole cosine | Dipole MAE (Debye) | Force cosine | Force MAE (eV/A) | O(3) rot / ref err |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `Zero vector (always 0)` (seed 0 / 3-seed mean) | `0` | `test` | n/a | `undefined` | `1.4428` / `1.5173 ± 0.0795` | `undefined` | `2.0500` / `2.1021 ± 0.0692` | `0` |
| `generative_v0` (`CharTokenizer` GPT-2, `2.76M`) | `4,800` (16 ep) | `test` | `0.995` | **0.9830** | `0.2691` | `0.2468` | `2.0097` | `2.64e-6` |
| `Qwen2.5-0.5B + <vec>` (seed 0, exact same split) | `4,800` (5 ep) | `test` | **1.000** | `0.9790` | **0.2447** | **0.4457** | **1.7019** | `2.44e-6` |
| `Qwen2.5-0.5B + <vec>` (3 seeds `0, 1, 2`) | `4,800` (5 ep) | `test` | **1.000 ± 0.000** | `0.9726 ± 0.0104` | `0.2646 ± 0.0201` | **0.5176 ± 0.0578** | **1.5800 ± 0.0862** | `2.34e-6` |
| `Zero vector (always 0)` (seed 0 / 3-seed mean) | `0` | `test_heldout` | n/a | `undefined` | `1.4817` / `1.5267 ± 0.0713` | `undefined` | `2.1998` / `2.0697 ± 0.1012` | `0` |
| `generative_v0` (`CharTokenizer` GPT-2, `2.76M`) | `4,800` (16 ep) | `test_heldout` | `0.950` | `0.9161` | `0.4847` | `0.1096` | `2.2552` | `2.50e-6` |
| `Qwen2.5-0.5B + <vec>` (seed 0, exact same split) | `4,800` (5 ep) | `test_heldout` | **1.000** | `0.9569` | `0.2387` | **0.5222** | `1.8102` | `2.11e-6` |
| `Qwen2.5-0.5B + <vec>` (3 seeds `0, 1, 2`) | `4,800` (5 ep) | `test_heldout` | **0.9967 ± 0.0047** | **0.9639 ± 0.0139** | **0.2473 ± 0.0249** | **0.5255 ± 0.0100** | **1.5678 ± 0.1748** | `2.10e-6` |

## Key Takeaways & Checkpoint Receipts

- **Genuine per-atom force signal under pretrained BPE**: Replacing the from-scratch character-level decoder (`generative_v0`) with pretrained `Qwen2.5-0.5B` at the same `4,800`-question budget lifts force cosine from `0.2468` to **`0.5176 ± 0.0578`** on `test` and from `0.1096` to **`0.5255 ± 0.0100`** (`4.8x`) on `test_heldout`, reducing force MAE `~24%` below the zero-vector baseline (`1.5800` vs `2.1021` eV/A on `test`, `1.5678` vs `2.0697` eV/A on `test_heldout`), while halving held-out dipole MAE (`0.2473` vs `0.4847` Debye) and preserving exact O(3) equivariance (`~2.2e-6` float32 round-off).
- **Remaining gap vs dedicated 60-epoch full-v0 direct readout**: Dedicated non-generative `checkpoints/v0/ylm_matscibert_s0.pt` (trained for `60` epochs on all `61,619` v0 train questions) still achieves substantially tighter force accuracy (`0.3265` / `0.5366` eV/A MAE, `0.9708` / `0.9085` cosine), so use `checkpoints/v0/` when highest per-atom force precision is required.
- **Note on raw `sample_generations` strings**: In `s0..s2/results.json` (kept unmodified as measured cluster outputs), `HFTokenizer.decode` previously passed `skip_special_tokens=True` across `<vec>` (`additional_special_tokens`), stripping `<vec>` from the human-readable preview string even though `tok.vec_id` was emitted (`vec_emission_rate = 1.000` / `0.9967`). `src/tasks/tokenizer.py` now preserves `<vec>` in `HFTokenizer.decode`.
- **External Hoffman2 scratch checkpoints (multi-GB weights excluded from git)**:
  - `seed=0`: SHA-256 `027f6cd3f9c7d4d08017f8c8a0b0c2c2bc19f6e6edf482e2ffc63d35eaa46365` ([`s0/results.json`](s0/results.json))
  - `seed=1`: SHA-256 `1801e19feac81a8021554e53d0c286292f32e476e051b976db9087bbf3354d55` ([`s1/results.json`](s1/results.json))
  - `seed=2`: SHA-256 `4e78fab0e1a26fda2d1bb859cc1e05be9d4a6eb31c64f4464947eff137d3d477` ([`s2/results.json`](s2/results.json))
