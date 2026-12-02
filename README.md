<p>
  <a href="https://antigravity.google/"><img src="assets/google-antigravity-logo.svg" alt="Google Antigravity" height="40" align="left"></a>
  <sub>This project uses API credits from the Google Antigravity for Science program. Thank you, Google Antigravity!</sub>
</p>
<br clear="left">

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/YLM_mark_dark.svg">
  <img src="assets/YLM_mark_light.svg" alt="YLM logo" width="96">
</picture>

# YLM

**Ask a question in words, get a 3D vector back that rotates exactly with the molecule.**

**Project page & interactive 3D demo: https://yaniguan.github.io/YLM/**

[![Project Page](https://img.shields.io/badge/project_page-yaniguan.github.io%2FYLM-b5d88e.svg)](https://yaniguan.github.io/YLM/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](environment.yml)
[![tests](https://github.com/yaniguan/YLM/actions/workflows/tests.yml/badge.svg)](https://github.com/yaniguan/YLM/actions/workflows/tests.yml)

</div>

## What it does

YLM (Y_lm + Language Model) lets text tokens attend directly to rotation-equivariant 3D features. Ask *"What is the force on the oxygen atom bonded to two carbons?"* and the model picks the atom from the words and returns a force vector. Rotate the molecule and the answer rotates with it, exactly, by construction.

## Quickstart

```bash
git clone https://github.com/yaniguan/YLM.git && cd YLM
pip install torch "e3nn==0.6.0" numpy transformers
```

Training runs, Colab notebooks, and `environment.yml` use `e3nn==0.6.0` (`e3nn==0.4.4` also loads the v0 checkpoints and is tested in CI).

Run from the repo root (the v0 checkpoints are in `checkpoints/v0/`; the text encoder downloads from Hugging Face):

```python
import torch
from src.model import YLM          # import before e3nn (sets up its loader)
from src.inference import predict_vector
from e3nn import o3
from transformers import AutoModel, AutoTokenizer

ck = torch.load("checkpoints/v0/ylm_minilm_s0.pt", map_location="cpu", weights_only=False)  # trusted repo file
name = "sentence-transformers/all-MiniLM-L6-v2"
tok, lm = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).eval()

def encode(q):  # frozen text encoder -> token states (T, d)
    with torch.no_grad():
        return lm(**tok(q, return_tensors="pt")).last_hidden_state[0]

model = YLM(text_dim=lm.config.hidden_size, text_mode="text", option="A")
model.load_state_dict(ck["state_dict"])
force_scale = torch.tensor(ck["scale"])[1]

Z = [8, 1, 1]                                   # water
pos = torch.tensor([[0.0, 0.0, 0.0], [1.81, 0.0, 0.0], [-0.45, 1.75, 0.0]])  # bohr
q = "What is the force on the oxygen atom?"

f = predict_vector(model, Z, pos, q, encode, task=1) * force_scale
R = o3.rand_matrix()
f_rot = predict_vector(model, Z, pos @ R.T, q, encode, task=1) * force_scale
print("force (hartree/bohr):", f.tolist())
print("rotation error:", ((f_rot - R @ f).norm() / f.norm()).item())
```

```text
force (hartree/bohr): [-0.0102, -0.0132, 0.0]
rotation error: 1.2e-06
```

`task=0` asks for the molecular dipole instead. To evaluate on the full benchmark, build the data (QM9 + GFN2-xTB, see [Reproduce](#reproduce)) and run `python scripts/09_eval_checkpoint.py --ckpt checkpoints/v0/ylm_matscibert_s0.pt --demo`.

### Autoregressive `<vec>` Causal LM quickstart (molecular dipole, no extra downloads)

`checkpoints/generative_v0/` ships a self-contained `YLMCausalLM` (`mode="xattnA"`, `vec_readout=True`, `CharTokenizer`, `trained_elements=[1, 6, 7, 8, 9]`) that emits `<vec>` tokens alongside O(3)-equivariant 3D molecular dipole vectors (`Debye`, `0.2691` vs `1.4428` zero-vector MAE on `test`). Note that `generative_v0`'s character-level force head sits at the trivial zero-vector level (`2.0097` vs `2.0500` eV/A on `test`, `2.2552` vs `2.1998` eV/A on `test_heldout`) and has not learned a measurable force signal — use `checkpoints/v0/ylm_matscibert_s0.pt` or `ylm_minilm_s0.pt` for per-atom force queries:

```python
from src.toolkit.ingest import StructureFrame
from src.toolkit.probe import YLMProbe

probe = YLMProbe.from_checkpoint("checkpoints/generative_v0", device="cpu")
water = StructureFrame(Z=[8, 1, 1], pos_bohr=[[0.0, 0.0, 0.0], [1.81, 0.0, 0.0], [-0.45, 1.75, 0.0]], label="water")
res = probe.ask(water, "What is the dipole moment of the molecule?", verify_o3=True)
print(res.answer)                          # -> dipole <vec> Debye
print(res.vectors[0].vector_physical)      # 3D vector in Debye
print("O(3) symmetry check:", res.o3_check.passed)  # symmetry check only (not answer quality)
```

## Key features

- **Irreps-to-Text cross-attention.** Text queries l ≥ 1 irreps directly. Attention weights use only invariants, so the output is exactly SE(3)-equivariant.
- **Three attention options.** A: invariant weights × equivariant values. B: direction-aware keys. C: text-weighted Clebsch-Gordan products.
- **TensorQA-v0 benchmark.** 84,757 dipole and force questions on 20k QM9 molecules, with held-out wordings ([data card](DATA_CARD.md)).
- **Rotation protocol.** Every test question is scored under 32 random rotations.
- **Small, shipped checkpoints.** 1–2 MB each in [`checkpoints/v0/`](checkpoints/v0/README.md), with a frozen MiniLM or MatSciBERT text encoder.

## Results

### TensorQA-v0 test set (Option A, 32 random rotations)

Force questions (hartree/bohr), evaluated on the packaged v0 question file (`84,757` questions, `584` unique strings).

| Result | Value | Source |
|---|---|---|
| Force cosine, YLM + MatSciBERT (5 seeds) | **0.960 ± 0.004** | [`results.md`](results.md) (made by `scripts/07_make_table.py`) |
| Force cosine, task ID instead of question text (4 seeds) | 0.113 ± 0.004 | [`results.md`](results.md) |
| Force MAE, YLM + MatSciBERT vs task ID (and zero vector) | 0.0064 vs 0.0424 (`0.04175` zero vector; 6.5× below zero) | [`results.md`](results.md) |
| Zero-vector baseline (`pred = [0, 0, 0]`) force MAE | 0.04175 unrotated (`0.0425` over 32 rotations), cos `undefined` | [`results.md`](results.md) (`src.baselines.zero_vector_metrics`) |
| Mean rotation (equivariance) error | **~2e-6** (float32 round-off) | [`checkpoints/v0/results.json`](checkpoints/v0/results.json) (`eq_err_mean`) |
| Force cosine on held-out wordings, MatSciBERT | 0.917 ± 0.021 | [`results.md`](results.md) |

Without the question text (`task ID` baseline) the model cannot tell which atom is asked about, so its force MAE (`0.0424` Ha/Bohr) sits right at the trivial always-zero baseline (`0.04175` unrotated, `0.0425` averaged over 32 random rotations) and its force direction is near random. With the text it drops `6.5×` below the zero-vector level. The worst-case rotation error (`eq_err` in `results.md`) reaches ~1e-3 on near-zero predictions.

### Multi-seed Options A / B / C on packaged TensorQA-v0 (MiniLM, 3 seeds, 32 random rotations)

Evaluated on the exact packaged `TensorQA-v0` benchmark (`84,757` questions, `584` unique strings, verified `provenance` SHA-256) across `3` seeds (`0, 1, 2`) under `32` random SO(3) rotations per test question (`scripts/17_make_options_table.py`, full dipole + force tables in [`results/options_v0/results_options_v0.md`](results/options_v0/results_options_v0.md) and [`results/options_v0/results_options_v0.json`](results/options_v0/results_options_v0.json)):

| Option (MiniLM, 3 seeds, 32 rotations) | Force MAE | Force cosine | Atom acc | Held-out force MAE / cosine / atom acc | Source |
|---|---:|---:|---:|---:|---|
| Option A | 0.0078 ± 0.0006 | 0.945 ± 0.006 | 0.581 ± 0.360 | 0.0116 ± 0.0009 / 0.896 ± 0.006 / 0.555 ± 0.348 | [`results_options_v0.md`](results/options_v0/results_options_v0.md) |
| Option B | 0.0075 ± 0.0010 | 0.949 ± 0.014 | 0.398 ± 0.200 | 0.0153 ± 0.0019 / 0.840 ± 0.030 / 0.322 ± 0.149 | [`results_options_v0.md`](results/options_v0/results_options_v0.md) |
| Option B (`--attn_sup 0.1`) | 0.0056 ± 0.0001 | **0.973 ± 0.001** | **1.000 ± 0.000** | 0.0110 ± 0.0044 / 0.887 ± 0.065 / **0.928 ± 0.068** | [`results_options_v0.md`](results/options_v0/results_options_v0.md) |
| Option C (`fully_connected`) | **0.0053 ± 0.0003** | **0.973 ± 0.002** | 0.826 ± 0.161 | 0.0166 ± 0.0071 / 0.871 ± 0.034 / 0.770 ± 0.142 | [`results_options_v0.md`](results/options_v0/results_options_v0.md) |
| Option C (`channelwise`, 18.8× smaller cross-attn) | 0.0054 ± 0.0005 | 0.972 ± 0.004 | 0.772 ± 0.211 | **0.0093 ± 0.0020** / **0.934 ± 0.022** / 0.756 ± 0.209 | [`results_options_v0.md`](results/options_v0/results_options_v0.md) |

Adding `--attn_sup 0.1` eliminates Option B's unsupervised routing variance (`atom_acc` `0.398 ± 0.200 -> 1.000 ± 0.000`, `0.928 ± 0.068` on held-out wordings) and improves force MAE from `0.0075` to `0.0056`. Full Option C achieves the lowest in-distribution force MAE (`0.0053 ± 0.0003`), while `18.8×`-smaller `channelwise` Option C matches it in-distribution (`0.0054 ± 0.0005`) and generalizes best to unseen held-out wordings (`0.0093 ± 0.0020` MAE, `0.934 ± 0.022` cosine). Multi-seed (`3` seeds) `3% / 10% / 30%` sample-efficiency curves for MiniLM, MatSciBERT, and task ID live in [`results.md`](results.md) and [`analysis/sample_efficiency.png`](https://github.com/yaniguan/YLM/blob/archive/pre-slim-2026-12/analysis/sample_efficiency.png).

## How it works

```mermaid
flowchart LR
    Q["Question text"] --> T["Frozen text encoder<br/>(MiniLM / MatSciBERT)"]
    X["3D atoms"] --> E["SE(3)-equivariant encoder<br/>(e3nn, l ≤ 2)"]
    T -- "queries (invariant)" --> A["Irreps-to-Text<br/>cross-attention"]
    E -- "keys + values (irreps)" --> A
    A --> R["Equivariant readout"]
    R --> V["Vector answer<br/>(force, dipole)"]
```

One rule: attention weights use only invariant numbers; anything with a direction is only scaled by invariants or combined through Clebsch-Gordan products. Rotating the input by R then rotates the output by R.

## Repo layout

```
src/          equivariant encoder (encoder.py), Irreps-to-Text cross-attention (irreps_to_text.py), YLM model,
              MACE / NequIP backbones, YLMCausalLM with <vec> output (ylm_lm.py), inference
src/tasks/    post-training: SFT, DPO, GRPO, sequence packing, Liger kernels, tokenizer, downstream tasks
src/toolkit/  `ylm` command-line tools, probe, MD hooks, reports
recipes/      co-scientist post-training recipe (schema, verifiers, workloads)
lab/          SFT -> DPO -> GRPO protocol distillation (M3), GRPO and packing profiles
scripts/      data, training, evaluation, post-training and profiling entry points
ablation/     seq_arm sequence-arm study
checkpoints/  shipped v0 and generative_v0 checkpoints
site/         project page (GitHub Pages)
```

## Reproduce

<a id="reproduce"></a>To reproduce the **official v0 benchmark** (`84,757` questions, `584` unique strings; pinned SHA-256 digests in [`DATA_CARD.md`](DATA_CARD.md)), unpack `tensorqa_v0.tar.gz` from the [v0.1.0 release](https://github.com/yaniguan/YLM/releases/tag/v0.1.0) with `python scripts/06b_unpack_release.py --download`, check it with `python -m src.provenance --check-v0 data/tensorqa_v0.json`, then run `scripts/03_embed_text.py`, `scripts/04_train.py` and `scripts/07_make_table.py`. Multi-seed Option A/B/C tables come from `scripts/17_make_options_table.py` (or `colab/ylm_train.ipynb` with `YLM_MODE=options`). Rebuilding from `qm9.zip` with `scripts/01`–`02` gives a different question file, so do not compare it directly to the v0 table above.

Post-training: `ylm posttrain` (SFT + DPO on `YLMCausalLM`), `scripts/20_pretrain_lm.py`, `scripts/21_posttrain.py`, `scripts/22_downstream_eval.py`, and `lab/run_m3_distill.py` (`SFT -> DPO -> GRPO`).

Protocol packing:

- `src/tasks/packing.py` packs variable-length protocols with `position_ids` reset per segment and a block-diagonal causal mask.
- `flat_varlen_metadata` returns the global `cu_seqlens` / `max_seqlen` used by varlen FlashAttention.
- `validate_packed_isolation` and `segment_leakage` check that changing one protocol leaves the logits and gradients of every other protocol unchanged.
- `src/tasks/protocol_trajectory_pack.py` reads the density-annotated protocols and interleaved `protocol-trajectory/v1` corpus built by `labbench-posttrain`. It drops low-density and filler-heavy protocols, along with any trajectory that uses them, splits long documents into independent chunks, bins them once with OBFD, and yields isolated micro-batches.

## Limitations / status

- **v0 labels and element coverage.** Labels in `TensorQA-v0` are GFN2-xTB (semi-empirical), not DFT, on `19,843` QM9 molecules containing `H, C, N, O, F` (`trained_elements = [1, 6, 7, 8, 9]`) only. The unpacked `v0.1.0` archive (`scripts/06b_unpack_release.py`) includes molecular `dipole` for all `19,843` molecules, per-atom `forces` **only** on asked target atoms (`57,211` of `356,749` atoms = `16.0%`; remaining forces are `NaN`), and `NaN` for `energy` across all `19,843` molecules ([`DATA_CARD.md`](DATA_CARD.md)). `YLMProbe` warns and sets `"degraded": true` on any element outside `[1, 6, 7, 8, 9]` (such as `Li`, `S`, `P`, `Cl`; pass `--strict-elements` to exit non-zero).
- **Generative `<vec>` Causal LM (`checkpoints/generative_v0/` & `results/generative_qwen05b_v0/`).** On the 200-item `test` and `test_heldout` subsets, the shipped offline `generative_v0` (`2.76M` character-level GPT-2 trained from scratch on `4,800` questions) emits `<vec>` (`99.5%` / `95.0%`), preserves exact O(3) symmetry (`~2.6e-6` float32 round-off; symmetry check only), and learns molecular dipole vectors well below the zero-vector baseline (`0.2691` vs `1.4428` Debye MAE on `test`, `0.4847` vs `1.4817` Debye MAE on `test_heldout`; `0.9830` / `0.9161` cosine; [`checkpoints/generative_v0/README.md`](checkpoints/generative_v0/README.md)), while **its character-level force head sits at the zero-vector level** (`2.0097` vs `2.0500` eV/A MAE on `test`, `0.2468` cosine; `2.2552` vs `2.1998` eV/A on `test_heldout`, `0.1096` cosine). Fine-tuning pretrained BPE `hf:Qwen/Qwen2.5-0.5B` (`--freeze-lm-below 20`, 3 seeds `0, 1, 2` at the same `4,800`-question budget; [`results/generative_qwen05b_v0/`](results/generative_qwen05b_v0/README.md)) reaches `1.000` / `0.9967` `<vec>` emission, halves held-out dipole MAE (`0.2473 ± 0.0249` Debye, `0.9639 ± 0.0139` cosine), and lifts force cosine to **`0.5176 ± 0.0578`** on `test` and **`0.5255 ± 0.0100`** (`4.8×`) on `test_heldout` (`1.5800 ± 0.0862` vs `2.1021` zero-vector eV/A MAE on `test`, `1.5678 ± 0.1748` vs `2.0697` on `test_heldout`). Dedicated 60-epoch full-dataset (`61,619` questions) direct-readout checkpoints (`ylm_matscibert_s0.pt` at `0.3265` / `0.5366` eV/A MAE, `0.9708` / `0.9085` cosine; `ylm_minilm_s0.pt` at `0.3839` / `0.5895` eV/A MAE, `0.9447` / `0.8918` cosine; [`checkpoints/generative_v0/same_split_comparison.json`](checkpoints/generative_v0/same_split_comparison.json)) still outperform `4,800`-sample generative `<vec>` models by `3×`–`5×` on per-atom force MAE.
- **Unpaired coordinates-as-text baselines.** Single-seed `Qwen2.5-0.5B` coordinates-as-text runs (`v1–v3`, including `llm07` differential LR `2e-5` / head `1e-4`) stayed at `0.0425` Ha/Bohr force MAE (`~0.00` force cosine, `1.4`–`1.9` rotation error), though they do not rule out much larger fine-tuned text-only LLMs.

## Command-line tools and browser Studio (`ylm`)

Install the repo in editable mode (`pip install -e .`) to get the `ylm` command,
the `src.toolkit` Python helpers and 3D HTML reports.

```bash
# Ask a question on a molecule (pass --allow-download on first run if MatSciBERT is not cached locally)
ylm ask examples/water.xyz "What is the force vector on the oxygen atom?" --allow-download --verify-o3 --html water_probe.html

# Topic tools: battery solvation shells (emits degraded=true warning for untrained Li on QM9 v0 unless --mace is used), reactive MD, and drug pockets
ylm solvation examples/li_ec_shell.xyz --allow-download --verify-o3 --html solvation.html
ylm scan-traj examples/proton_transfer_traj.extxyz --allow-download --verify-o3 --html md_traj.html
ylm drug examples/indole_pocket.xyz --allow-download --verify-o3 --html drug_lead_opt.html

# Fine-tune a small language model with <vec> 3D vector output
ylm posttrain --input examples/proton_transfer_traj.extxyz --out runs/demo_lm --steps 20 --dpo-steps 4 --freeze-lm

# Export TensorQA as a local Hugging Face dataset folder (no upload)
ylm export-hf --labels data/qm9_xtb.pkl --v0 data/tensorqa_v0.json --out dist/hf_tensorqa --anonymized
```

## MACE / NequIP backbones and MD monitor

- **MACE and NequIP / Allegro backbones**: `src/mace_backbone.py` (`MACEEncoder`) and `src/nequip_backbone.py` (`NequIPEncoder`) plug pretrained MACE-MP-0, MACE-OFF23, or TorchScript NequIP/Allegro `.pth` models into `YLM` (`--mace` / `--nequip`), keeping exact 3D forces (`F = -dE/dx`) and crystal repeat boxes.
- **Live MD reaction monitor**: `src/toolkit/mlip_md.py` (`ylm run-md`) and `src/toolkit/md_hooks.py` (`OpenMMReactionReporter`, `LAMMPSReactionHook`) watch simulations step by step and log when bonds form, break, or transfer a proton (`H+`), saving SVG timelines and 3D HTML animations.

Older side parts (browser Studio server, physics audit, Ouroboros bridge, multi-task `YLMUniverseModel` and Uni-Mol comparison, TensorQA-v1 / pol / quad pipelines, token factory, LabLedger, LabLean, protocol-factor ablation, interface and scaling studies, the packing-vs-padding study, and older notes) were removed from `main` in December 2026. They are kept under the git tag [`archive/pre-slim-2026-12`](https://github.com/yaniguan/YLM/tree/archive/pre-slim-2026-12).

## Citation

Not published yet. Placeholder:

```bibtex
@misc{ylm2026,
  title  = {YLM: Irreps-to-Text Cross-Attention for Equivariant Language-Geometry Alignment},
  author = {Guan, Yani},
  year   = {2026},
  note   = {Work in progress}
}
```

## License

- Code: [MIT](LICENSE)
- Data and benchmark (TensorQA): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
