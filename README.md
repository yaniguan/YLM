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

### Controlled symmetry-preserving comparison on packaged TensorQA-v0 (`scripts/68_v0_equivariant_comparison.py`, 3 seeds, 32 rotations + reflections)

Evaluated across `21` runs (`7` symmetry-preserving architectures × `3` seeds `0, 1, 2`) on the exact official `TensorQA-v0` benchmark (`84,757` questions; `32` random SO(3) rotations + O(3) reflections, full force + dipole tables in [`results/v0_equivariant_comparison/README.md`](results/v0_equivariant_comparison/README.md)). All irreps-based arms share the exact same frozen 60-epoch official-v0 `Encoder` (`checkpoints/v0/ylm_matscibert_s0.pt`) rotated via exact Wigner-$D$ representations during `25`-epoch training and evaluation, while `FrameAveragingBaseline` (`8` PCA canonical frames per molecule) operates directly on rotated coordinates:

| Architecture (`3` seeds `0, 1, 2`, `32` rotations + reflections) | `test` Force MAE | `test` Force cos | `test` Atom acc | `test_heldout` Force MAE / cos / atom acc | O(3) eq err |
|---|---:|---:|---:|---:|---:|
| `FrameAveragingBaseline` (`8` PCA frames, MiniLM) | `0.03879 ± 0.00090` | `0.2500 ± 0.0357` | `0.167 ± 0.084` | `0.03924` / `0.2390` / `0.171` | `6.69e-6` |
| `EquiLLMBaseline` (`0e` bridge + `1o` bypass, MiniLM) | `0.00714 ± 0.00087` | `0.9501 ± 0.0111` | `0.829 ± 0.118` | `0.00827` / `0.9362` / `0.828` | `4.38e-6` |
| `EquiLLMBaseline` (`0e` bridge + `1o` bypass, MatSciBERT) | `0.00632 ± 0.00027` | `0.9621 ± 0.0024` | `0.930 ± 0.017` | `0.00710` / `0.9519` / `0.929` | `4.35e-6` |
| `YLM Option A` (unsupervised routing, MiniLM) | `0.01693 ± 0.00587` | `0.8162 ± 0.0830` | `0.297 ± 0.386` | `0.02179` / `0.7431` / `0.251` | `4.87e-6` |
| **`YLM Option C (channelwise)` + `--attn_sup 0.1` (MiniLM)** | **`0.00597 ± 0.00004`** | **`0.9693 ± 0.0008`** | **`0.999 ± 0.000`** | **`0.00700` / `0.9550` / `0.996`** | `4.27e-6` |
| **`YLM Option C (channelwise)` + `--attn_sup 0.1` (MatSciBERT)** | `0.00609 ± 0.00005` | `0.9685 ± 0.0002` | **`0.999 ± 0.000`** | `0.00823` / `0.9434` / `0.982` | `4.26e-6` |
| **`YLM Option C (channelwise, K=2)` + `--attn_sup 0.1` (MatSciBERT)** | `0.00647 ± 0.00028` | `0.9656 ± 0.0025` | `0.998 ± 0.001` | `0.00778` / `0.9541` / `0.995` | `4.28e-6` |

`FrameAveragingBaseline` fits molecular dipoles (`0.9136 ± 0.0172` cosine) yet collapses on per-atom forces (`0.2500 ± 0.0357` cosine, `0.167` atom accuracy) because whole-molecule PCA eigenframes scramble local bonding neighborhoods across conformers. Combining `Option C (channelwise)` Clebsch-Gordan cross-attention with `--attn_sup 0.1` pointer supervision drives atom-pointer accuracy to **`99.9%`** (`test`) and **`99.5%–99.6%`** (`test_heldout`), reducing force MAE below both `EquiLLMBaseline (MiniLM)` (`0.00597` vs `0.00714`, `-16.4%`) and `EquiLLMBaseline (MatSciBERT)` (`0.00597` / `0.00609` vs `0.00632`), while stacking a second interactive cross-attention block (`K=2`) yields the lowest dipole MAE on both `test` (`0.08206 ± 0.00126`) and `test_heldout` (`0.14510 ± 0.00821`) and tightens MatSciBERT held-out force MAE from `0.00823` to `0.00778` (`0.9434 -> 0.9541` cosine).

### Natural functional-group & chemical-role TensorQA (`ChemSemanticQA`, `scripts/67_chem_semantic_benchmark.py`)

When questions refer to organic functional groups (*carbonyl*, *hydroxyl*, *epoxide*, *acyclic ether*, *nitrile*, *amine*) and unseen held-out chemical terminology (*acyl*, *oxirane*, *carbinol -OH*, *cyano*, *dialkyl alkoxy*) plus bond-level compositional differences/projections — without rigid `the <element> atom bonded to ...` syntax — both hand-written regex parsers (`rule_v0` and `rule_exec+syn`) fall to **`0.0%` parse rate (`0.0000` cosine)**. Evaluated across `3 data seeds × 3 model seeds` (`9` runs/arm, `~12,300` train / `~5,300` test items per seed on molecule-disjoint QM9 GFN2-xTB splits) under `K=32` random O(3) rotations + improper reflections with `MatSciBERT` ([`results/chem_semantic_qa/README.md`](results/chem_semantic_qa/README.md), [`results/chem_semantic_qa/results.json`](results/chem_semantic_qa/results.json)):

| Interface (`9` runs/arm, `K=32` O(3) rotations + reflections) | `matched`: `chem_id_single` / `chem_ood_single` / `chem_ood_comp` cos | `output_only` (vector MSE alone): `id` / `ood_single` / `ood_comp` cos | `chem_ood_single` MAE (`matched`) | O(3) eq err | Parse rate |
|---|---:|---:|---:|---:|---:|
| Zero vector (`pred = [0, 0, 0]`) | `undefined` (MAE `0.0432` / `0.0432` / `0.0600`) | `undefined` | `0.0432` | `0` | n/a |
| Rule parser v0 (`src/parse_question.py`) & `rule_exec+syn` | `0.0000` / `0.0000` / `0.0000` | `0.0000` / `0.0000` / `0.0000` | `0.0432` | `0` | `0.000` |
| Scalar invariants + MatSciBERT (rot-aug MLP) | `0.0002` / `0.0002` / `-0.0002` | `0.0002` / `0.0002` / `0.0007` | `0.0432` | `1.32e+00` | learned |
| `EquiLLM`-style invariant bridge + `1o` (single ptr) | `0.7210` / `0.4798` / `0.3537` | `0.2813` / `0.1895` / `0.3575` | `0.0323` | `5.07e-6` | learned |
| Contextual `ProgModel` + exact O(3) executor | `0.8511` / `0.7073` / `0.6272` | `0.1623` / `0.1218` / `0.1429` | `0.0246` | `4.34e-6` | learned |
| **Contextual `YLM Option C (channelwise)`** | **`0.9701` / `0.8305` / `0.6574`** | **`0.7012` / `0.4337` / `0.5104`** | **`0.0146`** | `4.63e-6` | learned |

Under `--supervision matched`, **contextual `YLM Option C (channelwise)`** outperforms both `EquiLLM` (`+24.9` / `+35.1` / `+30.4` cosine points) and `ProgModel` (`+11.9` / `+12.3` / `+3.0` cosine points, cutting unseen chemical-terminology force MAE by `40.7%` from `0.0246` to `0.0146` Ha/Bohr) because Clebsch-Gordan `l=2` angular features distinguish trigonal `sp2` carbonyls, strained 3-ring epoxides (`oxirane`), and linear nitriles (`cyano`) directly in the equivariant cross-attention keys/values. Under `--supervision output_only` (pure 3D vector MSE without pointer or per-atom force labels), discrete `ProgModel` collapses (`0.1623` / `0.1218` / `0.1429`) while continuous `YLM Option C (channelwise)` still learns end-to-end (`0.7012` / `0.4337` / `0.5104`).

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

<a id="reproduce"></a>To reproduce the **official v0 benchmark** (`84,757` questions, `584` unique strings; pinned SHA-256 digests in [`DATA_CARD.md`](DATA_CARD.md)), unpack `tensorqa_v0.tar.gz` from the [v0.1.0 release](https://github.com/yaniguan/YLM/releases/tag/v0.1.0) with `python scripts/06b_unpack_release.py --download`, check it with `python -m src.provenance --check-v0 data/tensorqa_v0.json`, then run `scripts/03_embed_text.py`, `scripts/04_train.py` and `scripts/07_make_table.py`. Multi-seed Option A/B/C tables come from `scripts/17_make_options_table.py` (or `colab/ylm_train.ipynb` with `YLM_MODE=options`). Wave-2 controlled symmetry-preserving baselines run via `python scripts/68_v0_equivariant_comparison.py --labels data/qm9_xtb.pkl --questions data/tensorqa_v0.json`, `ChemSemanticQA` functional-group benchmarks via `python scripts/67_chem_semantic_benchmark.py --labels data/qm9_xtb.pkl --text-encoder matscibert`, and generative `Qwen2.5-0.5B + Option C + <vec>` runs via `python scripts/65_train_generative_ylm.py --lm hf:Qwen/Qwen2.5-0.5B --mode xattnC --c-tp-mode channelwise --attn-sup 0.5 --vec-loss-weight 2.5 --max-train 12000 --epochs 7`. Rebuilding from `qm9.zip` with `scripts/01`–`02` gives a different question file, so do not compare it directly to the v0 table above.

Post-training: `ylm posttrain` (SFT + DPO on `YLMCausalLM`), `scripts/20_pretrain_lm.py`, `scripts/21_posttrain.py`, `scripts/22_downstream_eval.py`, and `lab/run_m3_distill.py` (`SFT -> DPO -> GRPO`).

Protocol packing:

- `src/tasks/packing.py` packs variable-length protocols with `position_ids` reset per segment and a block-diagonal causal mask.
- `flat_varlen_metadata` returns the global `cu_seqlens` / `max_seqlen` used by varlen FlashAttention.
- `validate_packed_isolation` and `segment_leakage` check that changing one protocol leaves the logits and gradients of every other protocol unchanged.
- `src/tasks/protocol_trajectory_pack.py` reads the density-annotated protocols and interleaved `protocol-trajectory/v1` corpus built by `labbench-posttrain`. It drops low-density and filler-heavy protocols, along with any trajectory that uses them, splits long documents into independent chunks, bins them once with OBFD, and yields isolated micro-batches.

## Limitations / status

- **v0 labels and element coverage.** Labels in `TensorQA-v0` are GFN2-xTB (semi-empirical), not DFT, on `19,843` QM9 molecules containing `H, C, N, O, F` (`trained_elements = [1, 6, 7, 8, 9]`) only. The unpacked `v0.1.0` archive (`scripts/06b_unpack_release.py`) includes molecular `dipole` for all `19,843` molecules, per-atom `forces` **only** on asked target atoms (`57,211` of `356,749` atoms = `16.0%`; remaining forces are `NaN`), and `NaN` for `energy` across all `19,843` molecules ([`DATA_CARD.md`](DATA_CARD.md)). `YLMProbe` warns and sets `"degraded": true` on any element outside `[1, 6, 7, 8, 9]` (such as `Li`, `S`, `P`, `Cl`; pass `--strict-elements` to exit non-zero).
- **Generative `<vec>` Causal LM (`checkpoints/generative_v0/`, `results/generative_qwen05b_v0/`, & `results/generative_qwen05b_optC_sup/`).** On the 200-item `test` and `test_heldout` subsets, the shipped offline `generative_v0` (`2.76M` character-level GPT-2 trained from scratch on `4,800` questions) emits `<vec>` (`99.5%` / `95.0%`), preserves exact O(3) symmetry (`~2.6e-6` float32 round-off; symmetry check only), and learns molecular dipole vectors well below the zero-vector baseline (`0.2691` vs `1.4428` Debye MAE on `test`, `0.4847` vs `1.4817` Debye MAE on `test_heldout`; `0.9830` / `0.9161` cosine; [`checkpoints/generative_v0/README.md`](checkpoints/generative_v0/README.md)), while **its character-level force head sits at the zero-vector level** (`2.0097` vs `2.0500` eV/A MAE on `test`, `0.2468` cosine; `2.2552` vs `2.1998` eV/A on `test_heldout`, `0.1096` cosine). Fine-tuning pretrained BPE `hf:Qwen/Qwen2.5-0.5B` with `xattnA` and no pointer supervision (`4,800` questions; [`results/generative_qwen05b_v0/`](results/generative_qwen05b_v0/README.md)) lifts force cosine to `0.5176 ± 0.0578` (`test`) and `0.5255 ± 0.0100` (`test_heldout`), while upgrading to **`Option C (channelwise)` + `<vec>` atom-pointer supervision (`--attn-sup 0.5`, `--vec-loss-weight 2.5`, `12,000` questions, `3` seeds `0, 1, 2`; [`results/generative_qwen05b_optC_sup/`](results/generative_qwen05b_optC_sup/README.md))** reaches **`100.0%` (`test`) / `98.67%` (`test_heldout`) `<vec>` atom-pointer accuracy**, **`0.9471 ± 0.0206` (`test`) / `0.9414 ± 0.0179` (`test_heldout`) force cosine**, and **`0.4121 ± 0.0312` (`test`) / `0.4291 ± 0.0322` (`test_heldout`) eV/A force MAE** — approaching 60-epoch full-dataset (`61,619`-question) `ylm_matscibert_s0.pt` in-distribution (`0.3265` eV/A) and **surpassing `ylm_matscibert_s0.pt` (`0.5366` eV/A, `0.9085` cosine) and `ylm_minilm_s0.pt` (`0.5895` eV/A, `0.8918` cosine) on unseen held-out wordings** ([`checkpoints/generative_v0/same_split_comparison.json`](checkpoints/generative_v0/same_split_comparison.json)).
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
