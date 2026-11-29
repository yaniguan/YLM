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

`task=0` asks for the molecular dipole instead. To evaluate on the full benchmark, build the data (QM9 + GFN2-xTB, steps 1–3 in [docs below](#reproduce)) and run `python scripts/09_eval_checkpoint.py --ckpt checkpoints/v0/ylm_matscibert_s0.pt --demo`.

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

Adding `--attn_sup 0.1` eliminates Option B's unsupervised routing variance (`atom_acc` `0.398 ± 0.200 -> 1.000 ± 0.000`, `0.928 ± 0.068` on held-out wordings) and improves force MAE from `0.0075` to `0.0056`. Full Option C achieves the lowest in-distribution force MAE (`0.0053 ± 0.0003`), while `18.8×`-smaller `channelwise` Option C matches it in-distribution (`0.0054 ± 0.0005`) and generalizes best to unseen held-out wordings (`0.0093 ± 0.0020` MAE, `0.934 ± 0.022` cosine). Multi-seed (`3` seeds) `3% / 10% / 30%` sample-efficiency curves for MiniLM, MatSciBERT, and task ID live in [`results.md`](results.md) and [`analysis/sample_efficiency.png`](analysis/sample_efficiency.png).

### Oct 30–31 Option runs (MiniLM, seed 0, 4 rotations + reflections)

Force questions (hartree/bohr), trained and scored in [`colab/ylm_train.ipynb`](colab/ylm_train.ipynb) under 4 rotations + reflections:

| Option | Force MAE | Force cosine | Atom acc | Held-out force MAE / cosine | Source |
|---|---|---|---|---|---|
| Option A | 0.00668 | 0.9559 | 0.909 | 0.0107 / 0.903 | [`docs/results_options_abc.md`](docs/results_options_abc.md) |
| Option B | 0.00680 | 0.9588 | 0.696 | 0.00952 / 0.923 | [`docs/results_options_abc.md`](docs/results_options_abc.md) |
| Option C | **0.00487** | **0.9762** | **0.920** | 0.0125 / 0.892 | [`docs/results_options_abc.md`](docs/results_options_abc.md) |

These Colab runs rebuilt the dataset from `qm9.zip` via `scripts/01`–`03`, and rebuilding does not produce the exact packaged v0 file (a fresh rebuild in [`docs/WORKLOG_oct29b.md`](docs/WORKLOG_oct29b.md) gave `84,787` questions and `571` unique strings vs `84,757` / `584` in v0), so compare Options A, B, and C within this table rather than directly against the v0 table above.

### Language-geometry interface generalization (`scripts/64_interface_generalization_study.py`, 3 data seeds × 3 model seeds)

On rigid v0 templates, a hand-written regex (`src/parse_question.py`) + equivariant force head matches learned interfaces. To measure what actually drives generalization beyond fixed templates without confounding architecture with supervision, `scripts/64_interface_generalization_study.py` evaluates five interfaces mounted on the **same** frozen 60-epoch QM9 `Encoder` (`checkpoints/v0/ylm_matscibert_s0.pt`) and frozen `MiniLM-L6-v2` embeddings across `3 data seeds × 3 model seeds` (`9` runs per arm) on molecule-disjoint official `TensorQA-v0.1.0` GFN2-xTB splits and `48` frozen held-out templates ([`data/ood_templates_v1.json`](data/ood_templates_v1.json), [`results/interface_generalization/results.json`](results/interface_generalization/results.json)). Because unpacked `v0.1.0` stores forces only on asked target atoms (`57,211 / 356,749` atoms = `16.0%`; [`DATA_CARD.md`](DATA_CARD.md)), `group_ood` tests **net force on `2`–`3` `N/O/F` atoms of one element class** (`147` two-atom and `9` three-atom masks per seed; `heteroatom` `109`, `oxygen` `31`, `nitrogen` `14`, `carbon` `2` in `data_seed=0`, recorded in `group_stats`). Cells report mean cosine similarity and 95% bootstrap confidence intervals `[lo, hi]` over test items under `--supervision matched` (every learned arm receives the same auxiliary `pointer CE` + `per-atom force MSE` alongside final-vector MSE; the trivial `zero_vector` baseline has `undefined` cosine and `0.03945` / `0.03945` / `0.04235` / `0.04760` Ha/Bohr MAE across the four splits):

| Interface | `rigid_single` cos | `ood_synonym_single` cos | `ood_synonym_comp` cos | `group_ood` cos (2–3 N/O/F class sum) | Rule parse rate (ID / OOD single / group) |
|---|---:|---:|---:|---:|---:|
| Zero vector (`pred = [0, 0, 0]`) | `undefined` (MAE `0.0395`) | `undefined` (MAE `0.0395`) | `undefined` (MAE `0.0424`) | `undefined` (MAE `0.0476`) | n/a |
| Rule parser + O(3) executor (`rule_exec`) | **0.8825** [0.8627, 0.9044] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | `0.989` / `0.000` / `0.000` |
| Rule parser + OOD synonyms & group rule (`rule_exec+syn`) | **0.8825** [0.8627, 0.9044] | **0.8825** [0.8627, 0.9044] | **0.8522** [0.8314, 0.8715] | 0.8413 [0.8151, 0.8671] | `0.989` / `0.989` / `0.917` |
| Option A continuous (`optA_cont`, matched) | 0.8156 [0.7926, 0.8371] | 0.6430 [0.6119, 0.6736] | 0.2081 [0.1793, 0.2358] | 0.8467 [0.8259, 0.8669] | learned |
| Option B/C-lite continuous (`optBC_cont`, matched) | 0.8494 [0.8276, 0.8709] | 0.7610 [0.7348, 0.7880] | 0.4178 [0.3866, 0.4477] | **0.8582** [0.8394, 0.8761] | learned (`4.3e-6` O(3) err) |
| Neuro-symbolic + O(3) executor (`GroupProgModel`, matched) | 0.8360 [0.8119, 0.8590] | 0.6942 [0.6675, 0.7224] | 0.3798 [0.3494, 0.4099] | 0.8569 [0.8376, 0.8757] | learned (`3.6e-6` O(3) err) |

Two controls explain these numbers (full `matched`, `output_only`, and historical `native` tables in [`results_baselines.md`](results_baselines.md)): (1) `rule_exec` gets `0.0000` on the OOD columns because its hand-written regex does not know the new synonym words (`center`, `connected to`, `outside any ring`, etc.) and lacks an element-group clause — adding those rules (`rule_exec+syn`) restores `0.8825 / 0.8522 / 0.8413`; (2) **auxiliary pointer + per-atom force supervision**, rather than the discrete neuro-symbolic executor itself, drives learned generalization — with final-vector MSE alone (`--supervision output_only`), `GroupProgModel` drops to `0.3172 / 0.2805 / 0.0783 / 0.5884` vs `0.5141 / 0.4775 / 0.1817 / 0.7842` for `optBC_cont`, whereas under matched supervision continuous `optBC_cont` matches or slightly outperforms `GroupProgModel` on every split while both two-pointer architectures double single-pointer `optA_cont` (`0.2081`) on two-atom compositional `diff`/`proj`.

### System-size & channelwise CG scaling (`scripts/66_scaling_benchmark.py`, `N = 15..400` atoms)

Measured parameter counts, fp32 checkpoint sizes, and single-molecule CPU forward latencies from QM9 (`N=15`) up to biomolecular pockets / crystal supercells (`N=400`, [`results/scaling/results.json`](results/scaling/results.json)):

| Architecture | Cross-attn params | Checkpoint (fp32) | `N=15` ms | `N=64` ms | `N=180` ms | `N=400` ms |
|---|---:|---:|---:|---:|---:|---:|
| Option A | 85,600 | 1.30 MB | 20.64 | 78.32 | 314.12 | 652.06 |
| Option C (`channelwise`) | **684,960** (**18.8× smaller**) | **3.59 MB** | 28.93 | 84.75 | 280.15 | 688.71 |
| Option C (`fully_connected`) | 12,881,568 | 50.12 MB | 39.71 | 97.89 | 273.40 | 603.42 |

### All-protocols naive padding vs sequence packing GPU training study (`lab/protocol_packing_study.py`, 3 seeds)

Measured across `90` GPU runs (`5` experiment blocks × `6` arms × `3` seeds `[0, 1, 2]`, `PyTorch 2.11.0+cu128`, `BF16` + LoRA `r=16`, `max_seq_len=1024`, `pack_seq_len=2048`) on UCLA Hoffman2 (`NVIDIA L40S` 48 GB and `NVIDIA A100-SXM4-40GB`) over protocol-disjoint `seq_arm`, `commercial_protocols_v1`, decontaminated `BioProBench` (`PQA`/`ORD`/`ERR`), `protocol_factors` (`calisol` + `items_own`), and strictly `eval_only` zero-shot `LAB-Bench` (full Iso-Epoch + Iso-Wall-Clock tables in [`lab/results/protocol_packing_vs_padding.md`](lab/results/protocol_packing_vs_padding.md) and [`docs/single_gpu_saturation.md`](docs/single_gpu_saturation.md)):

| Pooled All-Protocols Arm (`NVIDIA L40S`, 3 seeds) | Pad waste | Real `tok/s` (`0.6B` / `1.7B`) | Peak VRAM (`0.6B` / `1.7B`) | `1.7B` Iso-Epoch `seq_arm` / `ORD` $\tau$ / `LAB-Bench` | `1.7B` Iso-Wall Epochs / `PQA` / `ORD` $\tau$ |
|---|---:|---:|---:|---:|---:|
| `naive_global_pad` (`max_seq_len=1024`) | 71.5% | 3,361 / 2,299 | 37.55 / 33.87 GB | 52.8% / 0.522 / 25.7% | 0.83 ep / 38.0% / 0.437 |
| `naive_dynamic_pad` (random micro-batch) | 46.7% / 35.2% | 7,622 / 5,735 | 37.55 / 30.22 GB | 53.9% / 0.490 / 26.0% | 2.05 ep / 44.0% / 0.505 |
| `length_bucketed_pad` (length-sorted) | 1.0% / 0.4% | 14,246 / 8,096 | 37.53 / 28.39 GB | 58.3% / 0.520 / 29.8% | 2.91 ep / 48.0% / 0.531 |
| `naive_concat_unmasked` (no 4D mask / pos reset) | 3.8% / 3.7% | 11,417 / 7,017 | 19.67 / 28.56 GB | **47.2%** / 0.514 / 26.7% | 2.50 ep / 42.3% / 0.535 |
| `protocol_pack_tok_norm` (`OBFD` + 4D mask + Liger) | **0.7%** | **10,150 / 6,498** | **12.33 / 21.36 GB** | 55.6% / **0.535** / 26.2% | 2.33 ep / 44.3% / **0.541** |
| `protocol_pack_seq_norm` (`OBFD` + per-protocol CE) | **0.7%** | 8,244 / 5,599 | **12.33 / 21.36 GB** | **56.1%** / 0.531 / **27.6%** | 2.00 ep / 42.0% / 0.531 |

OBFD protocol-boundary packing + Liger fused kernels cuts padding waste from `65.4%–83.6%` to `0.0%–1.7%`, lowers peak VRAM by `67.2%` (`37.55 -> 12.33 GB` on `0.6B`; `37.55 -> 6.81 GB` on `seq_arm` `A100-40GB`) and `36.9%` (`33.87 -> 21.36 GB` on `1.7B`), avoids `naive_concat_unmasked`'s `-8.9 pp` cross-protocol leakage drop on `1.7B` `seq_arm` (`56.1% -> 47.2%`), and under `protocol_pack_seq_norm` protects short binary/MCQ protocols (`56.7%` pooled / `57.1%` domain `CALiSol` accuracy, `27.6%` `1.7B` zero-shot `LAB-Bench`) from long-completion gradient dominance while `protocol_pack_tok_norm` retains stronger token-dense `ERR` step repair (`0.045–0.059` vs `0.000`).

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

One rule: attention weights use only invariant numbers; anything with a direction is only scaled by invariants or combined through Clebsch-Gordan products. Rotating the input by R then rotates the output by R. Design details: [`docs/notes/03_technical_design.md`](docs/notes/03_technical_design.md).

## Repository scope & layout (2-tier map)

The repository is organized into two explicit tiers so the core equivariant language-geometry claims stay cleanly separated from domain and lab-verifier extensions:

### Tier 1 — Core Measured Equivariant Stack
- `src/encoder.py`, `src/irreps_to_text.py`, `src/model.py`: SE(3)/O(3)-equivariant `e3nn` message passing and Options A / B / C cross-attention (`c_tp_mode="channelwise"` cuts Option C cross-attention parameters **18.8x**, from `12.88M` to `0.68M`).
- `src/prog.py` (`ProgModel`, `GroupProgModel`): neuro-symbolic invariant semantic selector (`force`, `diff`, `proj`, 2–3 atom element-class `group`) paired with an exact O(3) vector executor (`scripts/64_interface_generalization_study.py`).
- `src/ylm_lm.py` (`YLMCausalLM` + `<vec>`): causal language model with `IrrepsAdapter` side streams that autoregressively generates text containing `<vec>` and emits O(3)-equivariant 3D vectors (`checkpoints/generative_v0/`, `scripts/65_train_generative_ylm.py`; offline character-level `generative_v0` learns dipole only, while pretrained BPE `Qwen2.5-0.5B + <vec>` in [`results/generative_qwen05b_v0/`](results/generative_qwen05b_v0/README.md) reaches `0.518 ± 0.058` / `0.526 ± 0.010` force cosine at `4,800` examples).
- `checkpoints/v0/` & `checkpoints/generative_v0/`: shipped 1–11 MB checkpoints + `src/api.py` sub-100ms CPU inference API + `ylm` CLI (`src/toolkit/`).
- `results/` & `tests/`: measured JSON artifacts (`results/options_v0/`, `results/fractions_v0/`, `results/v1_runs/`, [`results_v1.md`](results_v1.md), [`results_baselines.md`](results_baselines.md), [`results/generative_qwen05b_v0/`](results/generative_qwen05b_v0/README.md), [`results/universe_fullwidth_h2/`](results/universe_fullwidth_h2/README.md), `results/interface_generalization/`, `results/scaling/`), historical cluster logs (`results/cluster_logs/`), and float64 symmetry regression suites.
- `src/mace_backbone.py`, `src/nequip_backbone.py`, `src/universe_fm.py`: MACE / NequIP / Allegro adapters, OpenMM / LAMMPS live reaction hooks, Ouroboros 2D-to-3D stereo bridge, and chiral `0o` / symmetric `2e` multi-task heads (3-seed parameter-matched 32-rotation evaluations vs `Uni-Mol`, `Signed-Volume`, `GraphMVP`, and `EquiLLM` in [`results/universe_fullwidth_h2/`](results/universe_fullwidth_h2/README.md); `l=2` quadrupole and QM7b LR-CCSD polarizability tables in [`results_baselines.md`](results_baselines.md)).

### Tier 2 — Standalone Verifiers & Domain Extensions
- `lean/LabLean/`: Lean 4 formal verifier proving liquid-handling protocol safety and volume conservation (`0` `sorry`).
- `labledger/` & `lab/`: SHA-256 hash-chained experiment ledger, dual-DB SQL verifier, commercial-safe protocol recipes (`recipes/`), measured `M1–M4` protocol-brain baselines, OCSR + WignerFlow paired context evaluation, `Qwen3-8B -> Qwen3-1.7B` `SFT -> DPO -> GRPO` distillation + 4-bit `NF4` edge benchmark ([`docs/lab_scale_plan.md`](docs/lab_scale_plan.md), [`lab/results/`](lab/results/)), colocated single-GPU GRPO + sequence packing / Liger fused kernel profiling ([`docs/single_gpu_saturation.md`](docs/single_gpu_saturation.md)), and the 90-run (`6` arms × `3` seeds) all-protocols naive padding vs protocol-boundary sequence packing GPU training study across `seq_arm`, `commercial_protocols_v1`, `BioProBench`, `protocol_factors`, and zero-shot `LAB-Bench` ([`lab/results/protocol_packing_vs_padding.md`](lab/results/protocol_packing_vs_padding.md), [`lab/results/protocol_packing_vs_padding.json`](lab/results/protocol_packing_vs_padding.json)).
- `docs/notes/`: archived early design memos (`00_glossary.md`–`06_plan_12_weeks.md`, `HIGHLIGHTS.md`, `progress.md`, `waiting4gpu.md`).

<a id="reproduce"></a>To reproduce against the **exact official v0 benchmark** (`84,757` questions, `584` unique strings; pinned SHA-256 digests in [`DATA_CARD.md`](DATA_CARD.md)), unpack `tensorqa_v0.tar.gz` from the [v0.1.0 release](https://github.com/yaniguan/YLM/releases/tag/v0.1.0) with `python scripts/06b_unpack_release.py --download` and verify with `python -m src.provenance --check-v0 data/tensorqa_v0.json`, then run `scripts/03_embed_text.py`, `scripts/04_train.py`, and `scripts/07_make_table.py`. For multi-seed Option A/B/C runs on the packaged v0 file (32 rotations), use `jobs/sweep_options_v0.sh` + `scripts/17_make_options_table.py` (or `colab/ylm_train.ipynb` with `YLM_MODE=options`); for multi-seed 3%/10%/30% data curves, use `jobs/sweep_fractions.sh` + `scripts/08_analyze.py` (or `YLM_MODE=fractions`). Rebuilding from `qm9.zip` via `scripts/01`–`02` produces a different question file and must not be compared directly to the v0 table above.

## Limitations / status

- **v0 labels and element coverage.** Labels in `TensorQA-v0` are GFN2-xTB (semi-empirical), not DFT, on `19,843` QM9 molecules containing `H, C, N, O, F` (`trained_elements = [1, 6, 7, 8, 9]`) only. The unpacked `v0.1.0` archive (`scripts/06b_unpack_release.py`) includes molecular `dipole` for all `19,843` molecules, per-atom `forces` **only** on asked target atoms (`57,211` of `356,749` atoms = `16.0%`; remaining forces are `NaN`), and `NaN` for `energy` across all `19,843` molecules ([`DATA_CARD.md`](DATA_CARD.md)). `YLMProbe` warns and sets `"degraded": true` on any element outside `[1, 6, 7, 8, 9]` (such as `Li`, `S`, `P`, `Cl`; pass `--strict-elements` to exit non-zero).
- **What drives language-geometry interface generalization.** On rigid v0 templates, a regex + equivariant force head matches or beats YLM (force MAE `0.0057` vs `0.0064`, [`results_baselines.md`](results_baselines.md)). On the `48` frozen held-out paraphrase, compositional, and 2–3 atom `N/O/F` element-class net-force templates in [`data/ood_templates_v1.json`](data/ood_templates_v1.json) (`scripts/64_interface_generalization_study.py`, `3 data seeds × 3 model seeds`; `group_ood` has `147` two-atom and `9` three-atom sums per seed because unasked carbon forces are `NaN`, recorded in `group_stats`), the unaugmented v0 regex (`rule_exec`) gets `0.0000` cosine simply because it lacks the held-out synonym words and has no `group` clause — adding those rules (`rule_exec+syn`) reaches `0.8825` / `0.8522` / `0.8413` cosine. Across learned interfaces, matching training losses shows that **auxiliary pointer CE + per-atom force MSE** drives generalization across both interfaces: under `--supervision matched`, continuous dual-pointer `optBC_cont` matches or slightly outperforms neuro-symbolic `GroupProgModel` on every split (`0.8494` / `0.7610` / `0.4178` / `0.8582` vs `0.8360` / `0.6942` / `0.3798` / `0.8569`), while under `--supervision output_only` (final-vector MSE alone) `GroupProgModel` drops to `0.3172` / `0.2805` / `0.0783` / `0.5884` vs `0.5141` / `0.4775` / `0.1817` / `0.7842` for `optBC_cont`.
- **Generative `<vec>` Causal LM (`checkpoints/generative_v0/` & `results/generative_qwen05b_v0/`).** On the 200-item `test` and `test_heldout` subsets, the shipped offline `generative_v0` (`2.76M` character-level GPT-2 trained from scratch on `4,800` questions) emits `<vec>` (`99.5%` / `95.0%`), preserves exact O(3) symmetry (`~2.6e-6` float32 round-off; symmetry check only), and learns molecular dipole vectors well below the zero-vector baseline (`0.2691` vs `1.4428` Debye MAE on `test`, `0.4847` vs `1.4817` Debye MAE on `test_heldout`; `0.9830` / `0.9161` cosine; [`checkpoints/generative_v0/README.md`](checkpoints/generative_v0/README.md)), while **its character-level force head sits at the zero-vector level** (`2.0097` vs `2.0500` eV/A MAE on `test`, `0.2468` cosine; `2.2552` vs `2.1998` eV/A on `test_heldout`, `0.1096` cosine). Fine-tuning pretrained BPE `hf:Qwen/Qwen2.5-0.5B` (`--freeze-lm-below 20`, 3 seeds `0, 1, 2` at the same `4,800`-question budget; [`results/generative_qwen05b_v0/`](results/generative_qwen05b_v0/README.md)) reaches `1.000` / `0.9967` `<vec>` emission, halves held-out dipole MAE (`0.2473 ± 0.0249` Debye, `0.9639 ± 0.0139` cosine), and lifts force cosine to **`0.5176 ± 0.0578`** on `test` and **`0.5255 ± 0.0100`** (`4.8×`) on `test_heldout` (`1.5800 ± 0.0862` vs `2.1021` zero-vector eV/A MAE on `test`, `1.5678 ± 0.1748` vs `2.0697` on `test_heldout`). Dedicated 60-epoch full-dataset (`61,619` questions) direct-readout checkpoints (`ylm_matscibert_s0.pt` at `0.3265` / `0.5366` eV/A MAE, `0.9708` / `0.9085` cosine; `ylm_minilm_s0.pt` at `0.3839` / `0.5895` eV/A MAE, `0.9447` / `0.8918` cosine; [`checkpoints/generative_v0/same_split_comparison.json`](checkpoints/generative_v0/same_split_comparison.json)) still outperform `4,800`-sample generative `<vec>` models by `3×`–`5×` on per-atom force MAE.
- **Unpaired coordinates-as-text baselines.** Single-seed `Qwen2.5-0.5B` coordinates-as-text runs (`v1–v3`, including `llm07` differential LR `2e-5` / head `1e-4` in [`results_baselines.md`](results_baselines.md)) stayed at `0.0425` Ha/Bohr force MAE (`~0.00` force cosine, `1.4`–`1.9` rotation error), though they do not rule out much larger fine-tuned text-only LLMs.

## Optional equivariant baselines

Pass `--model equillm` or `--model frame_avg` to `scripts/04_train.py` to run two
additional symmetry-preserving baselines from [`src/baselines.py`](src/baselines.py):
- `equillm`: uses the same `Encoder`, feeds only O(3) invariants and text tokens into a
  Transformer, and scales bypassed `1o` atom vectors afterwards.
- `frame_avg`: projects centered coordinates onto all 8 sign choices of the covariance
  eigenvectors, runs a plain Transformer in each canonical frame, and averages the 3D
  predictions back in the lab frame (exact O(3) equivariance when principal eigenvalues
  are distinct).

## Optional routing report

Add `--routing_audit` to `scripts/04_train.py` to save a `routing` report for
held-out evaluation. It measures invariant and directional score spread, attention
entropy, target attention and rank, and top-k accuracy. It also counts correct,
nearby, and far atom choices. Each force question is counted once, without rotating
the molecule. Nearby means less than 3.4 bohr apart; it does not mean bonded.
The report is off by default.

## Optional multi-layer cross-attention

Pass `--n_cross_layers K` (`K >= 2`) to `scripts/04_train.py`, or `YLM(..., n_cross_layers=K)`,
to stack `K` interactive two-stream blocks from [`docs/notes/03_technical_design.md`](docs/notes/03_technical_design.md). After each
cross-attention step, O(3) invariants of the equivariant side stream `e_t` feed back
into the text stream `h_t` alongside masked token self-attention before the next
`IrrepsToText` query and equivariant residual mix. The default `n_cross_layers=1`
keeps the original architecture and v0 checkpoint format.

## Optional normalized scores

To use normalized scores for Option B, pass `--b_score_mode normalized` to
`scripts/04_train.py`, or set `YLMConfig(b_score_mode="normalized")` for the LM adapter.
This mode normalizes the query and key vectors in each channel before taking their
dot product. It divides the result by the square root of the channel count and
multiplies it by a learned weight passed through `tanh`. The weight starts at zero.
The default is `legacy`, which keeps the original scores and checkpoint format.
The tests do not show whether this improves how text selects atoms.

## Optional channel-wise Option C

Pass `--c_tp_mode channelwise` to `scripts/04_train.py` or `scripts/20_pretrain_lm.py`,
or set `YLMConfig(c_tp_mode="channelwise")`, to replace Option C's fully connected
Clebsch-Gordan self-product with a channel-wise (`uvu`) tensor product followed by an
`o3.Linear` channel mix. This preserves all compatible angular paths (including
`1o x 1o -> 2e` and `1o x 1o -> 1e`) and exact O(3) equivariance while cutting the
per-token CG weight count from cubic to quadratic in channel multiplicity (reducing
default Option C parameters from ~13.1M to ~0.94M in `results/scaling/results.json`, and lowering `SliceBackward0`
memory traffic). The default remains `fully_connected` for checkpoint compatibility.

## Optional invariant targets

QM9 LM pretraining accepts `--target_mode invariant` in `scripts/20_pretrain_lm.py`.
This mode predicts energy and dipole magnitude, without the x, y, and z dipole
components. Use the same mode for all runs you compare: it changes the prediction
task and the tokens used in training. The default is `cartesian`. The mode is
saved in the run config and must match when you resume. Older configs use
`cartesian`.

## Optional `<vec>` equivariant readout for `YLMCausalLM`

Set `YLMConfig(mode="xattnA"|"xattnB"|"xattnC", vec_readout=True, vec_token_id=tok.vec_id)`
to attach an O(3)-equivariant `1x1o` vector head to the adapter's equivariant side
stream `e_t`, gated by final-layer invariant LM states. Text `logits` remain strictly
O(3)-invariant while `out["vec"]` at `<vec>` positions rotates and reflects exactly
with the input geometry. Passing `vec_targets` adds vector MSE (`vec_loss_weight`) to
the causal LM token loss, and `decode_with_vectors` emits both decoded text and 3D
vectors at generated `<vec>` tokens. Defaults keep `vec_readout=False`.

## Geometry control runs

Downstream evaluation accepts `--geometry_control zero` or `donor`. The default,
`original`, leaves coordinates unchanged. These options change only test
coordinates; training and validation stay the same. Donor coordinates come from
training rows with matching elements and atom roles in each species. All other
row data stays the same. `results.json` records how many rows changed and how many
had no matching donor. SMILES-only runs stay the same. Zero coordinates differ
from the training data, and some rows may have no donor. These checks show how
results depend on coordinates, but do not prove cause and effect.

## Optional group exposure guard

Use `--group_exposure_guard` in post-training and downstream evaluation to
record training groups and check for overlap with validation and test groups.
It is off by default. CALiSol uses formulation groups. RedDB uses canonical
reactants and scaffolds, including the empty scaffold for molecules without rings.
Saved groups are combined across SFT and DPO stages. The guard rejects tasks
whose earlier training groups are unknown; it cannot recover groups from row IDs.

## Optional joint training

Use `--multitarget` in downstream evaluation to train RedDB/MP targets together
with one language model and output head per task and seed. Missing labels do not
affect training. Each target is scaled using its training labels, and the loss
is the average of the targets' mean squared errors. Validation picks the best
model and head to restore. Results under `finetune_joint` include test rows and
metrics for each target. By default, targets are still trained separately.
Training targets together can hurt some targets' results.

## Optional composition baseline

Add `--mp_composition_baseline` to downstream evaluation to enable this baseline
(off by default). It uses the fraction of each of the 118 elements in the full
charged structure and a separate column for each working ion, including unknown
ions. Fractions are computed before cutting the crystal to a cluster. Reordering
sites or repeating the cell does not change them. Ridge regression fits scaling
on training rows and chooses its penalty on validation rows. Results appear as
`composition/ridge`. Inputs exclude atom positions and electrochemical targets.

## Optional tensor readout

`YLM(..., tensor_readout=True)` adds a `0e+2e` head and returns one symmetric
3x3 matrix. The default model still returns one vector, and the v0 checkpoints
still load. Quadrupole matrices from `scripts/12_make_quadrupole.py` can be
trained with `scripts/16_train_quad.py` using a rotation-invariant Frobenius
loss and RMS error over all nine `3x3` entries (`||pred - target||_F / 3`).
That script stays unused unless you run it.

## Optional periodic crystal graph and packaging

`Encoder.forward` and `YLMCausalLM` accept optional periodic lattice vectors
`cell` (`(B, 3, 3)` rows in bohr) and `pbc` (`(B, 3)` boolean mask) to construct
minimum-image / multi-image neighbor graphs across periodic boundaries, including
periodic self-images (`i == j` at non-zero lattice shifts) in small unit cells.
When `cell` is omitted, the molecular pair graph is unchanged. For Materials
Project insertion electrodes in `scripts/22_downstream_eval.py`, pass
`--mp_geom_mode pbc` to encode unit cells with 3D periodic boundary conditions
instead of cutting a finite 6 Å cluster (`--mp_geom_mode cluster`, default). The
repository can also be installed as an editable Python package with
`pip install -e .`.

## Command-line tools and browser Studio (`ylm`)

Install the repo in editable mode (`pip install -e .`) to get the `ylm` command,
the `src.toolkit` Python helpers, 3D HTML reports, and the local browser Studio
(`ylm serve`). Design notes and paper tables are in
[`specs/001-ylm-probe-toolkit/`](specs/001-ylm-probe-toolkit/spec.md).

```bash
# Ask a question on a molecule (pass --allow-download on first run if MatSciBERT is not cached locally)
ylm ask examples/water.xyz "What is the force vector on the oxygen atom?" --allow-download --verify-o3 --html water_probe.html

# Topic tools: battery solvation shells (emits degraded=true warning for untrained Li on QM9 v0 unless --mace is used), reactive MD, and drug pockets
ylm solvation examples/li_ec_shell.xyz --allow-download --verify-o3 --html solvation.html
ylm scan-traj examples/proton_transfer_traj.extxyz --allow-download --verify-o3 --html md_traj.html
ylm drug examples/indole_pocket.xyz --allow-download --verify-o3 --html drug_lead_opt.html

# Fine-tune a small language model with <vec> 3D vector output
ylm posttrain --input examples/proton_transfer_traj.extxyz --out runs/demo_lm --steps 20 --dpo-steps 4 --freeze-lm

# Check all 8 physics rules (64-bit) or open the 5-tab browser Studio
ylm audit-physics r_fec_chiral --precision float64 --rotations 8
ylm serve --port 8765
ylm export-hf --labels data/qm9_xtb.pkl --v0 data/tensorqa_v0.json --out dist/hf_tensorqa --anonymized
```

## Optional MACE / NequIP backbones, MD monitor, and Ouroboros bridge

- **MACE and NequIP / Allegro backbones**: `src/mace_backbone.py` (`MACEEncoder`) and `src/nequip_backbone.py` (`NequIPEncoder`) plug pretrained MACE-MP-0, MACE-OFF23, or TorchScript NequIP/Allegro `.pth` models into `YLM` (`--mace` / `--nequip`), keeping exact 3D forces (`F = -dE/dx`) and crystal repeat boxes.
- **Live MD reaction monitor**: `src/toolkit/mlip_md.py` (`ylm run-md`) and `src/toolkit/md_hooks.py` (`OpenMMReactionReporter`, `LAMMPSReactionHook`) watch simulations step by step and log when bonds form, break, or transfer a proton (`H+`), saving SVG timelines and 3D HTML animations (`python scripts/33_demo_live_md_hooks.py`).
- **Ouroboros 2D-to-3D stereo bridge**: `src/toolkit/ouroboros_bridge.py` (`ylm from-ouroboros`, `python scripts/34_ouroboros_to_ylm.py`) reads 2D drawings, stereo SMILES (`@/@@`, `/\`), `predictions.csv`, or `.extxyz` files from `yaniguan/ouroboros-ocsr` and checks 3D left/right handedness (`R`/`S`) and `cis`/`trans` double bonds. `src/toolkit/ouroboros_context.py` reads the ouroboros `molecule_context/v1` JSONL: `status=ok` rows give a SMILES, `status=review` rows give "ask a human", and a `gold` field or unknown key is an error.

## Multi-task 3D model (`YLMUniverseModel`) and Uni-Mol comparison

`src/universe_fm.py` (`YLMUniverseModel`) predicts four types of outputs from one shared model:
plain numbers (energy, gap), left/right handedness (`out["chiral"]`, which flips sign in a mirror and equals `0` on flat molecules), 3D arrows (dipole and atom forces), and symmetric 3x3 matrices (polarizability, quadrupole, stress). `src/fm_baselines.py` compares it against `UniMolStyle3DBaseline`, `UniMolSignedVolumeBaseline` (distance Transformer plus a 4-atom signed-volume `0o` feature), `GraphMVP3DInfoMaxBaseline`, and `EquiLLMMultiTaskBaseline`.

In the 3-seed size-matched CPU smoke runs ([`results/cpu_smoke_nov12/`](results/cpu_smoke_nov12/README.md), ~638k–665k parameters per model, seeds `42, 43, 44`):

- **Scalar energy (`0e` MAE)**: `YLMUniverseModel` does **not** beat dedicated invariant baselines on energy. On the chiral multi-task benchmark it gets `0.0981 ± 0.0095` MAE, losing to size-matched `EquiLLM` (`0.0868 ± 0.0202`) and `GraphMVP` (`0.0906 ± 0.0085`); on the unmatched single-seed run of script 32 it also lost (`0.1754` vs `0.1678` for `GraphMVP`), while overlapping at `0.1506 ± 0.0096` vs `0.1653 ± 0.0038` (`EquiLLM`) when size-matched.
- **3D vectors (`1o`) and symmetric 3x3 tensors (`0e+2e`)**: `0e`-only models (`GraphMVP`, `Uni-Mol`) cannot rotate 3D vectors (`O(3)` equivariance error `~1.3`). Against size-matched `EquiLLM`, `YLMUniverseModel` improves vector cosine (`+0.5662 ± 0.0377` vs `+0.4459 ± 0.0399`), force cosine (`+0.4634 ± 0.0490` vs `+0.2288 ± 0.0541`), and 3x3 tensor cosine (`+0.9939 ± 0.0019` vs `+0.9457 ± 0.0119`).
- **Left/right handedness (`0o`)**: `0e`-only models (`GraphMVP`, `Uni-Mol`, `EquiLLM`) assign identical features to mirror images and are marked `cannot represent` rather than scored. Adding a signed-volume feature (`UniMolSignedVolumeBaseline`) lets the distance model tell left from right (`64.9 ± 26.1%` on seen scaffolds, `70.1 ± 21.3%` on two unseen scaffolds), while `YLMUniverseModel` reaches `100.0 ± 0.0%` on seen scaffolds and `52.1 ± 26.2%` on the two unseen scaffolds in this tiny run.

```bash
python scripts/31_prepare_universe_data.py --smoke --out data/universe_smoke
python scripts/30_train_universe_fm.py --name universe_smoke --data_dir data/universe_smoke --tiny --epochs 20 --device cpu
python scripts/32_benchmark_vs_unimol.py --data_dir data/universe_smoke --tiny --epochs 20 --seeds 42 43 44 --match_params --device cpu
python scripts/35_build_and_eval_chiral_benchmark.py --tiny --epochs 24 --seeds 42 43 44 --match_params --out_dir runs/chiral_universe_benchmark
```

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
