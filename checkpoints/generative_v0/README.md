# Generative `<vec>` Checkpoint (`checkpoints/generative_v0`)

Compact offline-loadable `YLMCausalLM` (`mode="xattnA"`, `vec_readout=True`, `CharTokenizer`, `2.76M` total parameters) trained by [`scripts/65_train_generative_ylm.py`](../../scripts/65_train_generative_ylm.py) on the official `TensorQA-v0.1.0` QM9 GFN2-xTB splits (`4,800` train examples, frozen 60-epoch QM9 equivariant `Encoder`).

## Same-Test-Set Comparison (`results.json` & `same_split_comparison.json`)

All rows below are evaluated on the **exact same 200 `test` (`100` dipole + `100` force) and 200 `test_heldout` (`100` dipole + `100` force) question IDs** pinned in [`eval_ids.json`](eval_ids.json) (`python scripts/09_eval_checkpoint.py --ckpt <ckpt> --eval-ids checkpoints/generative_v0/eval_ids.json --eval_rotations 1`):

| Model | Train budget | Split (`n=200`) | `<vec>` emission | Dipole cosine | Dipole MAE (Debye) | Force cosine | Force MAE (eV/A) | O(3) / rot err |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `generative_v0` (`CharTokenizer` GPT-2 + `<vec>`) | `4,800` (16 ep) | `test` | `0.995` | `0.9830` | `0.2691` | `0.2468` | `2.0097` | `2.64e-6` |
| `ylm_minilm_s0.pt` (frozen `MiniLM-L6-v2`) | `61,619` (60 ep) | `test` | n/a (direct head) | `0.9828` | `0.2195` | `0.9447` | `0.3839` | `1.78e-6`–`2.98e-6` |
| `ylm_matscibert_s0.pt` (frozen `MatSciBERT`) | `61,619` (60 ep) | `test` | n/a (direct head) | **0.9840** | **0.2322** | **0.9708** | **0.3265** | `2.04e-6`–`2.72e-6` |
| `generative_v0` (`CharTokenizer` GPT-2 + `<vec>`) | `4,800` (16 ep) | `test_heldout` | `0.950` | **0.9161** | **0.4847** | `0.1096` | `2.2552` | `2.50e-6` |
| `ylm_minilm_s0.pt` (frozen `MiniLM-L6-v2`) | `61,619` (60 ep) | `test_heldout` | n/a (direct head) | `0.8338` | `0.6480` | `0.8918` | `0.5895` | `2.29e-6`–`3.25e-6` |
| `ylm_matscibert_s0.pt` (frozen `MatSciBERT`) | `61,619` (60 ep) | `test_heldout` | n/a (direct head) | `0.8678` | `0.6025` | **0.9085** | **0.5366** | `2.51e-6`–`2.85e-6` |

### Scope & Honest Takeaway
- **What works well**: Autoregressive text decoding with `<vec>` emission (`99.5%` on `test`, `95.0%` on unseen `test_heldout` templates), molecular dipole vector readout (`0.9830` / `0.9161` cosine on the 200-item splits, matching or exceeding the direct-readout checkpoints on dipole direction), and exact O(3) rotation + reflection equivariance (`~2.6e-6` float32 round-off) with zero external tokenizer or Hugging Face downloads.
- **Current bottleneck**: Because the text decoder here is a `2.47M`-parameter character-level GPT-2 trained from scratch (`CharTokenizer`) on `4,800` examples, single-atom force disambiguation over ~80-character connectivity clauses reaches `0.2468` cosine on `test` and `0.1096` on `test_heldout`, versus `0.9708` / `0.9085` (`ylm_matscibert_s0.pt`) and `0.9447` / `0.8918` (`ylm_minilm_s0.pt`) when scored on the **exact same 200-item `test` and `test_heldout` question IDs** ([`same_split_comparison.json`](same_split_comparison.json); note those v0 checkpoints also trained on all `61,619` v0 train questions for 60 epochs). Multi-GPU fine-tuning of a pretrained BPE causal LM (`hf:Qwen/Qwen2.5-0.5B`) with `vec_readout=True` is not scheduled.

## Usage

```python
from src.toolkit.ingest import StructureFrame
from src.toolkit.probe import YLMProbe

probe = YLMProbe.from_checkpoint("checkpoints/generative_v0", device="cpu")
water = StructureFrame(Z=[8, 1, 1], pos_bohr=[[0.0, 0.0, 0.0], [1.81, 0.0, 0.0], [-0.45, 1.75, 0.0]], label="water")
out = probe.ask(water, "What is the dipole moment of the molecule?", verify_o3=True)
print(out.answer, out.vectors[0].vector_physical, out.o3_check.passed)
```
