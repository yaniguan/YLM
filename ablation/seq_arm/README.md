# DNA/RNA Sequence Arm (`ablation/seq_arm/`)

Tests whether explicit DNA/RNA sequence analysis changes accuracy on sequence-dependent wet-lab protocol tasks (`tm_anneal`, `restriction`, `pam`, `ext_gc`, `rna_struct`).

## Dataset splits (`data/`)

- **`data/items_seq.jsonl`** (`180` items = `60` scenarios × `3` items: valid twin, seeded-error broken twin, and 4-way MCQ; `120` train / `60` held-out scenario test). Ground-truth labels are verified with `primer3`, `Biopython` (`Bio.Restriction`, `MeltingTemp`), and `ViennaRNA` (`RNA.fold`).
- **`data/items_matched_text.jsonl`** (`180` items): identical scenarios and answers, with raw nucleotide strings replaced by stated physical values (`Tm`, cut count, PAM status, amplicon length/GC%, or 37 °C MFE).

## Measured CPU results (`results/summary.json`)

Held-out test split (`n = 60`, zero scenario overlap with train; random-guess baseline = `0.417`):

| Arm | Test accuracy | Notes |
|---|---|---|
| `text_only` (sequence masked, 3 seeds) | `0.494 ± 0.008` | Prompt words without sequence tools stay near chance |
| `kmer_4` (raw 4-mer + GC/length probe, 3 seeds) | `0.511 ± 0.016` | Picks up GC/Tm trend, misses exact PAM/cut/amplicon boundaries |
| `shuffled_seq` control (base-shuffled, 3 seeds) | `0.511 ± 0.016` | Destroys motif order (`GAATTC`, `NGG`, hairpins) while keeping GC% |
| `text + seqtools facts` (`seqtools.facts_block`) | `1.000` | Exact `primer3` / `Bio.Restriction` / `ViennaRNA` tool facts resolve all 5 families |
| `matched_text` split (key values stated in words) | `1.000` | Positive control confirming errors come from missing sequence facts |
| `text + frozen DNA encoder -> 0.5B LM` | `not run` | Requires external Hugging Face DNA + Qwen2.5-0.5B weights |

## Padding vs bucketing vs packing waste (`results/padding_stats.md`)

Under `mixed_bpe_plus_1nt` tokenization (`83`–`766` tokens/item):
- Global max-length padding wastes **68.8%** of allocated tokens.
- Dynamic random micro-batch padding (`bs=16`) wastes **67.0%**.
- Length-bucketed batching (`bs=16`) cuts waste to **10.4%**.
- First-fit-decreasing sequence packing (`cap=1024`) cuts waste to **4.6%** (`44` packed bins).

## Real GPU training study (`lab/protocol_packing_study.py`, 3 seeds)

Beyond static token-waste counts, [`lab/protocol_packing_study.py`](https://github.com/yaniguan/YLM/blob/archive/pre-slim-2026-12/lab/protocol_packing_study.py) trains `Qwen/Qwen3-0.6B` (`BF16`, LoRA `r=16`, `max_seq_len=1024`, `pack_seq_len=2048`) across `3` seeds (`[0, 1, 2]`) on one GPU (`NVIDIA A100-SXM4-40GB`, `PyTorch 2.11.0+cu128`) over scenario-disjoint `train / val / test` splits (`30` train / `10` val / `20` held-out test scenarios; `0` scenario overlap; full multi-suite tables in [`lab/results/protocol_packing_vs_padding.md`](https://github.com/yaniguan/YLM/blob/archive/pre-slim-2026-12/lab/results/protocol_packing_vs_padding.md)):

| Batching / Packing Arm (`Qwen3-0.6B`, 5 epochs, `A100-40GB`) | Pad waste `%` | Real `tok/s` | Peak VRAM (`GB`) | Useful MFU `%` | Iso-Epoch Test Acc / NLL | Iso-Wall-Clock Epochs | Iso-Wall-Clock Test Acc / NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| `naive_global_pad` (`max_seq_len=1024`) | 83.6% | 2,466 +- 15 | 37.55 +- 0.00 | 2.83% | 56.7 +- 1.4% / 0.052 | 2.14 +- 0.37 | 55.0 +- 1.4% / 0.066 |
| `naive_dynamic_pad` (random micro-batch) | 50.6% | 6,026 +- 136 | 20.01 +- 0.00 | 6.91% | 61.1 +- 2.1% / 0.052 | 5.31 +- 0.90 | 60.6 +- 0.8% / 0.053 |
| `length_bucketed_pad` (length-sorted) | 3.0% | 7,396 +- 23 | 18.58 +- 0.02 | 8.48% | 60.0 +- 1.4% / 0.053 | 6.56 +- 1.26 | 58.9 +- 0.8% / 0.053 |
| `naive_concat_unmasked` (no 4D mask / pos reset) | 0.0% | 9,076 +- 60 | 10.49 +- 0.01 | 10.40% | 61.1 +- 0.8% / 0.057 | 8.06 +- 1.50 | 61.1 +- 1.6% / 0.054 |
| `protocol_pack_tok_norm` (`OBFD` + 4D mask + Liger) | **0.0%** | **7,332 +- 191** | **6.81 +- 0.00** | **8.40%** | **61.7 +- 2.4%** / 0.053 | 6.54 +- 1.12 | **61.1 +- 0.8%** / **0.052** |
| `protocol_pack_seq_norm` (`OBFD` + per-protocol CE) | **0.0%** | 5,856 +- 985 | **6.81 +- 0.00** | 6.71% | 60.6 +- 2.1% / 0.055 | 5.00 +- 0.00 | 60.6 +- 2.1% / 0.055 |

Key findings on `seq_arm` (and pooled multi-suite curriculum on `NVIDIA L40S` with `Qwen3-0.6B` and `Qwen3-1.7B`):
- **5.5x lower peak VRAM & 3.0x higher real `tok/s`**: `protocol_pack_tok_norm` and `protocol_pack_seq_norm` eliminate the `83.6%` BPE padding waste of `naive_global_pad`, cutting peak GPU memory from `37.55 GB` to **`6.81 GB`** (`-81.9%`) and lifting `real tok/s` from `2,466` to `7,332`. Under **Iso-Wall-Clock GPU Time**, `naive_global_pad` finishes only `2.14` epochs (`55.0%` acc, `0.066` NLL, `pam` dropping `100.0% -> 66.7%`).
- **Cross-protocol leakage penalty**: `naive_concat_unmasked` degrades Iso-Epoch `seq_arm` test NLL (`0.053 -> 0.057`), and on the heterogeneous `Qwen3-1.7B` pooled curriculum (`NVIDIA L40S`) drops `seq_arm` held-out accuracy by **`-8.9 pp`** (`56.1% -> 47.2%`, with `pam` collapsing `77.8% -> 52.8%`).

See [`LITERATURE.md`](LITERATURE.md) for audited DNA/RNA foundation model sizes and licenses, [`results/padding_stats.md`](results/padding_stats.md) for both `1nt` and `6-mer` static tables, and [`lab/results/protocol_packing_vs_padding.md`](https://github.com/yaniguan/YLM/blob/archive/pre-slim-2026-12/lab/results/protocol_packing_vs_padding.md) for all 5 family breakdowns across `Qwen3-0.6B` and `Qwen3-1.7B`.
