# Geo2Seq-Style Invariant Serialization: Canonical Frame Check (issue #137)

CPU-only check of the canonical local frame in [`src/geo2seq.py`](../../src/geo2seq.py), produced by

```bash
python scripts/72_geo2seq_text_baseline.py --frame-check
```

The output is [`frame_check.json`](frame_check.json). It covers 30 RDKit-embedded small organic molecules
and 255 (molecule, queried atom) pairs, with 1000 Haar-random transforms per pair (every second one
is multiplied by -1 to make it an improper reflection). Serialization uses 2 decimals.

| Quantity | Value |
|---|---:|
| Degenerate frame rate (linear molecules: `C#C`, `C#N`, `N#CC#N`) | `0.0431` |
| Planar (no off-plane atom; e3 sign by convention) rate | `0.1961` |
| Non-degenerate, non-planar pairs | `205` |
| Max frame equivariance error (non-planar) | `3.25e-15` |
| Max local-coordinate error, Bohr (non-planar) | `1.31e-14` |
| Max relative error of the rotated-back vector (non-planar) | `2.93e-15` |
| Mean exact serialized-string match across transforms (non-planar) | `1.0` |
| Max relative vector error, planar pairs (rotations / reflections) | `9.25e-16` / `9.74e-16` |
| Max serialize -> parse round-trip error, Bohr (2-decimal quantization) | `0.0331` |

The fine-tuning arm (Qwen2.5-0.5B, 12,000 training questions, 200 `test` + 200 `test_heldout` IDs from
`checkpoints/generative_v0/eval_ids.json`) has not been run yet. It needs `data/qm9_xtb.pkl`,
`data/tensorqa_v0.json` and a GPU node:

```bash
python scripts/72_geo2seq_text_baseline.py --lm hf:Qwen/Qwen2.5-0.5B --seed 0
```
