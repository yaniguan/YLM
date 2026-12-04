# Bug classes and the property tests that guard them

This file lists the bugs we fixed in the past (from git history, merged PRs and closed
issues) and says which randomized rule in `tests/test_property_invariants.py` keeps each one
from coming back. Some fixes were docs, CI, UI or notebook-only; they are listed but do not
have a property test, with the reason.

Run the tests:

```bash
pytest -q tests/test_property_invariants.py                     # default: 50 cases per rule
STRESS_EXAMPLES=200 pytest -q tests/test_property_invariants.py # longer local run
STRESS_SEED=123 pytest -q tests/test_property_invariants.py     # other random seed
```

Each failure message names the rule, the case index and the seed, so it can be replayed.

## Code bugs with a property test

| Source | Bug class | Rule that must always hold | Test |
|---|---|---|---|
| PR #20 follow-up (`scripts/16_train_quad.py`) | molecules with no question split used for training or test | each row is in one split or dropped; split S only if the molecule has question split S | `test_quadrupole_splits_never_leak_unsplit_molecules` |
| #121 / PR #123, #131 | untrained element rows (Li, S, P, Cl) used silently or empty in-bounds `trained_elements` falling back to row 1 | untrained Z warns by name; in-table Z never changes; out-of-table Z maps only to a trained row; empty in-bounds `trained_elements` raises; strict mode raises | `test_untrained_elements_warn_and_never_map_into_untrained_rows` |
| #118 / PR #123 | CLI probe silently swaps in hash text states | offline load raises naming the repo and `--allow-text-fallback`; hash states deterministic and unit-norm | `test_text_encoder_never_silently_falls_back_to_hash_states` |
| #70, PR #126 | packing drops, duplicates or overfills sequences | every non-empty sequence placed once; no row over capacity; too-long sequences raise | `test_bin_packers_keep_every_sequence_once_and_respect_capacity` |
| #70, PR #126 | packing mixes tokens across samples or keeps running positions | rows rebuild every sequence; positions restart per segment; mask is block-causal | `test_packed_rows_rebuild_every_sequence_exactly` |
| #70, PR #126, PR #111 | packed SFT loss drifts from padded loss | packed and padded losses agree within 1e-5; one sample never changes another; empty masks finite | `test_packed_loss_equals_padded_loss_and_isolates_samples` |
| #44 / PR #52 | quadrupole loss depends on orientation | loss and error unchanged under any O(3) R; bad matrices rejected | `test_quadrupole_loss_and_error_are_o3_invariant` |
| #120 / PR #123 | zero-vector baseline missing or made-up cosine | baseline MAE exact; cosine is None/'undefined'; bad shapes raise | `test_zero_vector_baseline_metrics_are_exact` |
| #43 / PR #51, PR #111 | attention supervision NaN on padding or empty batches | loss finite and >= -log(1 + eps); padding changes nothing; zero with no force rows | `test_attention_supervision_loss_is_finite_and_ignores_padding` |
| PR #14 | held-out groups overlapping trained groups | guard raises if and only if a val/test row shares a trained group | `test_group_exposure_guard_flags_exactly_the_overlaps` |
| PR #1, commit f70c173, PR #108 | parity errors in irreps-to-text attention; NaN for empty molecules | output rotates with D(R), attention invariant, padding safe, empty row exactly zero | `test_irreps_to_text_is_o3_equivariant_and_padding_safe` |

## Fixes without a property test (and why)

| Source | What was fixed | Why no property test |
|---|---|---|
| PR #47, #39 | NequIP O(3) test precision under torch 2.15 / e3nn 0.6 | already a test fix |
| PR #61, #55 | Colab notebooks cloning deleted branches | notebook config, not a code rule |
| PR #105 | pipeline loss-scale fix, T5 signed axis projection | training pipeline config |
| PR #114, commit f8287d9 | `ROOT` not defined in pretrain script; README numbers | script and docs |
| PR #122 (#115, #116, #117) | interface study supervision, OOD wording, wrong issue links | study design and docs |
| PR #123 (#119) | document NaN forces in the v0 release | docs |
| PR #4 | notebook ValueError, Colab hangs | notebook only |
| commit e5109b8 | cached parser output, eval device bug | needs real data files and a GPU device |
| PR #108 (other parts), PR #110 / #111 | script hardening, anonymizer | scripts, not pure functions |

## Findings from the fuzzer

- No new code bug was found at 50 or 200 cases per rule.
- `attention_supervision_loss` can return about -1e-8 (not 0) when the attention on the
  force atoms is 1, because it computes `-log(p + eps)`. This is expected and harmless; the
  test uses the exact floor `-log(p + eps)` -> `-log(1 + eps)`.
- Empty or all-out-of-bounds `trained_elements` in `src/toolkit/probe.py` previously fell back to
  row 1 (H); `_check_and_prepare_elements` now raises `ValueError` (#131) and is checked in
  `test_untrained_elements_warn_and_never_map_into_untrained_rows`.
