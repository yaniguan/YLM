"""Sequence packing with per-segment position_ids and block-diagonal causal masks for SFT, DPO, and GRPO.

Prevents any cross-sample attention leakage when multiple variable-length examples are concatenated
into a single row:
  1. `position_ids` restart at `0` for every packed segment.
  2. `attention_mask_4d` `(B, 1, T, T)` allows token `q` to attend to token `k` if and only if
     `segment_ids[q] == segment_ids[k] >= 0` and `k <= q` (with diagonal `0.0` on tail padding so
     softmax never encounters an all-`-inf` row).
  3. `labels` at the first position of every segment is forced to `-100` (and shifted `completion_mask`
     zeros out the last token of every segment) so the final token of sample `i` never predicts the
     first token of sample `i + 1`.

Also provides the 6 comparative batching/packing arms for protocol training studies:
  - `naive_global_pad`: fixed right-padding to `max_seq_len` (e.g. `1024`)
  - `naive_dynamic_pad`: random micro-batch dynamic right-padding
  - `length_bucketed_pad`: length-sorted micro-batch right-padding
  - `naive_concat_unmasked`: whole-protocol concatenation into `pack_seq_len` WITHOUT block-diagonal
    mask or `position_ids` reset (measures cross-protocol attention + RoPE drift degradation)
  - `protocol_pack_tok_norm`: OBFD/FFD whole-protocol packing + `position_ids` reset + 4D block-diagonal
    mask + Liger fused kernels, token-mean CE
  - `protocol_pack_seq_norm`: OBFD/FFD whole-protocol packing + `position_ids` reset + 4D block-diagonal
    mask + Liger fused kernels, per-protocol equal-weight CE
"""
from __future__ import annotations

import math
import random
from typing import Optional, Sequence

import torch
import torch.nn.functional as F

PACKING_ARMS = (
    "naive_global_pad",
    "naive_dynamic_pad",
    "length_bucketed_pad",
    "naive_concat_unmasked",
    "protocol_pack_tok_norm",
    "protocol_pack_seq_norm",
)


def first_fit_decreasing_bins(lengths: Sequence[int], max_tokens: int) -> list[list[int]]:
    """Pack sequence indices into rows of total length `<= max_tokens` using first-fit decreasing."""
    if max_tokens < 1:
        raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
    bins: list[list[int]] = []
    remaining: list[int] = []
    for idx in sorted(range(len(lengths)), key=lambda i: (-int(lengths[i]), i)):
        length = int(lengths[idx])
        if length < 1:
            continue
        if length > max_tokens:
            raise ValueError(f"Sequence {idx} has length {length} > max_tokens={max_tokens}")
        placed = False
        for row_idx, free in enumerate(remaining):
            if length <= free:
                bins[row_idx].append(idx)
                remaining[row_idx] -= length
                placed = True
                break
        if not placed:
            bins.append([idx])
            remaining.append(max_tokens - length)
    return bins


def optimized_best_fit_decreasing_bins(lengths: Sequence[int], max_tokens: int) -> list[list[int]]:
    """Pack sequence indices into rows `<= max_tokens` using Best-Fit Decreasing (OBFD).

    Places each item (sorted descending by length) into the open bin with the tightest remaining
    capacity `free >= length`, minimizing residual tail padding on skewed protocol distributions.
    """
    if max_tokens < 1:
        raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
    bins: list[list[int]] = []
    remaining: list[int] = []
    for idx in sorted(range(len(lengths)), key=lambda i: (-int(lengths[i]), i)):
        length = int(lengths[idx])
        if length < 1:
            continue
        if length > max_tokens:
            raise ValueError(f"Sequence {idx} has length {length} > max_tokens={max_tokens}")
        best_row = -1
        best_free = max_tokens + 1
        for row_idx, free in enumerate(remaining):
            if length <= free < best_free:
                best_row = row_idx
                best_free = free
                if free == length:
                    break
        if best_row >= 0:
            bins[best_row].append(idx)
            remaining[best_row] -= length
        else:
            bins.append([idx])
            remaining.append(max_tokens - length)
    return bins


def sequential_concat_bins(lengths: Sequence[int], max_tokens: int) -> list[list[int]]:
    """Pack whole sequence indices sequentially in arrival order into rows `<= max_tokens`."""
    if max_tokens < 1:
        raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
    bins: list[list[int]] = []
    cur: list[int] = []
    used = 0
    for idx, raw_len in enumerate(lengths):
        length = int(raw_len)
        if length < 1:
            continue
        if length > max_tokens:
            raise ValueError(f"Sequence {idx} has length {length} > max_tokens={max_tokens}")
        if cur and used + length > max_tokens:
            bins.append(cur)
            cur = [idx]
            used = length
        else:
            cur.append(idx)
            used += length
    if cur:
        bins.append(cur)
    return bins


def build_block_causal_mask(
    segment_ids: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build additive 4D block-diagonal causal attention mask `(B, 1, T, T)` from `segment_ids (B, T)`.

    Tokens with `segment_ids >= 0` attend causally within the same segment (`0.0`), and cannot attend
    across segments or into padding (`finfo(dtype).min`). Padding queries (`segment_ids < 0`) attend
    only to themselves on the diagonal so softmax never produces `NaN` on padded positions.
    """
    if segment_ids.ndim != 2:
        raise ValueError(f"segment_ids must have shape (B, T), got {tuple(segment_ids.shape)}")
    bsz, seq_len = segment_ids.shape
    dev = segment_ids.device
    causal = torch.ones((seq_len, seq_len), dtype=torch.bool, device=dev).tril()
    same_seg = (segment_ids[:, :, None] == segment_ids[:, None, :]) & (segment_ids[:, :, None] >= 0)
    allow = same_seg & causal[None, :, :]
    diag = torch.eye(seq_len, dtype=torch.bool, device=dev)[None, :, :]
    pad_q = (segment_ids < 0)[:, :, None]
    allow = allow | (pad_q & diag)
    mask_val = torch.finfo(dtype).min
    mask = torch.zeros((bsz, 1, seq_len, seq_len), dtype=dtype, device=dev)
    return mask.masked_fill(~allow[:, None, :, :], mask_val)


def build_unmasked_causal_mask(
    valid_mask: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build standard 4D causal mask `(B, 1, T, T)` WITHOUT segment-boundary isolation.

    Any active token `q` (`valid_mask[b, q] == True`) attends causally to ALL active keys `k <= q`
    in the concatenated row (allowing cross-protocol attention leakage in `naive_concat_unmasked`),
    while padding queries attend only to their own diagonal so softmax remains finite.
    """
    if valid_mask.ndim != 2:
        raise ValueError(f"valid_mask must have shape (B, T), got {tuple(valid_mask.shape)}")
    bsz, seq_len = valid_mask.shape
    dev = valid_mask.device
    v = valid_mask.to(torch.bool)
    causal = torch.ones((seq_len, seq_len), dtype=torch.bool, device=dev).tril()
    allow = (v[:, :, None] & v[:, None, :]) & causal[None, :, :]
    diag = torch.eye(seq_len, dtype=torch.bool, device=dev)[None, :, :]
    allow = allow | ((~v)[:, :, None] & diag)
    mask_val = torch.finfo(dtype).min
    mask = torch.zeros((bsz, 1, seq_len, seq_len), dtype=dtype, device=dev)
    return mask.masked_fill(~allow[:, None, :, :], mask_val)


def _normalize_seq_items(sequences: Sequence[dict], max_tokens: int) -> list[tuple[int, list[int], list[int], list[float]]]:
    if not sequences:
        raise ValueError("At least one sequence is required")
    norm_items = []
    for idx, item in enumerate(sequences):
        ids = [int(t) for t in item["input_ids"]]
        if len(ids) < 2:
            raise ValueError(f"Sequence {idx} must have at least 2 tokens, got {len(ids)}")
        if len(ids) > max_tokens:
            ids = ids[-max_tokens:]
        if "completion_mask" in item and item["completion_mask"] is not None:
            cm = [float(x) for x in item["completion_mask"]][-len(ids) :]
        elif "labels" in item and item["labels"] is not None:
            raw_lab = [int(x) for x in item["labels"]][-len(ids) :]
            cm = [1.0 if x != -100 else 0.0 for x in raw_lab]
        else:
            cm = [1.0] * len(ids)
        cm[0] = 0.0  # first token in a segment has no in-segment predecessor
        if "labels" in item and item["labels"] is not None:
            lab = [int(x) for x in item["labels"]][-len(ids) :]
            lab[0] = -100
        else:
            lab = [t if m > 0.0 else -100 for t, m in zip(ids, cm)]
        norm_items.append((idx, ids, lab, cm))
    return norm_items


def pack_token_sequences(
    sequences: Sequence[dict],
    *,
    max_tokens: int,
    pad_token_id: int = 0,
    mask_dtype: torch.dtype = torch.float32,
    device: Optional[torch.device | str] = None,
    strategy: str = "ffd",
    reset_position_ids: bool = True,
    block_diagonal_mask: bool = True,
    pad_to_max_tokens: bool = False,
    precomputed_bins: Optional[list[list[int]]] = None,
) -> dict:
    """Pack tokenized SFT/DPO/GRPO items into dense rows.

    Defaults (`strategy="ffd"`, `reset_position_ids=True`, `block_diagonal_mask=True`) enforce
    strict per-protocol boundary isolation (`position_ids` reset at `0` + 4D block-diagonal mask).
    Setting `reset_position_ids=False, block_diagonal_mask=False` implements `naive_concat_unmasked`.
    """
    if not sequences:
        raise ValueError("pack_token_sequences requires at least one sequence")

    norm_items = _normalize_seq_items(sequences, max_tokens=max_tokens)
    lengths = [len(it[1]) for it in norm_items]
    max_single = max(lengths)

    if precomputed_bins is not None:
        bins = precomputed_bins
    elif strategy == "ffd":
        bins = first_fit_decreasing_bins(lengths, max_tokens=max_tokens)
    elif strategy == "obfd":
        bins = optimized_best_fit_decreasing_bins(lengths, max_tokens=max_tokens)
    elif strategy == "sequential":
        bins = sequential_concat_bins(lengths, max_tokens=max_tokens)
    else:
        raise ValueError(f"Unknown packing strategy {strategy!r}; expected 'ffd', 'obfd', or 'sequential'")

    max_row_used = max(sum(lengths[i] for i in row) for row in bins)
    row_width = int(max_tokens) if pad_to_max_tokens else int(max_row_used)
    n_rows = len(bins)

    input_ids = torch.full((n_rows, row_width), int(pad_token_id), dtype=torch.long)
    labels = torch.full((n_rows, row_width), -100, dtype=torch.long)
    comp_mask = torch.zeros((n_rows, row_width), dtype=torch.float32)
    position_ids = torch.zeros((n_rows, row_width), dtype=torch.long)
    segment_ids = torch.full((n_rows, row_width), -1, dtype=torch.long)
    cu_seqlens_list: list[torch.Tensor] = []

    for r_idx, row in enumerate(bins):
        cursor = 0
        cu = [0]
        for local_i in row:
            orig_idx, ids, lab, cm = norm_items[local_i]
            seg_len = len(ids)
            end = cursor + seg_len
            input_ids[r_idx, cursor:end] = torch.tensor(ids, dtype=torch.long)
            labels[r_idx, cursor:end] = torch.tensor(lab, dtype=torch.long)
            comp_mask[r_idx, cursor:end] = torch.tensor(cm, dtype=torch.float32)
            if reset_position_ids:
                position_ids[r_idx, cursor:end] = torch.arange(seg_len, dtype=torch.long)
            segment_ids[r_idx, cursor:end] = int(orig_idx)
            cursor = end
            cu.append(cursor)
        if not reset_position_ids:
            position_ids[r_idx, :row_width] = torch.arange(row_width, dtype=torch.long)
        cu_seqlens_list.append(torch.tensor(cu, dtype=torch.int32))

    # Shifted masks for next-token prediction: position t predicts t + 1 ONLY if both are in the same segment
    same_next_seg = (segment_ids[:, :-1] == segment_ids[:, 1:]) & (segment_ids[:, 1:] >= 0)
    shift_mask = comp_mask[:, 1:] * same_next_seg.to(torch.float32)
    shift_seg = torch.where(shift_mask > 0.0, segment_ids[:, 1:], torch.full_like(segment_ids[:, 1:], -1))
    # Ensure cross-boundary target tokens are always -100 even if unmasked causal attention is active
    labels[:, 1:] = torch.where(same_next_seg, labels[:, 1:], torch.full_like(labels[:, 1:], -100))

    if device is not None:
        dev = torch.device(device)
        input_ids = input_ids.to(dev)
        labels = labels.to(dev)
        comp_mask = comp_mask.to(dev)
        shift_mask = shift_mask.to(dev)
        shift_seg = shift_seg.to(dev)
        position_ids = position_ids.to(dev)
        segment_ids = segment_ids.to(dev)
        cu_seqlens_list = [c.to(dev) for c in cu_seqlens_list]

    if block_diagonal_mask:
        attn_4d = build_block_causal_mask(segment_ids, dtype=mask_dtype)
    else:
        attn_4d = build_unmasked_causal_mask(segment_ids >= 0, dtype=mask_dtype)

    active_tok = int(sum(lengths))
    alloc_tok = int(n_rows * row_width)
    return {
        "batch_kind": "packed",
        "block_diagonal_mask": bool(block_diagonal_mask),
        "reset_position_ids": bool(reset_position_ids),
        "input_ids": input_ids,
        "labels": labels,
        "completion_mask": comp_mask,
        "shift_mask": shift_mask,
        "shift_segment_ids": shift_seg,
        "position_ids": position_ids,
        "segment_ids": segment_ids,
        "attention_mask_4d": attn_4d,
        "cu_seqlens": cu_seqlens_list,
        "n_samples": len(norm_items),
        "n_packed_rows": n_rows,
        "active_tokens": active_tok,
        "allocated_tokens": alloc_tok,
        "pad_tokens": int(alloc_tok - active_tok),
        "pad_waste_pct": 100.0 * (1.0 - active_tok / max(1, alloc_tok)),
        "padded_equiv_tokens": int(len(norm_items) * max_single),
    }


def collate_padded_sequences(
    sequences: Sequence[dict],
    *,
    pad_token_id: int = 0,
    max_seq_len: int = 1024,
    fixed_length: Optional[int] = None,
    device: Optional[torch.device | str] = None,
) -> dict:
    """Right-pad unpacked protocol items to `fixed_length` (`naive_global_pad`) or batch max (`dynamic`/`bucketed`)."""
    norm_items = _normalize_seq_items(sequences, max_tokens=max_seq_len)
    bsz = len(norm_items)
    max_in_batch = max(len(it[1]) for it in norm_items)
    width = int(fixed_length) if fixed_length is not None else int(max_in_batch)
    if width < max_in_batch:
        raise ValueError(f"fixed_length={width} < max_in_batch={max_in_batch}")

    input_ids = torch.full((bsz, width), int(pad_token_id), dtype=torch.long)
    attn_mask = torch.zeros((bsz, width), dtype=torch.long)
    labels = torch.full((bsz, width), -100, dtype=torch.long)
    comp_mask = torch.zeros((bsz, width), dtype=torch.float32)

    active_tok = 0
    for b_idx, (_, ids, lab, cm) in enumerate(norm_items):
        n = len(ids)
        active_tok += n
        input_ids[b_idx, :n] = torch.tensor(ids, dtype=torch.long)
        attn_mask[b_idx, :n] = 1
        labels[b_idx, :n] = torch.tensor(lab, dtype=torch.long)
        comp_mask[b_idx, :n] = torch.tensor(cm, dtype=torch.float32)

    if device is not None:
        dev = torch.device(device)
        input_ids = input_ids.to(dev)
        attn_mask = attn_mask.to(dev)
        labels = labels.to(dev)
        comp_mask = comp_mask.to(dev)

    alloc_tok = int(bsz * width)
    return {
        "batch_kind": "padded",
        "input_ids": input_ids,
        "attention_mask": attn_mask,
        "labels": labels,
        "completion_mask": comp_mask,
        "n_samples": bsz,
        "active_tokens": active_tok,
        "allocated_tokens": alloc_tok,
        "pad_tokens": int(alloc_tok - active_tok),
        "pad_waste_pct": 100.0 * (1.0 - active_tok / max(1, alloc_tok)),
    }


def build_arm_epoch_steps(
    sequences: Sequence[dict],
    *,
    arm: str,
    seed: int = 0,
    epoch: int = 0,
    micro_batch_size: int = 8,
    target_protocols_per_step: int = 16,
    max_seq_len: int = 1024,
    pack_seq_len: int = 2048,
    max_packed_rows_per_micro: int = 2,
    pad_token_id: int = 0,
    mask_dtype: torch.dtype = torch.float32,
) -> list[list[dict]]:
    """Construct one epoch of optimizer steps (each step is a list of micro-batches for grad accumulation).

    Matches effective protocol batch size (`~target_protocols_per_step`) across all 6 arms while
    applying each arm's exact padding or packing strategy on CPU ahead of the GPU loop.
    """
    if arm not in PACKING_ARMS:
        raise ValueError(f"Unknown arm {arm!r}; must be one of {PACKING_ARMS}")
    if not sequences:
        raise ValueError("build_arm_epoch_steps requires non-empty sequences")

    n = len(sequences)
    rng = random.Random(seed * 100_003 + epoch * 1_009 + 17)
    order = list(range(n))
    rng.shuffle(order)

    # Truncate each sequence to max_seq_len first so individual item truncation is 100% identical across all 6 arms!
    clipped = []
    for idx in order:
        it = sequences[idx]
        ids = list(it["input_ids"])[-max_seq_len:]
        cm = list(it["completion_mask"])[-len(ids) :]
        clipped.append({"input_ids": ids, "completion_mask": cm})

    if arm in ("naive_global_pad", "naive_dynamic_pad", "length_bucketed_pad"):
        if arm == "length_bucketed_pad":
            # Sort by length (with seeded tie-breaker), form homogeneous micro-batches, then shuffle micro-batches
            indexed = list(enumerate(clipped))
            indexed.sort(key=lambda pair: (len(pair[1]["input_ids"]), pair[0]))
            sorted_seqs = [p[1] for p in indexed]
            micro_chunks = [
                sorted_seqs[i : i + micro_batch_size]
                for i in range(0, n, micro_batch_size)
            ]
            rng.shuffle(micro_chunks)
        else:
            micro_chunks = [
                clipped[i : i + micro_batch_size]
                for i in range(0, n, micro_batch_size)
            ]

        fixed_len = max_seq_len if arm == "naive_global_pad" else None
        micros = [
            collate_padded_sequences(
                ch,
                pad_token_id=pad_token_id,
                max_seq_len=max_seq_len,
                fixed_length=fixed_len,
            )
            for ch in micro_chunks
        ]
        grad_accum = max(1, int(round(target_protocols_per_step / max(1, micro_batch_size))))
        return [micros[i : i + grad_accum] for i in range(0, len(micros), grad_accum)]

    # Packed / concatenated arms (`pack_seq_len=2048`)
    eff_pack = max(pack_seq_len, max_seq_len)
    lengths = [len(s["input_ids"]) for s in clipped]
    if arm == "naive_concat_unmasked":
        all_bins = sequential_concat_bins(lengths, max_tokens=eff_pack)
        reset_pos = False
        block_mask = False
    else:
        all_bins = optimized_best_fit_decreasing_bins(lengths, max_tokens=eff_pack)
        rng.shuffle(all_bins)
        reset_pos = True
        block_mask = True

    target_steps = max(1, math.ceil(n / max(1, target_protocols_per_step)))
    bins_per_step = max(1, int(round(len(all_bins) / target_steps)))
    steps: list[list[dict]] = []
    for st_start in range(0, len(all_bins), bins_per_step):
        step_bins = all_bins[st_start : st_start + bins_per_step]
        micro_list: list[dict] = []
        for mb_start in range(0, len(step_bins), max_packed_rows_per_micro):
            sub_bins = step_bins[mb_start : mb_start + max_packed_rows_per_micro]
            flat_seqs = [clipped[idx] for row in sub_bins for idx in row]
            remapped_bins: list[list[int]] = []
            cur_i = 0
            for row in sub_bins:
                remapped_bins.append(list(range(cur_i, cur_i + len(row))))
                cur_i += len(row)
            packed_mb = pack_token_sequences(
                flat_seqs,
                max_tokens=eff_pack,
                pad_token_id=pad_token_id,
                mask_dtype=mask_dtype,
                reset_position_ids=reset_pos,
                block_diagonal_mask=block_mask,
                precomputed_bins=remapped_bins,
            )
            micro_list.append(packed_mb)
        steps.append(micro_list)
    return steps


def _backbone_and_head(model):
    """Extract decoder backbone and output `lm_head` Linear module when available for fused linear CE."""
    unwrapped = model.get_base_model() if hasattr(model, "get_base_model") else model
    lm_head = getattr(unwrapped, "lm_head", None)
    for attr in ("model", "transformer", "gpt_neox"):
        backbone = getattr(unwrapped, attr, None)
        if backbone is not None and lm_head is not None and isinstance(lm_head, torch.nn.Linear):
            return backbone, lm_head
    return None, None


def _per_sample_mean_loss(
    per_tok_flat: torch.Tensor,
    shift_seg_flat: torch.Tensor,
    n_samples: int,
) -> torch.Tensor:
    """Equal-weight mean over active segments `0..n_samples-1` from 1D per-token NLLs."""
    flat_nll = per_tok_flat.float()
    valid = shift_seg_flat >= 0
    sums = torch.zeros(n_samples, dtype=torch.float32, device=flat_nll.device)
    counts = torch.zeros(n_samples, dtype=torch.float32, device=flat_nll.device)
    if bool(valid.any()):
        sums.scatter_add_(0, shift_seg_flat[valid], flat_nll[valid])
        counts.scatter_add_(0, shift_seg_flat[valid], torch.ones_like(flat_nll[valid]))
    active = counts > 0
    return (sums[active] / counts[active]).mean() if bool(active.any()) else flat_nll.sum() * 0.0


def padded_sft_loss(
    model,
    padded_batch: dict,
    *,
    token_level: bool = True,
) -> tuple[torch.Tensor, dict]:
    """Compute standard unpacked SFT cross-entropy on a `collate_padded_sequences` batch."""
    out = model(
        input_ids=padded_batch["input_ids"],
        attention_mask=padded_batch["attention_mask"],
        use_cache=False,
    )
    logits = out["logits"] if isinstance(out, dict) else out.logits
    bsz, seq_len, vocab = logits.shape
    shift_labels = padded_batch["labels"][:, 1:].contiguous()
    if token_level:
        if not bool((shift_labels != -100).any()):
            return logits.sum() * 0.0, {"used_liger_ce": False}
        loss = F.cross_entropy(
            logits[:, :-1, :].reshape(-1, vocab).float(),
            shift_labels.reshape(-1),
            ignore_index=-100,
            reduction="mean",
        )
        return loss, {"used_liger_ce": False}

    per_tok = F.cross_entropy(
        logits[:, :-1, :].reshape(-1, vocab).float(),
        shift_labels.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).view(bsz, seq_len - 1)
    counts = (shift_labels != -100).sum(dim=1)
    active = counts > 0
    loss = (per_tok[active].sum(dim=1) / counts[active].float()).mean() if bool(active.any()) else per_tok.sum() * 0.0
    return loss, {"used_liger_ce": False}


def packed_sft_loss(
    model,
    packed_batch: dict,
    *,
    use_liger_ce: bool = False,
    token_level: bool = True,
) -> tuple[torch.Tensor, dict]:
    """Compute SFT masked cross-entropy on a `pack_token_sequences` batch (with optional Liger fused CE).

    When `token_level=False` (`protocol_pack_seq_norm`), computes equal-weight per-protocol CE
    (`mean_i mean_{t in C_i} NLL_{i,t}`), using `LigerFusedLinearCrossEntropyLoss(reduction='none')`
    when `use_liger_ce=True` so full `(B*T, V)` FP32 logits are never materialized in HBM.
    """
    from src.tasks.liger_kernels import fused_linear_cross_entropy

    input_ids = packed_batch["input_ids"]
    pos_ids = packed_batch["position_ids"]
    attn_4d = packed_batch["attention_mask_4d"]
    labels = packed_batch["labels"]
    shift_labels = labels[:, 1:].contiguous()
    block_diag = bool(packed_batch.get("block_diagonal_mask", True))

    param_dtype = next(model.parameters()).dtype
    if attn_4d.dtype != param_dtype and param_dtype in (torch.float16, torch.bfloat16, torch.float32):
        if block_diag:
            attn_4d = build_block_causal_mask(packed_batch["segment_ids"], dtype=param_dtype)
        else:
            attn_4d = build_unmasked_causal_mask(packed_batch["segment_ids"] >= 0, dtype=param_dtype)

    if use_liger_ce:
        backbone, lm_head = _backbone_and_head(model)
        if backbone is not None and lm_head is not None:
            out_b = backbone(
                input_ids=input_ids,
                attention_mask=attn_4d,
                position_ids=pos_ids,
                use_cache=False,
            )
            hidden = out_b[0] if isinstance(out_b, tuple) else out_b.last_hidden_state
            shift_hidden = hidden[:, :-1, :].contiguous().view(-1, hidden.shape[-1])
            if token_level:
                loss, used_liger = fused_linear_cross_entropy(
                    shift_hidden,
                    lm_head.weight,
                    shift_labels.view(-1),
                    lm_head.bias,
                    reduction="mean",
                    use_liger=True,
                )
                return loss, {"used_liger_ce": used_liger}
            per_tok_flat, used_liger = fused_linear_cross_entropy(
                shift_hidden,
                lm_head.weight,
                shift_labels.view(-1),
                lm_head.bias,
                reduction="none",
                use_liger=True,
            )
            loss = _per_sample_mean_loss(
                per_tok_flat,
                packed_batch["shift_segment_ids"].reshape(-1),
                int(packed_batch["n_samples"]),
            )
            return loss, {"used_liger_ce": used_liger}

    out = model(
        input_ids=input_ids,
        attention_mask=attn_4d,
        position_ids=pos_ids,
        use_cache=False,
    )
    logits = out["logits"] if isinstance(out, dict) else out.logits
    bsz, seq_len, vocab = logits.shape
    per_tok = F.cross_entropy(
        logits[:, :-1, :].reshape(-1, vocab).float(),
        shift_labels.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).view(bsz, seq_len - 1)

    if token_level:
        denom = (shift_labels != -100).sum().clamp(min=1)
        return per_tok.sum() / denom, {"used_liger_ce": False}

    loss = _per_sample_mean_loss(
        per_tok.reshape(-1),
        packed_batch["shift_segment_ids"].reshape(-1),
        int(packed_batch["n_samples"]),
    )
    return loss, {"used_liger_ce": False}


def arm_microbatch_loss(model, batch: dict, *, arm: str) -> tuple[torch.Tensor, dict]:
    """Unified loss dispatcher across all 6 batching/packing arms."""
    if arm in ("naive_global_pad", "naive_dynamic_pad", "length_bucketed_pad"):
        return padded_sft_loss(model, batch, token_level=True)
    if arm == "naive_concat_unmasked":
        return packed_sft_loss(model, batch, use_liger_ce=False, token_level=True)
    if arm == "protocol_pack_tok_norm":
        return packed_sft_loss(model, batch, use_liger_ce=True, token_level=True)
    if arm == "protocol_pack_seq_norm":
        return packed_sft_loss(model, batch, use_liger_ce=True, token_level=False)
    raise ValueError(f"Unknown arm {arm!r}")


def packed_token_logprobs(model, packed_batch: dict) -> torch.Tensor:
    """Return shifted token log-probabilities `(B_rows, T_width - 1)` for `packed_batch`."""
    input_ids = packed_batch["input_ids"]
    pos_ids = packed_batch["position_ids"]
    param_dtype = next(model.parameters()).dtype
    attn_4d = packed_batch["attention_mask_4d"]
    block_diag = bool(packed_batch.get("block_diagonal_mask", True))
    if attn_4d.dtype != param_dtype and param_dtype in (torch.float16, torch.bfloat16, torch.float32):
        if block_diag:
            attn_4d = build_block_causal_mask(packed_batch["segment_ids"], dtype=param_dtype)
        else:
            attn_4d = build_unmasked_causal_mask(packed_batch["segment_ids"] >= 0, dtype=param_dtype)
    out = model(
        input_ids=input_ids,
        attention_mask=attn_4d,
        position_ids=pos_ids,
        use_cache=False,
    )
    logits = out["logits"] if isinstance(out, dict) else out.logits
    bsz = logits.shape[0]
    targets = input_ids[:, 1:].contiguous()
    tok_lp = torch.stack(
        [-F.cross_entropy(logits[b, :-1, :].float(), targets[b], reduction="none") for b in range(bsz)],
        dim=0,
    )
    return tok_lp * packed_batch["shift_mask"]


def packed_sequence_logprobs(
    model,
    packed_batch: dict,
    *,
    average: bool = False,
) -> torch.Tensor:
    """Compute per-sample (`0..n_samples-1`) completion log-probabilities in one packed forward pass."""
    tok_lp = packed_token_logprobs(model, packed_batch)
    n_samples = int(packed_batch["n_samples"])
    flat_seg = packed_batch["shift_segment_ids"].reshape(-1)
    flat_lp = tok_lp.reshape(-1)
    valid = flat_seg >= 0
    seq_lp = torch.zeros(n_samples, dtype=flat_lp.dtype, device=flat_lp.device)
    if bool(valid.any()):
        seq_lp.scatter_add_(0, flat_seg[valid], flat_lp[valid])
    if average:
        counts = torch.zeros(n_samples, dtype=flat_lp.dtype, device=flat_lp.device)
        if bool(valid.any()):
            counts.scatter_add_(0, flat_seg[valid], torch.ones_like(flat_lp[valid]))
        seq_lp = seq_lp / counts.clamp(min=1.0)
    return seq_lp


def pack_dpo_pairs(
    tokenizer,
    pairs: Sequence[dict],
    *,
    max_length: int = 512,
    max_tokens: int = 2048,
    device: Optional[torch.device | str] = None,
) -> dict:
    """Encode and pack `[{"prompt", "chosen", "rejected"}]` so items `0..N-1` are chosen and `N..2N-1` are rejected."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else pad_id

    def _enc(prompt: str, completion: str) -> dict:
        p_ids = list(tokenizer.encode(prompt, add_special_tokens=False))
        c_ids = list(tokenizer.encode(completion, add_special_tokens=False)) + [int(eos_id)]
        if len(p_ids) + len(c_ids) > max_length:
            c_keep = min(len(c_ids), max(1, max_length - min(len(p_ids), max(1, max_length // 2))))
            c_ids = c_ids[:c_keep]
            p_keep = max(1, max_length - len(c_ids))
            p_ids = p_ids[-p_keep:]
        ids = p_ids + c_ids
        cm = [0.0] * len(p_ids) + [1.0] * len(c_ids)
        return {"input_ids": ids, "completion_mask": cm}

    chosen_seqs = [_enc(p["prompt"], p["chosen"]) for p in pairs]
    rejected_seqs = [_enc(p["prompt"], p["rejected"]) for p in pairs]
    packed = pack_token_sequences(
        chosen_seqs + rejected_seqs,
        max_tokens=max(max_tokens, max_length),
        pad_token_id=int(pad_id),
        device=device,
    )
    packed["n_pairs"] = len(pairs)
    return packed


def packed_dpo_step_loss(
    policy_model,
    ref_model,
    packed_pairs: dict,
    *,
    beta: float = 0.1,
    average_logprobs: bool = False,
) -> tuple[torch.Tensor, dict]:
    """Compute DPO loss + metrics on a `pack_dpo_pairs` batch without cross-sample attention."""
    n_pairs = int(packed_pairs["n_pairs"])
    pol_all = packed_sequence_logprobs(policy_model, packed_pairs, average=average_logprobs)
    with torch.no_grad():
        if ref_model is None and hasattr(policy_model, "disable_adapter"):
            with policy_model.disable_adapter():
                ref_all = packed_sequence_logprobs(policy_model, packed_pairs, average=average_logprobs)
        elif ref_model is not None:
            ref_all = packed_sequence_logprobs(ref_model, packed_pairs, average=average_logprobs)
        else:
            raise ValueError("packed_dpo_step_loss requires ref_model or a PEFT policy_model with disable_adapter()")

    pol_c, pol_r = pol_all[:n_pairs], pol_all[n_pairs:]
    ref_c, ref_r = ref_all[:n_pairs], ref_all[n_pairs:]
    logits = beta * ((pol_c - ref_c) - (pol_r - ref_r))
    loss = -F.logsigmoid(logits).mean()
    with torch.no_grad():
        acc = float((logits > 0).float().mean().item())
        margin = float(logits.mean().item())
    return loss, {
        "preference_accuracy": acc,
        "reward_margin": margin,
        "chosen_logprob": float(pol_c.mean().item()),
        "rejected_logprob": float(pol_r.mean().item()),
    }


def flat_varlen_metadata(packed_batch: dict) -> dict:
    """Flatten a packed batch into the `flash_attn_varlen_func` convention.

    Rows are concatenated into one `(1, B*T)` stream. The global `cu_seqlens` (int32) marks every
    segment boundary, and each row's tail padding becomes its own segment so no real token ever
    shares a varlen block with padding or another row. Returns `input_ids`, `position_ids`, `labels`
    and `cu_seqlens`, `max_seqlen`, and the HF `cu_seq_lens_q/k` / `max_length_q/k` kwargs used by
    `flash_attention_2` when `position_ids` already reset per segment.
    """
    seg = packed_batch["segment_ids"]
    bsz, width = seg.shape
    bounds: list[int] = [0]
    for r in range(bsz):
        base = r * width
        cu_row = [int(x) for x in packed_batch["cu_seqlens"][r].tolist()]
        for end in cu_row[1:]:
            bounds.append(base + end)
        if cu_row[-1] < width:
            bounds.append(base + width)
    cu = torch.tensor(bounds, dtype=torch.int32, device=seg.device)
    max_seqlen = int((cu[1:] - cu[:-1]).max().item()) if cu.numel() > 1 else 0
    return {
        "input_ids": packed_batch["input_ids"].reshape(1, -1),
        "position_ids": packed_batch["position_ids"].reshape(1, -1),
        "labels": packed_batch["labels"].reshape(1, -1),
        "cu_seqlens": cu,
        "max_seqlen": max_seqlen,
        "cu_seq_lens_q": cu,
        "cu_seq_lens_k": cu,
        "max_length_q": max_seqlen,
        "max_length_k": max_seqlen,
    }


def validate_packed_isolation(packed_batch: dict) -> list[str]:
    """Return a list of boundary-isolation violations (empty list == isolated).

    Checks, per row: `cu_seqlens` agrees with `segment_ids` runs; `position_ids` restart at 0 at
    every segment start and increase by 1 inside a segment; the first token of every segment after
    the first is never a label target; `shift_mask` is 0 on every cross-segment transition; and the
    4D mask blocks every (query, key) pair from different segments or from the future.
    """
    errors: list[str] = []
    seg = packed_batch["segment_ids"]
    pos = packed_batch["position_ids"]
    labels = packed_batch["labels"]
    shift_mask = packed_batch["shift_mask"]
    reset = bool(packed_batch.get("reset_position_ids", True))
    for r in range(seg.shape[0]):
        cu = [int(x) for x in packed_batch["cu_seqlens"][r].tolist()]
        for k, (a, b) in enumerate(zip(cu[:-1], cu[1:])):
            ids = seg[r, a:b]
            if b <= a or not bool((ids == ids[0]).all()) or int(ids[0]) < 0:
                errors.append(f"row {r} segment {k}: cu_seqlens [{a},{b}) does not match one segment_id run")
                continue
            if reset:
                want = torch.arange(b - a, dtype=pos.dtype, device=pos.device)
                if not torch.equal(pos[r, a:b], want):
                    errors.append(f"row {r} segment {k}: position_ids do not restart at 0")
            if a > 0 and int(labels[r, a]) != -100:
                errors.append(f"row {r} segment {k}: first token is a label target across the boundary")
            if a > 0 and float(shift_mask[r, a - 1]) != 0.0:
                errors.append(f"row {r} segment {k}: shift_mask lets token {a - 1} predict token {a}")
        if cu[-1] < seg.shape[1] and bool((seg[r, cu[-1]:] >= 0).any()):
            errors.append(f"row {r}: tokens after cu_seqlens[-1] carry a segment id")
    if bool(packed_batch.get("block_diagonal_mask", True)):
        allow = packed_batch["attention_mask_4d"][:, 0] == 0
        t = seg.shape[1]
        causal = torch.ones((t, t), dtype=torch.bool, device=seg.device).tril()
        same = (seg[:, :, None] == seg[:, None, :]) & (seg[:, :, None] >= 0)
        real_q = (seg >= 0)[:, :, None].expand_as(allow)
        bad = allow & real_q & ~(same & causal[None])
        if bool(bad.any()):
            errors.append(f"attention_mask_4d allows {int(bad.sum())} cross-segment or future (query, key) pairs")
    return errors


def segment_leakage(
    model,
    packed_a: dict,
    packed_b: dict,
    *,
    probe_segment: int,
) -> dict:
    """Measure how much `probe_segment` changes between two packs that differ only in OTHER segments.

    Runs a forward and backward pass on each pack with the loss restricted to `probe_segment`
    tokens, and returns the max absolute difference of that segment's logits and of every parameter
    gradient. With correct isolation both are exactly zero (up to float round-off).
    """
    def run(batch: dict) -> tuple[torch.Tensor, list[torch.Tensor]]:
        model.zero_grad(set_to_none=True)
        out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask_4d"],
                    position_ids=batch["position_ids"], use_cache=False)
        logits = out["logits"] if isinstance(out, dict) else out.logits
        sel = batch["segment_ids"] == int(probe_segment)
        probe = logits[sel]
        tgt_sel = batch["shift_segment_ids"] == int(probe_segment)
        tgt = batch["input_ids"][:, 1:][tgt_sel]
        loss = F.cross_entropy(logits[:, :-1][tgt_sel].float(), tgt) if bool(tgt_sel.any()) else probe.sum() * 0.0
        loss.backward()
        grads = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in model.parameters()]
        return probe.detach().clone(), grads

    la, ga = run(packed_a)
    lb, gb = run(packed_b)
    model.zero_grad(set_to_none=True)
    if la.shape != lb.shape:
        raise ValueError("probe segment has different lengths in the two packs")
    return {
        "max_logit_diff": float((la - lb).abs().max().item()) if la.numel() else 0.0,
        "max_grad_diff": max((float((x - y).abs().max().item()) for x, y in zip(ga, gb)), default=0.0),
    }
