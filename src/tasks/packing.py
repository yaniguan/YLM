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
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn.functional as F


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


def pack_token_sequences(
    sequences: Sequence[dict],
    *,
    max_tokens: int,
    pad_token_id: int = 0,
    mask_dtype: torch.dtype = torch.float32,
    device: Optional[torch.device | str] = None,
) -> dict:
    """Pack tokenized SFT/DPO/GRPO items into dense rows without cross-sample attention.

    Each item in `sequences` is a dict containing:
      - `input_ids`: `Sequence[int]` (length `>= 2` for causal next-token loss)
      - optional `completion_mask`: `Sequence[int | float]` (`1` on supervised completion tokens, `0` on prompt)
      - optional `labels`: `Sequence[int]` (`-100` where unsupervised; derived from `completion_mask` if omitted)

    Returns a dictionary with:
      - `input_ids`: `(B_rows, T_width)` `long`
      - `labels`: `(B_rows, T_width)` `long` (`-100` at segment starts, prompts, and padding)
      - `completion_mask`: `(B_rows, T_width)` `float32` (`0` at segment starts, prompts, and padding)
      - `shift_mask`: `(B_rows, T_width - 1)` `float32` aligned with `logits[:, :-1]` predicting `input_ids[:, 1:]`
      - `shift_segment_ids`: `(B_rows, T_width - 1)` `long` sample index (`0..N-1`) for each shifted prediction, `-1` if masked
      - `position_ids`: `(B_rows, T_width)` `long` (restarts at `0` for every packed sample)
      - `segment_ids`: `(B_rows, T_width)` `long` (`0..N-1` global sample index, `-1` on padding)
      - `attention_mask_4d`: `(B_rows, 1, T_width, T_width)` additive mask in `mask_dtype`
      - `cu_seqlens`: list of `int32` 1D tensors per row
      - `n_samples`: number of packed input samples `N`
      - `active_tokens`: total non-padding tokens
      - `padded_equiv_tokens`: `N * max_sample_len` (tokens an unpacked right-padded batch would allocate)
    """
    if not sequences:
        raise ValueError("pack_token_sequences requires at least one sequence")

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

    lengths = [len(it[1]) for it in norm_items]
    max_single = max(lengths)
    bins = first_fit_decreasing_bins(lengths, max_tokens=max_tokens)
    row_width = max(sum(lengths[i] for i in row) for row in bins)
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
            position_ids[r_idx, cursor:end] = torch.arange(seg_len, dtype=torch.long)
            segment_ids[r_idx, cursor:end] = int(orig_idx)
            cursor = end
            cu.append(cursor)
        cu_seqlens_list.append(torch.tensor(cu, dtype=torch.int32))

    # Shifted masks for next-token prediction: position t predicts t + 1 ONLY if both are in the same segment
    same_next_seg = (segment_ids[:, :-1] == segment_ids[:, 1:]) & (segment_ids[:, 1:] >= 0)
    shift_mask = comp_mask[:, 1:] * same_next_seg.to(torch.float32)
    shift_seg = torch.where(shift_mask > 0.0, segment_ids[:, 1:], torch.full_like(segment_ids[:, 1:], -1))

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

    attn_4d = build_block_causal_mask(segment_ids, dtype=mask_dtype)
    return {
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
        "active_tokens": int(sum(lengths)),
        "allocated_tokens": int(n_rows * row_width),
        "padded_equiv_tokens": int(len(norm_items) * max_single),
    }


def _backbone_and_head(model):
    """Extract decoder backbone and output `lm_head` Linear module when available for fused linear CE."""
    unwrapped = model.get_base_model() if hasattr(model, "get_base_model") else model
    lm_head = getattr(unwrapped, "lm_head", None)
    for attr in ("model", "transformer", "gpt_neox"):
        backbone = getattr(unwrapped, attr, None)
        if backbone is not None and lm_head is not None and isinstance(lm_head, torch.nn.Linear):
            return backbone, lm_head
    return None, None


def packed_sft_loss(
    model,
    packed_batch: dict,
    *,
    use_liger_ce: bool = False,
    token_level: bool = True,
) -> tuple[torch.Tensor, dict]:
    """Compute SFT masked cross-entropy on a `pack_token_sequences` batch (with optional Liger fused CE)."""
    from src.tasks.liger_kernels import fused_linear_cross_entropy

    input_ids = packed_batch["input_ids"]
    pos_ids = packed_batch["position_ids"]
    attn_4d = packed_batch["attention_mask_4d"]
    labels = packed_batch["labels"]
    shift_labels = labels[:, 1:].contiguous()

    param_dtype = next(model.parameters()).dtype
    if attn_4d.dtype != param_dtype and param_dtype in (torch.float16, torch.bfloat16, torch.float32):
        attn_4d = build_block_causal_mask(packed_batch["segment_ids"], dtype=param_dtype)

    if use_liger_ce and token_level:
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
            loss, used_liger = fused_linear_cross_entropy(
                shift_hidden,
                lm_head.weight,
                shift_labels.view(-1),
                lm_head.bias,
                use_liger=True,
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

    # Per-sample mean then mean over samples
    n_samples = int(packed_batch["n_samples"])
    shift_seg = packed_batch["shift_segment_ids"]
    flat_seg = shift_seg.reshape(-1)
    flat_nll = per_tok.reshape(-1)
    valid = flat_seg >= 0
    sums = torch.zeros(n_samples, dtype=flat_nll.dtype, device=flat_nll.device)
    counts = torch.zeros(n_samples, dtype=flat_nll.dtype, device=flat_nll.device)
    if bool(valid.any()):
        sums.scatter_add_(0, flat_seg[valid], flat_nll[valid])
        counts.scatter_add_(0, flat_seg[valid], torch.ones_like(flat_nll[valid]))
    active = counts > 0
    loss = (sums[active] / counts[active]).mean() if bool(active.any()) else per_tok.sum() * 0.0
    return loss, {"used_liger_ce": False}


def packed_token_logprobs(model, packed_batch: dict) -> torch.Tensor:
    """Return shifted token log-probabilities `(B_rows, T_width - 1)` for `packed_batch`."""
    input_ids = packed_batch["input_ids"]
    pos_ids = packed_batch["position_ids"]
    param_dtype = next(model.parameters()).dtype
    attn_4d = packed_batch["attention_mask_4d"]
    if attn_4d.dtype != param_dtype and param_dtype in (torch.float16, torch.bfloat16, torch.float32):
        attn_4d = build_block_causal_mask(packed_batch["segment_ids"], dtype=param_dtype)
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
