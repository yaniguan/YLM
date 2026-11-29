"""Liger fused kernel integration (RMSNorm, RoPE, SwiGLU, FusedLinearCrossEntropyLoss) with CPU fallback.

On CUDA environments where `liger_kernel` is installed, `apply_liger_kernels(model)` patches supported
Transformer architectures (`qwen3`, `qwen2`, `llama`, `mistral`, `gemma2`) in-place or via the official
`liger_kernel.transformers` patchers, and `fused_linear_cross_entropy(...)` computes next-token CE loss
and gradients directly from hidden states + `lm_head.weight` without materializing the `(B*T, V)` FP32
logits tensor in HBM.

In CPU-only environments (such as CI) or on unsupported architectures (such as GPT-2), all helpers
gracefully report `applied=False` and fall back to standard PyTorch ops without raising ImportError.
"""
from __future__ import annotations

import importlib
from typing import Optional

import torch
import torch.nn.functional as F

SUPPORTED_MODEL_TYPES = ("qwen3", "qwen2", "llama", "mistral", "gemma", "gemma2", "phi3")


def liger_available() -> bool:
    """Return True if `liger_kernel` is importable in the active Python environment."""
    try:
        import liger_kernel  # noqa: F401
        return True
    except Exception:
        return False


def apply_liger_kernels(
    model: torch.nn.Module,
    *,
    rms_norm: bool = True,
    rope: bool = True,
    swiglu: bool = True,
    fused_linear_cross_entropy: bool = False,
) -> dict:
    """Patch a HuggingFace causal LM instance (or unwrapped PEFT base model) with Liger fused ops.

    Note: `fused_linear_cross_entropy` defaults to `False` inside `apply_liger_kernels` when callers
    either need `.logits` (e.g., DPO/GRPO token log-probs) or call `fused_linear_cross_entropy(...)`
    explicitly in `packed_sft_loss`. Set `fused_linear_cross_entropy=True` to also patch HF's native
    `ForCausalLM.forward(labels=...)` path directly.
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    cfg = getattr(base, "config", None)
    model_type = str(getattr(cfg, "model_type", "") or "").lower()

    if not torch.cuda.is_available() and next(base.parameters(), torch.empty(0)).device.type != "cuda":
        return {
            "applied": False,
            "model_type": model_type,
            "reason": "cuda_not_active",
            "ops": [],
        }

    if not liger_available():
        return {
            "applied": False,
            "model_type": model_type,
            "reason": "liger_kernel_not_installed",
            "ops": [],
        }

    if model_type not in SUPPORTED_MODEL_TYPES:
        return {
            "applied": False,
            "model_type": model_type,
            "reason": f"unsupported_model_type:{model_type or 'unknown'}",
            "ops": [],
        }

    try:
        lk_tf = importlib.import_module("liger_kernel.transformers")
        kw = {
            "rope": bool(rope),
            "rms_norm": bool(rms_norm),
            "swiglu": bool(swiglu),
            "cross_entropy": False,
            "fused_linear_cross_entropy": bool(fused_linear_cross_entropy),
        }
        # Prefer instance-level patching (`model=base`) supported in liger-kernel >= 0.5
        apply_inst = getattr(lk_tf, "_apply_liger_kernel_to_instance", None)
        if callable(apply_inst):
            apply_inst(model=base, **kw)
        else:
            fn_name = f"apply_liger_kernel_to_{model_type}"
            patch_fn = getattr(lk_tf, fn_name, None)
            if not callable(patch_fn):
                return {
                    "applied": False,
                    "model_type": model_type,
                    "reason": f"missing_patcher:{fn_name}",
                    "ops": [],
                }
            try:
                patch_fn(model=base, **kw)
            except TypeError:
                patch_fn(**kw)

        ops = []
        if rms_norm:
            ops.append("RMSNorm")
        if rope:
            ops.append("RoPE")
        if swiglu:
            ops.append("SwiGLU")
        if fused_linear_cross_entropy:
            ops.append("FusedLinearCrossEntropy")
        return {
            "applied": True,
            "model_type": model_type,
            "reason": "ok",
            "ops": ops,
        }
    except Exception as exc:
        return {
            "applied": False,
            "model_type": model_type,
            "reason": f"{type(exc).__name__}:{exc}",
            "ops": [],
        }


def fused_linear_cross_entropy(
    hidden_states_2d: torch.Tensor,
    lm_head_weight: torch.Tensor,
    target_ids_1d: torch.Tensor,
    lm_head_bias: Optional[torch.Tensor] = None,
    *,
    ignore_index: int = -100,
    reduction: str = "mean",
    use_liger: bool = True,
) -> tuple[torch.Tensor, bool]:
    """Compute cross-entropy from `(N, D)` hidden states and `(V, D)` `lm_head` weights.

    Supports `reduction` in `("mean", "sum", "none")`. When `reduction="none"`, returns a 1D per-token
    loss tensor `(N,)` (`0.0` at `ignore_index`) without materializing full `(N, V)` FP32 logits on CUDA
    when `liger_kernel` is installed. Falls back cleanly to standard `F.linear` + `F.cross_entropy` on CPU.
    """
    if reduction not in ("mean", "sum", "none"):
        raise ValueError(f"reduction must be 'mean', 'sum', or 'none', got {reduction!r}")

    if reduction != "none" and not bool((target_ids_1d != ignore_index).any()):
        return hidden_states_2d.sum() * 0.0, False

    if (
        use_liger
        and hidden_states_2d.is_cuda
        and lm_head_weight.is_cuda
        and liger_available()
    ):
        try:
            from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss

            loss_fn = LigerFusedLinearCrossEntropyLoss(ignore_index=ignore_index, reduction=reduction)
            h_in = hidden_states_2d.to(lm_head_weight.dtype).contiguous()
            b_in = lm_head_bias.to(lm_head_weight.dtype).contiguous() if lm_head_bias is not None else None
            loss = loss_fn(lm_head_weight, h_in, target_ids_1d.contiguous(), b_in)
            return loss, True
        except Exception:
            pass

    logits = F.linear(hidden_states_2d, lm_head_weight, lm_head_bias)
    loss = F.cross_entropy(logits.float(), target_ids_1d, ignore_index=ignore_index, reduction=reduction)
    return loss, False
