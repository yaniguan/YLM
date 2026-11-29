"""Offline CPU unit tests for Sequence Packing + Liger fallback (#70) and Colocated GRPO Profiling (#69)."""
from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from lab import profile_colocated_grpo as pcg, profile_packing_liger as ppl
from src.tasks.common import Example, Seg, train_lm
from src.tasks.liger_kernels import apply_liger_kernels, fused_linear_cross_entropy
from src.tasks.packing import (
    build_block_causal_mask,
    pack_dpo_pairs,
    pack_token_sequences,
    packed_dpo_step_loss,
    packed_sequence_logprobs,
    packed_sft_loss,
)
from src.tasks.sft import PreferencePair, train_dpo
from src.tasks.tokenizer import CharTokenizer
from src.ylm_lm import YLMCausalLM, YLMConfig


def _tiny_qwen():
    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    return Qwen2ForCausalLM(cfg).eval()


def test_packed_forward_has_zero_cross_sample_leakage_and_isolated_gradients():
    model = _tiny_qwen()
    s0 = {"input_ids": [1, 10, 11, 12, 2], "completion_mask": [0, 0, 1, 1, 1]}
    s1 = {"input_ids": [1, 21, 22, 2], "completion_mask": [0, 1, 1, 1]}
    s2 = {"input_ids": [1, 31, 32, 33, 34, 2], "completion_mask": [0, 0, 0, 1, 1, 1]}

    packed = pack_token_sequences([s0, s1, s2], max_tokens=32, pad_token_id=0)
    assert packed["n_packed_rows"] == 1
    assert packed["active_tokens"] == 15
    assert packed["padded_equiv_tokens"] == 18

    # 1. Exact forward logits & sequence log-probs match individual unpacked runs
    with torch.no_grad():
        seq_lp_packed = packed_sequence_logprobs(model, packed)
        individual_lps = []
        for s in (s0, s1, s2):
            ids_t = torch.tensor([s["input_ids"]], dtype=torch.long)
            logits = model(input_ids=ids_t).logits
            lp = torch.log_softmax(logits[:, :-1, :].float(), dim=-1)
            tok_lp = lp.gather(-1, ids_t[:, 1:].unsqueeze(-1)).squeeze(-1)
            cm_shift = torch.tensor(s["completion_mask"][1:], dtype=torch.float32)
            individual_lps.append(float((tok_lp[0] * cm_shift).sum().item()))
        assert torch.allclose(seq_lp_packed, torch.tensor(individual_lps), atol=1e-5)

    # 2. Corrupting sample 0's tokens must have ZERO effect on sample 1 or sample 2's log-probs or input-embedding grads!
    s0_mut = {"input_ids": [1, 99, 98, 97, 2], "completion_mask": [0, 0, 1, 1, 1]}
    packed_mut = pack_token_sequences([s0_mut, s1, s2], max_tokens=32, pad_token_id=0)
    with torch.no_grad():
        seq_lp_mut = packed_sequence_logprobs(model, packed_mut)
        assert not torch.allclose(seq_lp_packed[0], seq_lp_mut[0])
        assert torch.allclose(seq_lp_packed[1:], seq_lp_mut[1:], atol=1e-6)

    # 3. Backward gradient isolation: differentiating ONLY sample 2's log-prob puts zero gradient on sample 0/1 positions
    emb_layer = model.get_input_embeddings()
    inp_embeds = emb_layer(packed["input_ids"]).detach().requires_grad_(True)
    attn_4d = build_block_causal_mask(packed["segment_ids"], dtype=inp_embeds.dtype)
    out = model(inputs_embeds=inp_embeds, attention_mask=attn_4d, position_ids=packed["position_ids"], use_cache=False)
    logp = torch.log_softmax(out.logits[:, :-1, :].float(), dim=-1)
    tok_lp = logp.gather(-1, packed["input_ids"][:, 1:].unsqueeze(-1)).squeeze(-1)
    only_s2 = tok_lp * (packed["shift_segment_ids"] == 2).to(torch.float32)
    only_s2.sum().backward()

    grad_norms = inp_embeds.grad[0].norm(dim=-1)
    seg0 = packed["segment_ids"][0]
    assert float(grad_norms[seg0 == 2].sum()) > 0.0
    assert float(grad_norms[seg0 != 2].abs().max()) == 0.0


def test_packed_sft_and_dpo_match_unpacked_losses():
    model = _tiny_qwen()
    ref = _tiny_qwen()
    tok = ppl._load_model_and_tok("tiny_qwen2", torch.device("cpu"), torch.float32)[1]
    sft_seqs, dpo_pairs = ppl._synthetic_variable_protocol_batch(tok, n_samples=5, max_single_len=64)

    unpacked = ppl._pad_unpacked(sft_seqs, 0, torch.device("cpu"))
    packed = pack_token_sequences(sft_seqs, max_tokens=160, pad_token_id=0)
    with torch.no_grad():
        loss_u = ppl._unpacked_sft_loss(model, unpacked)
        loss_p, meta = packed_sft_loss(model, packed, use_liger_ce=True, token_level=True)
        assert meta["used_liger_ce"] is False  # CPU clean fallback
        assert torch.allclose(loss_u, loss_p, atol=1e-5)

        packed_dpo = pack_dpo_pairs(tok, dpo_pairs, max_length=64, max_tokens=160)
        dpo_loss_p, stats = packed_dpo_step_loss(model, ref, packed_dpo, beta=0.1)
        assert torch.isfinite(dpo_loss_p)
        assert 0.0 <= stats["preference_accuracy"] <= 1.0


def test_liger_fallback_on_cpu_and_ylm_packed_train_lm_dpo(tmp_path: Path):
    q = _tiny_qwen()
    status = apply_liger_kernels(q)
    assert status["applied"] is False

    h = torch.randn(6, 16, requires_grad=True)
    w = torch.randn(20, 16, requires_grad=True)
    t = torch.tensor([1, 2, -100, 4, 0, -100], dtype=torch.long)
    loss, used = fused_linear_cross_entropy(h, w, t, use_liger=True)
    assert used is False and torch.isfinite(loss)
    loss.backward()
    assert h.grad is not None and w.grad is not None

    # Verify YLMCausalLM text-mode train_lm and train_dpo with pack_sequences=True
    tok = CharTokenizer()
    cfg = YLMConfig(mode="text", lm="tiny", vocab_size=tok.vocab_size, bos_token_id=tok.bos_id, eos_token_id=tok.eos_id, n_layer=2, n_embd=32, n_head=4)
    ylm = YLMCausalLM(cfg)
    examples = [
        Example([Seg("Q: temp? A: "), Seg("37 C", "answer")]),
        Example([Seg("Q: spin speed? A: "), Seg("3000 rpm", "answer")]),
        Example([Seg("Q: buffer? A: "), Seg("PBS", "answer")]),
    ]
    st = train_lm(
        ylm, examples, tok, out_dir=str(tmp_path / "sft"), tokens_budget=80,
        batch_size=3, lr=1e-3, max_len=64, loss_kinds=["answer"], pack_sequences=True, use_liger=True,
    )
    assert st["step"] >= 1 and st["tokens"] >= 80

    pairs = [
        PreferencePair(
            Example([Seg("Q: temp? A: "), Seg("37 C", "answer")]),
            Example([Seg("Q: temp? A: "), Seg("99 C", "answer")]),
        ),
        PreferencePair(
            Example([Seg("Q: spin? A: "), Seg("3000 rpm", "answer")]),
            Example([Seg("Q: spin? A: "), Seg("0 rpm", "answer")]),
        ),
    ]
    ref_ylm = YLMCausalLM(cfg)
    ref_ylm.load_state_dict(ylm.state_dict())
    dpo_st = train_dpo(
        ylm, ref_ylm, pairs, tok, out_dir=str(tmp_path / "dpo"), tokens_budget=80,
        batch_size=2, max_len=64, lr=1e-4, pack_sequences=True, use_liger=True,
    )
    assert dpo_st["step"] >= 1


def test_colocated_grpo_and_packing_workloads_run_through_profile_gpu(monkeypatch):
    monkeypatch.setenv("YLM_COLOCATED_MODEL", "tiny_gpt2")
    monkeypatch.setenv("YLM_BENCH_MODEL", "tiny_qwen2")

    repo_root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("profile_gpu", repo_root / "scripts" / "profile_gpu.py")
    pg = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(pg)

    for wl in (
        "lab.profile_colocated_grpo:make_workload",
        "lab.profile_packing_liger:make_unpacked_sft",
        "lab.profile_packing_liger:make_packed_liger_sft",
        "lab.profile_packing_liger:make_packed_liger_dpo",
        "lab.profile_packing_liger:make_packed_liger_grpo",
    ):
        buf = io.StringIO()
        pg.run(pg.parse_args(["--device", "cpu", "--steps", "1", "--warmup", "1", "--workload", wl]), buf)
        recs = [json.loads(ln) for ln in buf.getvalue().strip().splitlines()]
        summary = recs[-1]
        assert summary["type"] == "summary" and summary["measured_steps"] == 1
        assert summary["items_per_s"] > 0

    assert set(pcg.STAGES) <= set(pcg.LAST_STAGE_REPORT["stage_ms_history"].keys())
