"""Offline CPU unit tests for `src/tasks/packing.py` extensions and `lab/protocol_packing_study.py`."""
from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from lab import protocol_packing_study as pps
from src.tasks.packing import (
    PACKING_ARMS,
    build_arm_epoch_steps,
    collate_padded_sequences,
    first_fit_decreasing_bins,
    optimized_best_fit_decreasing_bins,
    pack_token_sequences,
    packed_sft_loss,
    padded_sft_loss,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _tiny_qwen(seed: int = 0) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    return Qwen2ForCausalLM(cfg).eval()


def test_six_arms_waste_ordering_and_obfd_tightness():
    assert len(PACKING_ARMS) == 6
    # Skewed distribution where OBFD packs tighter than FFD: 20, into cap=10 -> e.g. [6, 6, 5, 5, 4, 4] in cap=10:
    # FFD: [6,4]=10, [6,4]=10, [5,5]=10 (3 bins); try [7, 5, 5, 4, 3, 3, 3] in cap=10:
    # FFD: [7, 3]=10, [5, 5]=10, [4, 3, 3]=10; try [6, 5, 5, 4, 4, 3, 3] in cap=10:
    lens = [6, 5, 5, 4, 4, 3, 3]
    obfd = optimized_best_fit_decreasing_bins(lens, max_tokens=10)
    ffd = first_fit_decreasing_bins(lens, max_tokens=10)
    assert len(obfd) <= len(ffd)
    assert sorted(i for b in obfd for i in b) == list(range(len(lens)))

    # Skewed protocol sequence lengths: mix of short (~24 tok) and long (~180 tok)
    seqs = []
    for i in range(24):
        L = 180 if (i % 6 == 0) else (24 + (i % 4) * 6)
        seqs.append({"input_ids": [3 + ((i + j) % 100) for j in range(L)], "completion_mask": [0.0] * (L - 4) + [1.0] * 4})

    waste = {}
    for arm in PACKING_ARMS:
        steps = build_arm_epoch_steps(
            seqs, arm=arm, seed=0, epoch=0, micro_batch_size=4, target_protocols_per_step=8, max_seq_len=256, pack_seq_len=512
        )
        act = sum(mb["active_tokens"] for st in steps for mb in st)
        alloc = sum(mb["allocated_tokens"] for st in steps for mb in st)
        assert act == sum(len(s["input_ids"]) for s in seqs)
        waste[arm] = 1.0 - act / alloc

    assert waste["naive_global_pad"] >= waste["naive_dynamic_pad"]
    assert waste["naive_dynamic_pad"] > waste["length_bucketed_pad"]
    assert waste["protocol_pack_seq_norm"] <= waste["naive_global_pad"]
    assert waste["protocol_pack_seq_norm"] == waste["protocol_pack_tok_norm"]


def test_naive_concat_unmasked_leaks_while_protocol_pack_is_strictly_isolated():
    model = _tiny_qwen(seed=7)
    s0_a = {"input_ids": [1, 10, 11, 12, 13, 2], "completion_mask": [0, 0, 1, 1, 1, 1]}
    s0_b = {"input_ids": [1, 91, 92, 93, 94, 2], "completion_mask": [0, 0, 1, 1, 1, 1]}
    s1 = {"input_ids": [1, 30, 31, 32, 2], "completion_mask": [0, 0, 1, 1, 1]}

    # 1. `protocol_pack_*` (block_diagonal_mask=True, reset_position_ids=True): s1 logits are invariant to s0!
    b_iso_a = pack_token_sequences([s0_a, s1], max_tokens=32, strategy="sequential", reset_position_ids=True, block_diagonal_mask=True)
    b_iso_b = pack_token_sequences([s0_b, s1], max_tokens=32, strategy="sequential", reset_position_ids=True, block_diagonal_mask=True)
    with torch.no_grad():
        out_iso_a = model(input_ids=b_iso_a["input_ids"], attention_mask=b_iso_a["attention_mask_4d"], position_ids=b_iso_a["position_ids"]).logits
        out_iso_b = model(input_ids=b_iso_b["input_ids"], attention_mask=b_iso_b["attention_mask_4d"], position_ids=b_iso_b["position_ids"]).logits
        s1_mask = b_iso_a["segment_ids"][0] == 1
        assert torch.allclose(out_iso_a[0, s1_mask], out_iso_b[0, s1_mask], atol=1e-6)

    # 2. `naive_concat_unmasked` (block_diagonal_mask=False, reset_position_ids=False): s0 leaks into s1!
    b_unm_a = pack_token_sequences([s0_a, s1], max_tokens=32, strategy="sequential", reset_position_ids=False, block_diagonal_mask=False)
    b_unm_b = pack_token_sequences([s0_b, s1], max_tokens=32, strategy="sequential", reset_position_ids=False, block_diagonal_mask=False)
    with torch.no_grad():
        out_unm_a = model(input_ids=b_unm_a["input_ids"], attention_mask=b_unm_a["attention_mask_4d"], position_ids=b_unm_a["position_ids"]).logits
        out_unm_b = model(input_ids=b_unm_b["input_ids"], attention_mask=b_unm_b["attention_mask_4d"], position_ids=b_unm_b["position_ids"]).logits
        assert float((out_unm_a[0, s1_mask] - out_unm_b[0, s1_mask]).abs().max().item()) > 1e-4


def test_protocol_pack_seq_norm_equal_weights_short_and_long_completions():
    model = _tiny_qwen(seed=11)
    short_item = {"input_ids": [1, 15, 16, 2], "completion_mask": [0.0, 0.0, 1.0, 1.0]}  # 2 target tokens
    long_item = {
        "input_ids": [1, 20, 21] + [30 + (k % 40) for k in range(30)] + [2],
        "completion_mask": [0.0, 0.0, 0.0] + [1.0] * 31,  # 31 target tokens
    }

    padded = collate_padded_sequences([short_item, long_item], pad_token_id=0, max_seq_len=64)
    packed = pack_token_sequences([short_item, long_item], max_tokens=64, pad_token_id=0, strategy="obfd")

    with torch.no_grad():
        loss_pad_seq, _ = padded_sft_loss(model, padded, token_level=False)
        loss_pack_seq_liger, _ = packed_sft_loss(model, packed, use_liger_ce=True, token_level=False)
        loss_pack_seq_plain, _ = packed_sft_loss(model, packed, use_liger_ce=False, token_level=False)
        loss_pack_tok, _ = packed_sft_loss(model, packed, use_liger_ce=True, token_level=True)

        assert torch.allclose(loss_pad_seq, loss_pack_seq_liger, atol=1e-5)
        assert torch.allclose(loss_pack_seq_liger, loss_pack_seq_plain, atol=1e-6)
        assert not torch.allclose(loss_pack_seq_liger, loss_pack_tok, atol=1e-4)

    # Verify gradients flow cleanly through the `use_liger_ce=True, token_level=False` path
    model_g = _tiny_qwen(seed=11).train()
    loss_g, _ = packed_sft_loss(model_g, packed, use_liger_ce=True, token_level=False)
    loss_g.backward()
    assert model_g.lm_head.weight.grad is not None
    assert float(model_g.lm_head.weight.grad.abs().sum().item()) > 0.0


def test_all_protocol_splits_are_disjoint_and_smoke_study_runs_end_to_end(tmp_path: Path):
    bundles = pps.build_all_protocol_bundles(smoke=True)
    assert bundles["audits"]["seq_arm"]["overlap_train_val"] == 0
    assert bundles["audits"]["seq_arm"]["overlap_train_test"] == 0
    assert bundles["audits"]["seq_arm"]["overlap_val_test"] == 0
    assert bundles["audits"]["protocol_factors"]["group_overlap"] == 0

    for s_name, sp in bundles["suites"].items():
        tr_ids = {r["id"] for r in sp["train"]}
        va_ids = {r["id"] for r in sp["val"]}
        assert tr_ids.isdisjoint(va_ids), s_name
        assert all(not i.startswith("labbench:") for i in tr_ids | va_ids)

    out_json = tmp_path / "smoke_pack.json"
    out_md = tmp_path / "smoke_pack.md"
    rc = pps.main([
        "--mode", "smoke_cpu",
        "--scratch-dir", str(tmp_path / "scratch"),
        "--out-json", str(out_json),
        "--out-md", str(out_md),
    ])
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["status"] == "SMOKE_CPU"
    exp = data["experiments"]["smoke_pooled_all_protocols"]
    assert set(exp["arms"].keys()) == set(PACKING_ARMS)
    for arm in PACKING_ARMS:
        assert exp["arms"][arm]["iso_epoch"]["perf"]["real_tok_per_s"]["mean"] > 0.0
        assert exp["arms"][arm]["iso_wall_clock"]["perf"]["real_tok_per_s"]["mean"] > 0.0
    assert out_md.exists() and "protocol_pack_seq_norm" in out_md.read_text(encoding="utf-8")


def test_committed_gpu_results_when_present():
    res_json = REPO_ROOT / "lab" / "results" / "protocol_packing_vs_padding.json"
    res_md = REPO_ROOT / "lab" / "results" / "protocol_packing_vs_padding.md"
    if not res_json.exists():
        return
    assert res_md.exists()
    raw_json = res_json.read_text(encoding="utf-8")
    raw_md = res_md.read_text(encoding="utf-8")
    # Zero CJK characters
    cjk_re = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
    assert not cjk_re.search(raw_json)
    assert not cjk_re.search(raw_md)

    data = json.loads(raw_json)
    assert data["status"] == "MEASURED"
    assert data["config"]["seeds"] == [0, 1, 2]
    assert set(data["config"]["arms"]) == set(PACKING_ARMS)
    assert "qwen3_0p6b_pooled_all_protocols" in data["experiments"]
    assert "qwen3_1p7b_pooled_all_protocols" in data["experiments"]
