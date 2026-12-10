from __future__ import annotations

import json

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.tasks.packing import (
    flat_varlen_metadata,
    pack_token_sequences,
    segment_leakage,
    validate_packed_isolation,
)
from src.tasks.protocol_trajectory_pack import (
    DensityFilter,
    build_from_corpus,
    documents_to_items,
    select_documents,
)


def _tiny_qwen(seed: int = 0) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                      bos_token_id=1, eos_token_id=2, pad_token_id=0)
    model = Qwen2ForCausalLM(cfg)
    model.config._attn_implementation = "eager"
    return model


def _seq(ids):
    return {"input_ids": ids, "completion_mask": [1.0] * len(ids)}


A1 = [1, 10, 11, 12, 13, 14, 15, 2]
A2 = [1, 90, 91, 92, 93, 94, 95, 2]  # protocol A changed, same length
B = [1, 30, 31, 32, 33, 2]
C = [1, 50, 51, 52, 2]


def test_changing_protocol_a_gives_zero_logit_and_gradient_change_in_b():
    model = _tiny_qwen(3)
    pa = pack_token_sequences([_seq(A1), _seq(B), _seq(C)], max_tokens=32, strategy="sequential")
    pb = pack_token_sequences([_seq(A2), _seq(B), _seq(C)], max_tokens=32, strategy="sequential")
    assert validate_packed_isolation(pa) == [] and validate_packed_isolation(pb) == []
    iso = segment_leakage(model, pa, pb, probe_segment=1)
    assert iso["max_logit_diff"] == 0.0 or iso["max_logit_diff"] < 1e-6
    assert iso["max_grad_diff"] == 0.0 or iso["max_grad_diff"] < 1e-7

    # Negative control: without the mask and position reset, A leaks into B.
    ua = pack_token_sequences([_seq(A1), _seq(B)], max_tokens=32, strategy="sequential",
                              reset_position_ids=False, block_diagonal_mask=False)
    ub = pack_token_sequences([_seq(A2), _seq(B)], max_tokens=32, strategy="sequential",
                              reset_position_ids=False, block_diagonal_mask=False)
    leak = segment_leakage(model, ua, ub, probe_segment=1)
    assert leak["max_logit_diff"] > 1e-4 and leak["max_grad_diff"] > 1e-6


def test_packed_logits_equal_standalone_logits():
    model = _tiny_qwen(5).eval()
    seqs = [A1, B, C]
    packed = pack_token_sequences([_seq(s) for s in seqs], max_tokens=32, strategy="sequential", pad_to_max_tokens=True)
    with torch.no_grad():
        out = model(input_ids=packed["input_ids"], attention_mask=packed["attention_mask_4d"],
                    position_ids=packed["position_ids"]).logits
        for i, s in enumerate(seqs):
            alone = model(input_ids=torch.tensor([s])).logits[0]
            got = out[0, packed["segment_ids"][0] == i]
            assert torch.allclose(got, alone, atol=1e-5)


def test_flat_varlen_metadata_and_validator_catch_violations():
    packed = pack_token_sequences([_seq(A1), _seq(B), _seq(C), _seq(B)], max_tokens=16, strategy="ffd", pad_to_max_tokens=True)
    meta = flat_varlen_metadata(packed)
    cu = meta["cu_seqlens"].tolist()
    assert meta["cu_seqlens"].dtype == torch.int32
    assert cu[0] == 0 and cu[-1] == packed["input_ids"].numel()
    assert all(b > a for a, b in zip(cu[:-1], cu[1:]))
    assert meta["max_seqlen"] == max(b - a for a, b in zip(cu[:-1], cu[1:]))
    # every real segment start in the flat stream has position 0
    width = packed["input_ids"].shape[1]
    for r, row_cu in enumerate(packed["cu_seqlens"]):
        for start in row_cu.tolist()[:-1]:
            assert start + r * width in cu
            assert int(meta["position_ids"][0, r * width + start]) == 0

    broken = dict(packed)
    broken["position_ids"] = torch.arange(width).repeat(packed["input_ids"].shape[0], 1)
    broken["attention_mask_4d"] = torch.zeros_like(packed["attention_mask_4d"])
    errs = validate_packed_isolation(broken)
    assert any("position_ids" in e for e in errs) and any("attention_mask_4d" in e for e in errs)


def _corpus(tmp_path):
    protos = [
        {"protocol_id": "p1", "clean_steps": ["Add 50 uL buffer.", "Incubate 10 min at 37 C."],
         "enriched_steps": ["[implicit] pick up fresh tip", "Add 50 uL buffer.", "Incubate 10 min at 37 C."],
         "density": {"density_score": 80.0, "actions_per_1k": 60.0, "flags": []}},
        {"protocol_id": "p2", "clean_steps": ["Centrifuge 5 min at 500 x g.", "Remove the supernatant."],
         "density": {"density_score": 70.0, "actions_per_1k": 50.0, "flags": ["low_quantity_density"]}},
        {"protocol_id": "p3", "clean_steps": ["Note that the kit is great.", "Enjoy."],
         "density": {"density_score": 5.0, "actions_per_1k": 3.0, "flags": ["filler_heavy"]}},
    ]
    trajs = [
        {"schema": "protocol-trajectory/v1", "trajectory_id": "t1", "protocol_ids": ["p1", "p2"],
         "events": [{"t_start": 0, "t_end": 20, "protocol_id": "p1", "op_index": 0, "kind": "active", "resource": "arm",
                     "text": "Add 50 uL buffer.", "pad_class": None},
                    {"t_start": 20, "t_end": 320, "protocol_id": "p2", "op_index": 0, "kind": "hold", "resource": "centrifuge",
                     "text": "Centrifuge", "pad_class": "ramp"}]},
        {"schema": "protocol-trajectory/v1", "trajectory_id": "t2", "protocol_ids": ["p1", "p3"], "events": [], "text": "x"},
    ]
    (tmp_path / "protocols.jsonl").write_text("\n".join(json.dumps(r) for r in protos))
    (tmp_path / "trajectories.jsonl").write_text("\n".join(json.dumps(r) for r in trajs))
    return protos, trajs


def _encode(text: str) -> list[int]:
    return [1] + [3 + (sum(map(ord, w)) % 120) for w in text.split()] + [2]


def test_density_filter_drops_filler_and_trajectories_with_dropped_members(tmp_path):
    protos, trajs = _corpus(tmp_path)
    docs = select_documents(protos, trajs, density_filter=DensityFilter())
    keys = [d["key"] for d in docs.documents]
    assert keys == ["protocol:p1", "protocol:p2", "trajectory:t1"]
    assert docs.dropped == {"filler_heavy": 1, "trajectory_member_dropped": 1}
    assert "[implicit] pick up fresh tip" in docs.documents[0]["text"]
    assert "pad=ramp" in docs.documents[2]["text"]

    items = documents_to_items(docs.documents, _encode, max_tokens=8)
    assert all(len(it["input_ids"]) <= 8 for it in items)
    assert sum(len(it["input_ids"]) for it in items) >= sum(len(_encode(d["text"])) for d in docs.documents) - len(items)


def test_build_from_corpus_is_isolated_end_to_end(tmp_path):
    _corpus(tmp_path)
    batch = build_from_corpus(tmp_path, _encode, max_tokens=24)
    assert validate_packed_isolation(batch) == []
    assert batch["dropped"]["filler_heavy"] == 1
    assert len(batch["segment_keys"]) == batch["n_samples"]
    assert batch["varlen"]["cu_seqlens"][-1] == batch["input_ids"].numel()


def test_iter_packed_batches_bins_globally_and_stays_isolated(tmp_path):
    from src.tasks.protocol_trajectory_pack import corpus_items, iter_packed_batches

    _corpus(tmp_path)
    items, stats = corpus_items(tmp_path, _encode, max_tokens=16)
    assert stats["n_documents"] == 3 and stats["n_trajectory_documents"] == 1
    batches = list(iter_packed_batches(items, max_tokens=16, rows_per_batch=2))
    assert sum(b["n_packed_rows"] for b in batches) == stats["rows"]
    assert sorted(k for b in batches for k in b["segment_keys"]) == sorted(it["key"] for it in items)
    for b in batches:
        assert b["input_ids"].shape[1] == 16
        assert validate_packed_isolation(b) == []
