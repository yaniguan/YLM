"""<vec> target/slot alignment invariants and 4D-mask guards for YLMCausalLM.forward."""
import pytest
import torch

from src.tasks.common import Example, Seg, collate, model_inputs, seed_everything
from src.tasks.packing import build_block_causal_mask
from src.tasks.tokenizer import VEC_TOKEN, CharTokenizer
from src.ylm_lm import YLMCausalLM
from tests.test_lm_vec_readout import make_vec_cfg, water_geom


def _model(tok, vec_readout=True):
    seed_everything(0)
    cfg = make_vec_cfg("xattnA", tok)
    cfg.vec_readout = vec_readout
    model = YLMCausalLM(cfg).eval()
    for adapter in model.adapters:
        adapter.gate.data.fill_(0.5)
    return model


def _batch(tok, n_vecs, max_len=40):
    exs = [Example([Seg(f"q{i}="), Seg(VEC_TOKEN * k, "answer")] if k else [Seg(f"q{i}=1")], water_geom())
           for i, k in enumerate(n_vecs)]
    return collate(exs, tok, max_len, loss_kinds=["answer"])


def _counts(batch, tok):
    return ((batch["input_ids"] == tok.vec_id) & batch["attention_mask"].bool()).sum(1).tolist()


def test_per_row_targets_with_uneven_counts_are_ambiguous():
    tok = CharTokenizer()
    model, batch = _model(tok), _batch(tok, [2, 0, 1])
    assert _counts(batch, tok) == [2, 0, 1]
    with torch.no_grad(), pytest.raises(ValueError, match="ambiguous vec_targets"):
        model(**model_inputs(batch), vec_targets=torch.randn(3, 3))
    # The same flat targets are accepted once the per-row counts are stated explicitly.
    with torch.no_grad():
        out = model(**model_inputs(batch), vec_targets=torch.randn(3, 3), vec_counts=[2, 0, 1])
    assert torch.isfinite(out["vec_loss"])
    with torch.no_grad(), pytest.raises(ValueError, match="row 0"):
        model(**model_inputs(batch), vec_targets=torch.randn(3, 3), vec_counts=[1, 1, 1])


def test_list_targets_match_dense_and_flat_forms():
    tok = CharTokenizer()
    model, batch = _model(tok), _batch(tok, [2, 0, 1])
    rows = [torch.randn(2, 3), torch.zeros(0, 3), torch.randn(1, 3)]
    active = (batch["input_ids"] == tok.vec_id) & batch["attention_mask"].bool()
    dense = torch.zeros(*batch["input_ids"].shape, 3)
    dense[active] = torch.cat(rows)
    with torch.no_grad():
        loss_list = model(**model_inputs(batch), vec_targets=rows)["vec_loss"]
        loss_dense = model(**model_inputs(batch), vec_targets=dense)["vec_loss"]
        loss_flat = model(**model_inputs(batch), vec_targets=torch.cat(rows), vec_counts=[2, 0, 1])["vec_loss"]
    torch.testing.assert_close(loss_list, loss_dense)
    torch.testing.assert_close(loss_flat, loss_dense)
    with torch.no_grad(), pytest.raises(ValueError, match="row 2 has 1 active"):
        model(**model_inputs(batch), vec_targets=[rows[0], rows[1], torch.randn(2, 3)])
    with torch.no_grad(), pytest.raises(ValueError, match="2 rows for batch size 3"):
        model(**model_inputs(batch), vec_targets=rows[:2])


def test_one_vec_per_row_targets_unchanged():
    tok = CharTokenizer()
    model, batch = _model(tok), _batch(tok, [1, 1])
    vt = torch.randn(2, 3)
    with torch.no_grad():
        out = model(**model_inputs(batch), vec_targets=vt)
    expected = (out["vec_all"][out["vec_mask"]] - vt).square().mean()
    torch.testing.assert_close(out["vec_loss"], expected)


def test_truncated_vec_names_the_row():
    tok = CharTokenizer()
    model = _model(tok)
    long_prompt = "x" * 30
    exs = [Example([Seg("a="), Seg(VEC_TOKEN, "answer")], water_geom()),
           Example([Seg(long_prompt), Seg(VEC_TOKEN, "answer")], water_geom()),
           Example([Seg("c="), Seg(VEC_TOKEN, "answer")], water_geom())]
    batch = collate(exs, tok, 20, loss_kinds=["answer"])
    assert _counts(batch, tok) == [1, 0, 1]
    with torch.no_grad(), pytest.raises(ValueError, match=r"row 1 has 0 active <vec>.*truncated"):
        model(**model_inputs(batch), vec_targets=torch.randn(3, 3))


def _packed_inputs(batch):
    seg = torch.where(batch["attention_mask"].bool(), 0, -1)
    mi = model_inputs(batch)
    mi["attention_mask"] = build_block_causal_mask(seg)
    mi["position_ids"] = (batch["attention_mask"].cumsum(-1) - 1).clamp(min=0)
    return mi


@pytest.mark.parametrize("vec_readout", [False, True])
def test_xattn_rejects_4d_packed_mask(vec_readout):
    tok = CharTokenizer()
    model, batch = _model(tok, vec_readout), _batch(tok, [1, 1])
    with torch.no_grad(), pytest.raises(ValueError, match="xattnA mode does not support pre-built 4D"):
        model(**_packed_inputs(batch))


def test_4d_mask_requires_position_ids():
    tok = CharTokenizer()
    seed_everything(0)
    cfg = make_vec_cfg("text", tok)
    cfg.vec_readout = False
    model = YLMCausalLM(cfg).eval()
    batch = _batch(tok, [1, 0])
    mi = _packed_inputs(batch)
    pos = mi.pop("position_ids")
    with torch.no_grad(), pytest.raises(ValueError, match="require explicit position_ids"):
        model(**mi)
    with torch.no_grad():
        out_4d = model(**mi, position_ids=pos)["logits"]
        out_2d = model(**model_inputs(batch))["logits"]
    valid = batch["attention_mask"].bool()
    torch.testing.assert_close(out_4d[valid], out_2d[valid])
