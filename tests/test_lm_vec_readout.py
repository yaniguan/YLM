"""Tests for <vec> O(3)-equivariant readout on YLMCausalLM."""
import numpy as np
import pytest
import torch
from e3nn import o3

from src.ylm_lm import YLMConfig, YLMCausalLM
from src.tasks.common import Example, Seg, collate, decode_with_vectors, model_inputs, seed_everything
from src.tasks.conformers import single_geometry
from src.tasks.tokenizer import CharTokenizer, VEC_TOKEN


def water_geom():
    return single_geometry([8, 1, 1], [[0.0, 0.0, 0.0], [1.4, 0.2, 0.0], [-0.4, 1.3, 0.1]])


def make_vec_cfg(mode="xattnA", tok=None, **kw):
    tok = tok or CharTokenizer()
    return YLMConfig(
        mode=mode, vocab_size=tok.vocab_size, bos_token_id=tok.bos_id, eos_token_id=tok.eos_id,
        n_layer=2, n_embd=16, n_head=2, n_positions=96, key_dim=8,
        cross_irreps="2x0e + 2x1o + 1x1e + 1x2e",
        vec_readout=True, vec_token_id=tok.vec_id, **kw,
    )


def test_tokenizer_encodes_single_vec_token_and_preserves_specials():
    tok = CharTokenizer()
    ids = tok.encode(f"F={VEC_TOKEN}", "other")
    assert ids[-1] == tok.vec_id
    assert tok.decode(ids) == f"F={VEC_TOKEN}"
    assert (tok.pad_id, tok.bos_id, tok.eos_id, tok.unk_id) == (0, 1, 2, 3)


def test_vec_readout_rejected_without_xattn_stream():
    tok = CharTokenizer()
    for bad in ("text", "prefix"):
        with pytest.raises(ValueError, match="vec_readout"):
            YLMCausalLM(make_vec_cfg(bad, tok))


@pytest.mark.parametrize("mode", ["xattnA", "xattnB", "xattnC"])
@pytest.mark.parametrize("reflection", [False, True])
def test_logits_stay_invariant_while_vec_rotates_o3(mode, reflection):
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        seed_everything(7)
        tok = CharTokenizer()
        model = YLMCausalLM(make_vec_cfg(mode, tok)).double().eval()
        for adapter in model.adapters:
            adapter.gate.data.fill_(0.6)
        geom = water_geom()
        R = (-o3.rand_matrix() if reflection else o3.rand_matrix()).double()
        moved = dict(geom, pos=np.asarray(geom["pos"], dtype=np.float64) @ R.numpy().T + [3.0, -2.0, 1.5])

        ex_a = Example([Seg("force on O="), Seg(VEC_TOKEN, "answer")], geom)
        ex_b = Example([Seg("force on O="), Seg(VEC_TOKEN, "answer")], moved)
        ba = collate([ex_a], tok, 40, loss_kinds=["answer"], dtype=torch.float64)
        bb = collate([ex_b], tok, 40, loss_kinds=["answer"], dtype=torch.float64)

        target = torch.tensor([[0.25, -0.4, 0.15]], dtype=torch.float64)
        out_a = model(**model_inputs(ba), vec_targets=target)
        out_b = model(**model_inputs(bb), vec_targets=target @ R.T)

        # Text logits and combined LM + equivariant vector MSE loss remain O(3)-invariant.
        torch.testing.assert_close(out_a["logits"], out_b["logits"], atol=1e-7, rtol=1e-7)
        torch.testing.assert_close(out_b["vec"], out_a["vec"] @ R.T, atol=1e-7, rtol=1e-7)
        torch.testing.assert_close(out_a["vec_loss"], out_b["vec_loss"], atol=1e-7, rtol=1e-7)
        torch.testing.assert_close(out_a["loss"], out_b["loss"], atol=1e-7, rtol=1e-7)
    finally:
        torch.set_default_dtype(previous)


def test_joint_loss_gradients_and_decode_with_vectors():
    seed_everything(15)
    tok = CharTokenizer()
    model = YLMCausalLM(make_vec_cfg("xattnA", tok))
    for adapter in model.adapters:
        adapter.gate.data.fill_(0.5)
    geom = water_geom()
    ex = Example([Seg("dipole="), Seg(VEC_TOKEN, "answer")], geom)
    batch = collate([ex], tok, 32, loss_kinds=["answer"])
    target = torch.tensor([[0.1, -0.2, 0.3]])
    out = model(**model_inputs(batch), vec_targets=target)
    out["loss"].backward()
    for p in [model.vec_head.weight, model.vec_gate.weight, model.adapters[0].cross.v.weight]:
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0

    # Force greedy decoding to emit <vec> while keeping token embeddings and hidden states intact.
    forced_head = torch.nn.Linear(model.cfg.n_embd, tok.vocab_size, bias=True)
    with torch.no_grad():
        forced_head.weight.zero_()
        forced_head.bias.zero_()
        forced_head.bias[tok.vec_id] = 50.0
    model.lm.set_output_embeddings(forced_head)

    R = -o3.rand_matrix().float()
    moved = dict(geom, pos=np.asarray(geom["pos"], dtype=np.float32) @ R.numpy().T)
    p1 = [Example([Seg("dipole=")], geom)]
    p2 = [Example([Seg("dipole=")], moved)]
    d1 = decode_with_vectors(model, tok, p1, max_new=1)[0]
    d2 = decode_with_vectors(model, tok, p2, max_new=1)[0]
    assert d1["text"] == VEC_TOKEN and d2["text"] == VEC_TOKEN
    v1 = torch.tensor(d1["vectors"][0])
    v2 = torch.tensor(d2["vectors"][0])
    assert v1.norm() > 1e-4
    torch.testing.assert_close(v2, v1 @ R.T, atol=2e-5, rtol=2e-5)


def test_hf_tokenizer_decode_preserves_vec_token_while_stripping_other_specials():
    from src.tasks.tokenizer import HFTokenizer

    class _DummyBackendTok:
        eos_token_id = 2
        bos_token_id = 1
        pad_token_id = 0

        def __len__(self):
            return 10

        def decode(self, ids, skip_special_tokens=True):
            vocab = {4: " -> dipole ", 5: " Debye"}
            return "".join(vocab.get(i, "") for i in ids if not (skip_special_tokens and i in (0, 1, 2, 9)))

    hf_tok = HFTokenizer.__new__(HFTokenizer)
    hf_tok.tok = _DummyBackendTok()
    hf_tok.vec_id = 9
    hf_tok.eos_id = 2
    hf_tok.bos_id = 1
    hf_tok.pad_id = 0
    assert hf_tok.decode([1, 4, 9, 5, 2, 0]) == f" -> dipole {VEC_TOKEN} Debye"


def test_sparse_lm_loss_matches_dense_loss_and_gradients_and_atom_preds():
    seed_everything(23)
    tok = CharTokenizer()
    model_dense = YLMCausalLM(make_vec_cfg("xattnC", tok, c_tp_mode="channelwise"))
    for adapter in model_dense.adapters:
        adapter.gate.data.fill_(0.4)
    import copy
    model_sparse = copy.deepcopy(model_dense)

    geom = water_geom()
    exs = [
        Example([Seg("force on H="), Seg(f"{VEC_TOKEN} eV/A", "answer")], geom),
        Example([Seg("dipole="), Seg(f"{VEC_TOKEN} D", "answer")], geom),
    ]
    batch = collate(exs, tok, 40, loss_kinds=["answer"])
    vt = torch.tensor([[0.2, -0.1, 0.3], [-0.4, 0.2, 0.1]])

    seed_everything(99)
    out_d = model_dense(**model_inputs(batch), vec_targets=vt, output_routing=True, sparse_lm_loss=False)
    seed_everything(99)
    out_s = model_sparse(**model_inputs(batch), vec_targets=vt, output_routing=True, sparse_lm_loss=True)
    torch.testing.assert_close(out_s["loss"], out_d["loss"], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(out_s["atom_attention"], out_d["atom_attention"], atol=1e-6, rtol=1e-6)

    out_d["loss"].backward()
    out_s["loss"].backward()
    for (_, pd), (_, ps) in zip(model_dense.named_parameters(), model_sparse.named_parameters()):
        if pd.grad is not None or ps.grad is not None:
            torch.testing.assert_close(ps.grad, pd.grad, atol=1e-5, rtol=1e-5)

    forced_head = torch.nn.Linear(model_dense.cfg.n_embd, tok.vocab_size, bias=True)
    with torch.no_grad():
        forced_head.weight.zero_()
        forced_head.bias.zero_()
        forced_head.bias[tok.vec_id] = 50.0
    model_dense.lm.set_output_embeddings(forced_head)
    dec = decode_with_vectors(model_dense, tok, [Example([Seg("force=")], geom)], max_new=1)[0]
    assert len(dec["atom_preds"]) == 1 and 0 <= dec["atom_preds"][0] < 3


