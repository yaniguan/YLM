"""Randomized property tests for bugs we fixed before.

Each test turns one fixed bug class into a rule that must always hold, then throws many
random and extreme inputs at the code. All randomness is seeded, so a failure message names
the seed and case index and can be replayed exactly.

Knobs (environment variables):
    STRESS_EXAMPLES  random cases per property (default 50; use 500 for a long local run)
    STRESS_SEED      base seed (default 20261201)

The bug catalog behind these tests is in docs/BUG_CLASSES.md.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch

import src  # noqa: F401  # allowlist e3nn constants before importing e3nn
from e3nn import o3

from src.attn_supervision import attention_supervision_loss, atom_hit_rate
from src.baselines import zero_vector_metrics
from src.irreps_to_text import IrrepsToText
from src.tasks.exposure import FIELDS, assert_no_group_leak, merge_exposure, training_groups
from src.tasks.packing import (
    collate_padded_sequences,
    first_fit_decreasing_bins,
    optimized_best_fit_decreasing_bins,
    pack_token_sequences,
    packed_sft_loss,
    padded_sft_loss,
    sequential_concat_bins,
)
from src.tensor_readout import check_quadrupole_matrix, quadrupole_error, quadrupole_loss, rotate_matrix, split_rows
from src.toolkit.probe import DEFAULT_QM9_TRAINED_ELEMENTS, _check_and_prepare_elements, _deterministic_token_states

REPO_ROOT = Path(__file__).resolve().parents[1]
N_EXAMPLES = max(1, int(os.environ.get("STRESS_EXAMPLES", "50")))
BASE_SEED = int(os.environ.get("STRESS_SEED", "20261201"))
F64 = torch.float64


def cases(name, n=None):
    """Yield (label, rng) pairs seeded from BASE_SEED, the property name and the case index."""
    n = N_EXAMPLES if n is None else max(1, int(n))
    for i in range(n):
        seed = (BASE_SEED * 1_000_003 + zlib.crc32(name.encode()) + i) % (2**63)
        yield f"{name}[case={i} seed={seed}]", np.random.default_rng(seed)


def rand_o3(rng):
    """Random orthogonal matrix; half of them are reflections (det = -1)."""
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))[None, :]
    if rng.random() < 0.5:
        q = -q
    return torch.as_tensor(q, dtype=F64)


def rand_traceless(rng, scale):
    a = rng.normal(size=(3, 3)) * scale
    a = 0.5 * (a + a.T)
    a -= np.eye(3) * np.trace(a) / 3.0
    return torch.as_tensor(a, dtype=F64)


# ---------------------------------------------------------------- splits (#20 / #21 tensor readout, issue #42)

def _train_quad_script():
    spec = importlib.util.spec_from_file_location("train_quad_prop", REPO_ROOT / "scripts" / "16_train_quad.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_quadrupole_splits_never_leak_unsplit_molecules(tmp_path):
    """Bug class: molecules with no question split silently used for training or test
    (16_train_quad.py fix in the tensor-readout PR #20 follow-up).

    Rule: every row lands in exactly one of train/val/test or is dropped; a row is in split S
    only if its molecule has question split S (test_heldout never counts); the dropped count
    equals the rows whose molecule has no train/val/test question; without a question file
    the mod-10 rule is used and nothing is dropped.
    Inputs: 0-80 random molecule ids (duplicates allowed) up to 10^6, question files that
    cover a random subset with random splits, extra test_heldout rows, and ids that only
    appear in test_heldout.
    """
    module = _train_quad_script()
    for label, rng in cases("quad_splits"):
        mols = rng.integers(0, 10**6, size=int(rng.integers(0, 81)))
        uniq = sorted(set(mols.tolist()))
        questions, truth = [], {}
        for m in uniq:
            r = rng.random()
            if r < 0.7:
                s = str(rng.choice(["train", "val", "test"]))
                truth[m] = s
                questions.append({"mol": int(m), "split": s})
            if r > 0.6:
                questions.append({"mol": int(m), "split": "test_heldout"})
        for _ in range(int(rng.integers(0, 5))):
            questions.append({"mol": int(rng.integers(10**6, 2 * 10**6)), "split": "train"})
        order = rng.permutation(len(questions))
        path = tmp_path / f"q_{label.split('seed=')[1].rstrip(']')}.json"
        path.write_text(json.dumps([questions[i] for i in order]))
        rows, dropped = module.splits_from_questions(torch.as_tensor(mols, dtype=torch.long), str(path))
        seen = set()
        for name, idx in rows.items():
            for r in idx.tolist():
                assert r not in seen, f"{label}: row {r} in two splits"
                seen.add(r)
                assert truth.get(int(mols[r])) == name, f"{label}: mol {mols[r]} in {name}"
        assert dropped == sum(1 for m in mols.tolist() if m not in truth), label
        assert len(seen) + dropped == len(mols), label
        rows2, dropped2 = module.splits_from_questions(torch.as_tensor(mols, dtype=torch.long), str(tmp_path / "missing.json"))
        assert dropped2 == 0, label
        ref = split_rows(torch.as_tensor(mols, dtype=torch.long))
        for name in ("train", "val", "test"):
            assert torch.equal(rows2[name], ref[name]), label


# ---------------------------------------------------------------- untrained elements (#121) and text fallback (#118)

def test_untrained_elements_warn_and_never_map_into_untrained_rows():
    """Bug class: untrained element rows (Li, S, P, Cl) used silently, or out-of-table Z
    remapped into other untrained rows (issue #121).

    Rule: if every Z is trained and inside the table, Z comes back unchanged with no warning;
    any untrained Z gives a warning that names each one as Sym(Z=z); Z below the table size is
    never changed; Z at or above the table size is mapped only to a trained row inside the
    table; strict mode raises ValueError naming the untrained elements.
    Inputs: 1-40 atoms with Z from 1 to 118, table sizes 10 and 100, the default QM9 element
    set and random trained sets that include carbon.
    """
    for label, rng in cases("untrained_elements", n=N_EXAMPLES * 2):
        n_elements = int(rng.choice([10, 100]))
        if rng.random() < 0.5:
            trained = list(DEFAULT_QM9_TRAINED_ELEMENTS)
        else:
            extra = rng.choice(np.arange(1, n_elements), size=int(rng.integers(0, 6)), replace=False).tolist()
            trained = sorted({6, *map(int, extra)})
        pool = trained if rng.random() < 0.3 else list(range(1, 119))
        z = np.asarray(rng.choice(pool, size=int(rng.integers(1, 41))), dtype=np.int64)
        mapped, warn = _check_and_prepare_elements(z, n_elements=n_elements, trained_elements=trained)
        untrained = sorted({int(x) for x in z if int(x) not in trained})
        if not untrained and int(z.max()) < n_elements:
            assert warn is None and np.array_equal(mapped, z), label
            continue
        assert warn is not None, label
        for u in untrained:
            assert f"(Z={u})" in warn, f"{label}: Z={u} not named in warning"
        in_table_trained = {t for t in trained if t < n_elements}
        for a, b in zip(z.tolist(), mapped.tolist()):
            if a < n_elements:
                assert a == b, f"{label}: in-table Z={a} was remapped to {b}"
            else:
                assert b in in_table_trained, f"{label}: Z={a} mapped to untrained row {b}"
        if untrained:
            with pytest.raises(ValueError, match=r"untrained element"):
                _check_and_prepare_elements(z, n_elements=n_elements, trained_elements=trained, strict_elements=True)


def test_text_encoder_never_silently_falls_back_to_hash_states(tmp_path, monkeypatch):
    """Bug class: the CLI probe silently swapped in hash text states when the text encoder
    was missing (issue #118).

    Rule: with no cached encoder and downloads off, loading any encoder name raises a
    RuntimeError that names the repo and the --allow-text-fallback flag; only with
    allow_text_fallback=True does it load, and then it is marked using_fallback; the hash
    states are deterministic, finite, unit-norm rows, one per token plus [CLS]/[SEP].
    Inputs: random repo names (org/name, odd characters, very long), random dims 1-512, and
    random questions with unicode, empty text and <vec> markers.
    """
    from src.toolkit.probe import _TextStateEncoder

    empty = tmp_path / "hf"
    empty.mkdir()
    for key, val in {"HF_HOME": str(empty), "HUGGINGFACE_HUB_CACHE": str(empty / "hub"),
                     "TRANSFORMERS_CACHE": str(empty / "tf"), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}.items():
        monkeypatch.setenv(key, val)
    chars = list("abcdefghijklmnopqrstuvwxyz0123456789-_.")
    for label, rng in cases("text_fallback", n=max(3, N_EXAMPLES // 5)):
        name = "".join(rng.choice(chars, size=int(rng.integers(1, 12)))) + "/" + "".join(rng.choice(chars, size=int(rng.integers(1, 40))))
        name = "x" + name.strip("./-_") + "y"
        dim = int(rng.integers(1, 513))
        with pytest.raises(RuntimeError) as err:
            _TextStateEncoder(name, dim)
        assert name in str(err.value) and "allow-text-fallback" in str(err.value), label
        enc = _TextStateEncoder(name, dim, allow_text_fallback=True)
        assert enc.using_fallback is True, label
        words = ["force", "on", "atom", "<vec>", "\u00e9t\u00e9", "?", "!", "C=O", "\u2192", ""]
        q = " ".join(str(w) for w in rng.choice(words, size=int(rng.integers(0, 12))))
        toks, states = enc.encode(q)
        toks2, states2 = _deterministic_token_states(q, dim)
        assert toks == toks2 and torch.equal(states, states2), label
        assert toks[0] == "[CLS]" and toks[-1] == "[SEP]" and states.shape == (len(toks), dim), label
        assert torch.isfinite(states).all() and torch.allclose(states.norm(dim=-1), torch.ones(len(toks)), atol=1e-4), label


# ---------------------------------------------------------------- packing (#70, PR #126)

def test_bin_packers_keep_every_sequence_once_and_respect_capacity():
    """Bug class: sequence packing dropping, duplicating or overfilling rows (#70, PR #126).

    Rule: FFD, best-fit decreasing and sequential packers place every sequence with length
    >= 1 exactly once, skip empty ones, never exceed max_tokens in a row, the sequential packer
    keeps arrival order, and a sequence longer than max_tokens raises ValueError.
    Inputs: 0-200 lengths from 0 to max_tokens (many 0s and many exactly max_tokens),
    max_tokens from 1 to 4096, and one over-long sequence in a share of the cases.
    """
    packers = (first_fit_decreasing_bins, optimized_best_fit_decreasing_bins, sequential_concat_bins)
    for label, rng in cases("bin_packers", n=N_EXAMPLES * 2):
        cap = int(rng.choice([1, 2, 7, rng.integers(1, 4097)]))
        n = int(rng.integers(0, 201))
        lens = rng.integers(0, cap + 1, size=n)
        lens[rng.random(n) < 0.1] = 0
        lens[rng.random(n) < 0.1] = cap
        lens = [int(x) for x in lens]
        for fn in packers:
            bins = fn(lens, cap)
            flat = [i for b in bins for i in b]
            assert sorted(flat) == [i for i, L in enumerate(lens) if L >= 1], f"{label} {fn.__name__}"
            assert all(sum(lens[i] for i in b) <= cap for b in bins), f"{label} {fn.__name__}"
            assert all(b for b in bins), label
            if fn is sequential_concat_bins:
                assert flat == sorted(flat), label
            if n:
                bad = list(lens)
                bad[int(rng.integers(n))] = cap + int(rng.integers(1, 100))
                with pytest.raises(ValueError):
                    fn(bad, cap)
        with pytest.raises(ValueError):
            first_fit_decreasing_bins(lens, int(rng.integers(-5, 1)))


def _rand_seqs(rng, n, max_len, min_len=2, vocab=(3, 120)):
    seqs = []
    for _ in range(n):
        L = int(rng.integers(min_len, max_len + 1))
        ids = [1] + [int(x) for x in rng.integers(vocab[0], vocab[1], size=L - 2)] + [2]
        cut = int(rng.integers(1, L))
        mask = [0] * cut + [1] * (L - cut)
        seqs.append({"input_ids": ids, "completion_mask": mask})
    return seqs


def test_packed_rows_rebuild_every_sequence_exactly():
    """Bug class: packing that mixes tokens across samples or keeps running position ids
    (#70, PR #126 naive_concat leak).

    Rule: for every packing strategy, reading the packed rows by segment id gives back each
    input sequence and completion mask exactly; position ids restart at 0 in every segment;
    the 4D mask lets a token see only earlier tokens of its own segment; active tokens equal
    the sum of lengths.
    Inputs: 1-25 sequences with lengths 2-60, strategies ffd/obfd/sequential, row widths from
    the longest sequence up to 160, random pad ids.
    """
    for label, rng in cases("pack_rebuild", n=max(5, N_EXAMPLES // 2)):
        seqs = _rand_seqs(rng, int(rng.integers(1, 26)), int(rng.integers(2, 61)))
        longest = max(len(s["input_ids"]) for s in seqs)
        cap = int(rng.integers(longest, max(longest, 160) + 1))
        strategy = str(rng.choice(["ffd", "obfd", "sequential"]))
        pad = int(rng.integers(0, 3))
        p = pack_token_sequences(seqs, max_tokens=cap, pad_token_id=pad, strategy=strategy)
        assert p["active_tokens"] == sum(len(s["input_ids"]) for s in seqs), label
        seg, ids, pos, cm = p["segment_ids"], p["input_ids"], p["position_ids"], p["completion_mask"]
        found = 0
        for row in range(seg.shape[0]):
            for sid in torch.unique(seg[row]).tolist():
                if sid < 0:
                    continue
                sel = seg[row] == sid
                assert torch.equal(ids[row][sel], torch.as_tensor(seqs[sid]["input_ids"])), f"{label}: segment {sid}"
                assert torch.equal(cm[row][sel].float(), torch.as_tensor(seqs[sid]["completion_mask"], dtype=torch.float32)), label
                assert torch.equal(pos[row][sel], torch.arange(int(sel.sum()))), f"{label}: positions do not restart"
                found += 1
            m = p["attention_mask_4d"][row, 0]
            allowed = (m == 0) if m.dtype.is_floating_point else m.bool()
            same = (seg[row][:, None] == seg[row][None, :]) & (seg[row][:, None] >= 0)
            causal = torch.tril(torch.ones_like(same))
            real = seg[row] >= 0
            assert torch.equal(allowed[real][:, real], (same & causal)[real][:, real]), f"{label}: mask leaks across segments"
        assert found == len(seqs), label


def _tiny_qwen(seed):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                      bos_token_id=1, eos_token_id=2, pad_token_id=0)
    return Qwen2ForCausalLM(cfg).eval()


def test_packed_loss_equals_padded_loss_and_isolates_samples():
    """Bug class: packed SFT loss drifting from the padded loss, or one sample changing
    another sample's loss (#70 packing, PR #126 padding vs packing study, #111 empty masks).

    Rule: for random batches, packed and padded SFT losses agree (token-level and
    per-sample mean), within 1e-5; changing every token of one sample does not change the
    per-sample log-probs of the others in the packed batch; the loss is finite even when some
    samples have no completion tokens.
    Inputs: random tiny Qwen2 weights, 1-8 sequences with lengths 3-48, random completion
    boundaries, random packing strategies and row widths, samples with an all-zero mask.
    """
    pytest.importorskip("transformers")
    from src.tasks.packing import packed_sequence_logprobs

    for label, rng in cases("packed_vs_padded", n=max(3, N_EXAMPLES // 10)):
        model = _tiny_qwen(int(rng.integers(1 << 30)))
        seqs = _rand_seqs(rng, int(rng.integers(1, 9)), int(rng.integers(3, 49)), min_len=3)
        empty = rng.random(len(seqs)) < 0.2
        if empty.all():
            empty[0] = False
        for s, e in zip(seqs, empty):
            if e:
                s["completion_mask"] = [0] * len(s["input_ids"])
        longest = max(len(s["input_ids"]) for s in seqs)
        cap = int(rng.integers(longest, longest * 3 + 1))
        strategy = str(rng.choice(["ffd", "obfd", "sequential"]))
        packed = pack_token_sequences(seqs, max_tokens=cap, strategy=strategy)
        padded = collate_padded_sequences(seqs, max_seq_len=cap)
        with torch.no_grad():
            for token_level in (True, False):
                lp, _ = packed_sft_loss(model, packed, token_level=token_level)
                lu, _ = padded_sft_loss(model, padded, token_level=token_level)
                assert torch.isfinite(lp) and torch.isfinite(lu), f"{label}: non-finite loss (token_level={token_level})"
                assert torch.allclose(lp, lu, atol=1e-5), f"{label}: packed {float(lp)} vs padded {float(lu)} token_level={token_level}"
            if len(seqs) > 1:
                k = int(rng.integers(len(seqs)))
                mutated = copy.deepcopy(seqs)
                L = len(mutated[k]["input_ids"])
                mutated[k]["input_ids"] = [1] + [int(x) for x in rng.integers(3, 120, size=L - 2)] + [2]
                a = packed_sequence_logprobs(model, pack_token_sequences(seqs, max_tokens=cap, strategy=strategy))
                b = packed_sequence_logprobs(model, pack_token_sequences(mutated, max_tokens=cap, strategy=strategy))
                others = [i for i in range(len(seqs)) if i != k]
                assert torch.allclose(a[others], b[others], atol=1e-5), f"{label}: sample {k} leaked into others"


# ---------------------------------------------------------------- tensor head (#44 / #52) and zero baselines (#120)

def test_quadrupole_loss_and_error_are_o3_invariant():
    """Bug class: quadrupole loss and error depended on molecule orientation (issue #44, PR #52).

    Rule: rotating or reflecting both prediction and target by the same R (R Q R^T) leaves
    quadrupole_loss and quadrupole_error unchanged; both are >= 0 and zero only for equal
    inputs; check_quadrupole_matrix accepts traceless symmetric matrices and rejects wrong
    shapes, asymmetric and non-traceless ones.
    Inputs: batches of 1-32 random traceless symmetric matrices with scales from 1e-6 to 1e6,
    random rotations and reflections, and corrupted matrices.
    """
    for label, rng in cases("quad_o3"):
        b = int(rng.integers(1, 33))
        scale = float(10.0 ** rng.uniform(-6, 6))
        pred = torch.stack([rand_traceless(rng, scale) for _ in range(b)])
        tgt = torch.stack([rand_traceless(rng, scale) for _ in range(b)])
        R = rand_o3(rng)
        l0, l1 = quadrupole_loss(pred, tgt), quadrupole_loss(rotate_matrix(pred, R), rotate_matrix(tgt, R))
        e0, e1 = quadrupole_error(pred, tgt), quadrupole_error(rotate_matrix(pred, R), rotate_matrix(tgt, R))
        assert torch.allclose(l0, l1, rtol=1e-9, atol=0) and torch.allclose(e0, e1, rtol=1e-9, atol=1e-300), label
        assert float(l0) >= 0 and (e0 >= 0).all() and float(quadrupole_loss(pred, pred)) == 0.0, label
        check_quadrupole_matrix(tgt[0])
        bad = tgt[0].clone()
        kind = int(rng.integers(3))
        if kind == 0:
            bad[0, 1] += max(1.0, scale)
        elif kind == 1:
            bad = bad + torch.eye(3, dtype=F64) * max(1.0, scale)
        else:
            bad = bad[:2]
        with pytest.raises(ValueError):
            check_quadrupole_matrix(bad)


def test_zero_vector_baseline_metrics_are_exact():
    """Bug class: vector metrics reported without the trivial zero-vector baseline, or with a
    made-up cosine for a zero vector (issue #120).

    Rule: the zero baseline MAE in the original frame equals mean(|target| * |scale|), the
    rotation-averaged MAE is finite and >= 0, cosine is None with status 'undefined',
    equivariance errors are exactly 0, and wrong trailing dimensions raise ValueError.
    Inputs: 0-200 random 3D targets from 1e-6 to 1e6, signed scales, n_rot 1-8, random seeds.
    """
    for label, rng in cases("zero_vector"):
        n = int(rng.integers(0, 201))
        t = rng.normal(size=(n, 3)) * 10.0 ** rng.uniform(-6, 6)
        scale = float(rng.choice([-1.0, 1.0]) * 10.0 ** rng.uniform(-3, 3))
        m = zero_vector_metrics(t, scale=scale, n_rot=int(rng.integers(1, 9)), seed=int(rng.integers(1000)))
        assert m["n"] == n and m["cosine"] is None and m["cosine_status"] == "undefined", label
        assert m["eq_err_mean"] == 0.0 and m["eq_err_max"] == 0.0, label
        want = float(np.abs(t * scale).mean()) if n else 0.0
        assert m["mae_orig_frame"] == pytest.approx(want, rel=1e-9, abs=1e-300), label
        assert np.isfinite(m["mae"]) and m["mae"] >= 0, label
        with pytest.raises(ValueError):
            zero_vector_metrics(rng.normal(size=(max(n, 1), int(rng.choice([1, 2, 4])))))


# ---------------------------------------------------------------- attention supervision (#43 / #51, Option B)

def test_attention_supervision_loss_is_finite_and_ignores_padding():
    """Bug class: attention supervision giving NaN for padded atoms or empty batches, and resume
    mixing up --attn_sup (issues #43 / PR #51, PR #8).

    Rule: the loss is finite and >= -log(1 + eps) for any attention (zeros, huge, padded
    rows), is exactly 0 with a gradient path when there are no force rows, does not change when padded atoms
    are appended with any attention value, and the hit rate is in [0, 1] (NaN with no force rows).
    Inputs: batches 1-16, 1-30 atoms, 0-10 padded atoms with attention up to 1e6, all-zero
    attention rows, random task ids, asked atoms anywhere among the real atoms.
    """
    for label, rng in cases("attn_sup"):
        b, n = int(rng.integers(1, 17)), int(rng.integers(1, 31))
        attn = torch.as_tensor(rng.random((b, n)) ** 3, dtype=F64)
        attn[rng.random(b) < 0.2] = 0.0
        attn = attn / attn.sum(-1, keepdim=True).clamp_min(1e-12)
        task = torch.as_tensor(rng.integers(0, 3, size=b))
        atom = torch.as_tensor(rng.integers(0, n, size=b))
        mask = torch.ones(b, n, dtype=torch.bool)
        loss = attention_supervision_loss(attn, atom, task, atom_mask=mask)
        # -log(p + eps) with p = 1 is -log(1 + 1e-8), so the floor is about -1e-8, not 0
        assert torch.isfinite(loss) and float(loss) >= -1.0001e-8, f"{label}: {loss}"
        pad = int(rng.integers(0, 11))
        attn_p = torch.cat([attn, torch.as_tensor(rng.random((b, pad)) * 10.0 ** rng.uniform(0, 6), dtype=F64)], 1)
        mask_p = torch.cat([mask, torch.zeros(b, pad, dtype=torch.bool)], 1)
        loss_p = attention_supervision_loss(attn_p, atom, task, atom_mask=mask_p)
        assert torch.allclose(loss, loss_p, rtol=1e-9, atol=1e-12), f"{label}: padding changed the loss"
        hr = atom_hit_rate(attn, atom, task)
        assert (np.isnan(hr) and not bool((task == 1).any())) or 0.0 <= hr <= 1.0, label
        no_force = torch.zeros(b, dtype=torch.long)
        a = attn.clone().requires_grad_(True)
        z = attention_supervision_loss(a, atom, no_force)
        assert float(z) == 0.0 and z.requires_grad, label


# ---------------------------------------------------------------- group exposure guard (PR #14)

def test_group_exposure_guard_flags_exactly_the_overlaps():
    """Bug class: post-training groups leaking into downstream held-out splits (PR #14).

    Rule: assert_no_group_leak raises if and only if some val/test row shares a group value
    with the trained groups (for every field of the task); merge_exposure never mutates its
    input, is a union, and is idempotent; rows missing a group field raise ValueError.
    Inputs: random tasks (calisol, reddb, mp_battery), 1-40 rows with group values drawn from
    small pools (so overlaps are common), random train / val / test index sets, empty strings.
    """
    for label, rng in cases("exposure", n=N_EXAMPLES * 2):
        task = str(rng.choice(sorted(FIELDS)))
        fields = FIELDS[task]
        n = int(rng.integers(1, 41))
        rows = [{"id": str(i), **{f: str(rng.choice(["", "a", "b", "c", "d", "e", "CC", "salt|EC"])) for f in fields}} for i in range(n)]
        perm = rng.permutation(n).tolist()
        k1, k2 = sorted(rng.integers(0, n + 1, size=2).tolist())
        train, val, test = perm[:k1], perm[k1:k2], perm[k2:]
        groups = training_groups(task, rows, train)
        cfg = {"group_exposure": merge_exposure({}, {task: groups})}
        snapshot = copy.deepcopy(cfg)
        again = merge_exposure(cfg, {task: groups})
        assert cfg == snapshot and again == cfg["group_exposure"], f"{label}: merge not idempotent or mutated input"
        overlap = any(rows[i][f] in set(groups[f]) for i in val + test for f in fields)
        if overlap:
            with pytest.raises(ValueError, match="overlap"):
                assert_no_group_leak(cfg, task, rows, {"val": val, "test": test})
        else:
            assert_no_group_leak(cfg, task, rows, {"val": val, "test": test})
        broken = copy.deepcopy(rows)
        del broken[int(rng.integers(n))][fields[0]]
        with pytest.raises(ValueError, match="provenance"):
            training_groups(task, broken, list(range(n)))


# ---------------------------------------------------------------- cross attention (#1 parity fix, PR #108 empty masks)

def test_irreps_to_text_is_o3_equivariant_and_padding_safe():
    """Bug class: wrong parity handling in the irreps-to-text cross attention (PR #1 parity
    fix) and NaN outputs for molecules with no real atoms (PR #108 empty-mask guard).

    Rule: for options A/B/C, rotating or reflecting the atom features by D(R) rotates the
    output by D(R) and leaves the attention unchanged; permuting atoms permutes attention
    only; extra padded atoms with huge features change nothing; a row with no real atoms
    gives exactly zero output and attention, never NaN.
    Inputs: random irreps mixes with odd and even parity, 1-6 molecules, 1-8 atoms, 0-4 padded
    atoms with features up to 1e6, 1-5 text tokens, random rotations and reflections.
    """
    torch.set_default_dtype(F64)
    try:
        for label, rng in cases("irreps_to_text", n=max(5, N_EXAMPLES // 3)):
            torch.manual_seed(int(rng.integers(1 << 30)))
            option = str(rng.choice(["A", "B", "C"]))
            irreps = o3.Irreps(f"{int(rng.integers(1, 4))}x0e + {int(rng.integers(1, 3))}x0o + "
                               f"{int(rng.integers(1, 3))}x1o + {int(rng.integers(1, 3))}x1e + {int(rng.integers(1, 2))}x2e")
            text_dim = int(rng.integers(2, 12))
            layer = IrrepsToText(text_dim, irreps, irreps, option=option)
            b, n, t = int(rng.integers(1, 7)), int(rng.integers(1, 9)), int(rng.integers(1, 6))
            x = torch.as_tensor(rng.normal(size=(b, n, irreps.dim)), dtype=F64)
            h = torch.as_tensor(rng.normal(size=(b, t, text_dim)), dtype=F64)
            mask = torch.as_tensor(rng.random((b, n)) < 0.8)
            mask[:, 0] |= torch.as_tensor(rng.random(b) < 0.8)
            y, a = layer(h, x, mask)
            assert torch.isfinite(y).all() and torch.isfinite(a).all(), label
            for row in range(b):
                if not bool(mask[row].any()):
                    assert torch.all(y[row] == 0) and torch.all(a[row] == 0), f"{label}: empty row not zero"
            R = rand_o3(rng)
            D = irreps.D_from_matrix(R)
            yr, ar = layer(h, x @ D.T, mask)
            assert torch.allclose(yr, y @ D.T, atol=1e-8) and torch.allclose(ar, a, atol=1e-8), f"{label} option={option}"
            perm = torch.as_tensor(rng.permutation(n))
            yp, ap = layer(h, x[:, perm], mask[:, perm])
            assert torch.allclose(yp, y, atol=1e-9) and torch.allclose(ap, a[:, :, perm], atol=1e-9), label
            pad = int(rng.integers(1, 5))
            xp = torch.cat([x, torch.as_tensor(rng.normal(size=(b, pad, irreps.dim)) * 1e6, dtype=F64)], 1)
            mp = torch.cat([mask, torch.zeros(b, pad, dtype=torch.bool)], 1)
            yq, aq = layer(h, xp, mp)
            assert torch.allclose(yq, y, atol=1e-8) and torch.allclose(aq[..., :n], a, atol=1e-8), f"{label}: padding leaked"
    finally:
        torch.set_default_dtype(torch.float32)
