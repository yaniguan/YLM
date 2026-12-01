"""Equivariance, parser, and convex-ceiling tests for ported v1 / quad / pol components."""

import pytest
import torch
from rdkit import Chem

from src.parse_question import parse_pair, resolve_pol, resolve_program


@pytest.fixture()
def float64_default():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)


def _fake_batch(B=3, N=7, T=5, d=16):
    g = torch.Generator().manual_seed(0)
    Z = torch.randint(1, 10, (B, N), generator=g)
    pos = torch.randn((B, N, 3), generator=g, dtype=torch.float64) * 3.0
    atom_mask = torch.ones(B, N, dtype=torch.bool)
    atom_mask[0, -2:] = False
    text = torch.randn((B, T, d), generator=g, dtype=torch.float64)
    text_mask = torch.ones(B, T, dtype=torch.bool)
    task = torch.tensor([0, 1, 1])
    return Z, pos, atom_mask, text, text_mask, task


def test_pair_and_pol_parsers():
    a, b = "the carbon atom in a ring", "the oxygen atom bonded to two hydrogens"
    t, first, second = parse_pair(f"Subtract the force on {b} from the force on {a}.")
    assert t == "diff" and first["element"] == 6 and second["element"] == 8
    t, first, second = parse_pair(f"What is the projection of the force on {a} toward {b}?")
    assert t == "proj" and first["element"] == 6 and second["element"] == 8
    assert parse_pair(f"Is the force on {a} larger than on {b}?") is None

    mol = Chem.AddHs(Chem.MolFromSmiles("CO"))
    task, ia, ib = resolve_program(
        "What is the force on the oxygen atom bonded to one carbon and one hydrogen?",
        mol,
    )
    assert task == "force" and ia >= 0 and ib == -1

    ptask, pa, pb = resolve_pol("What is the isotropic polarizability of the molecule?", mol)
    assert ptask == "pol_iso" and pa == -1 and pb == -1
    ptask2, pa2, pb2 = resolve_pol(
        "What dipole is induced when a unit electric field points from the carbon atom bonded to three hydrogens and one oxygen to the oxygen atom bonded to one carbon and one hydrogen?",
        mol,
    )
    assert ptask2 == "pol_ind" and pa2 >= 0 and pb2 >= 0 and pa2 != pb2


