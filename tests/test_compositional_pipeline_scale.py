"""Tests for #87 Item 2 port: PipelineComp physical-unit scaling and T5 signed axis projection."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

from src.baselines import execute

ROOT = Path(__file__).resolve().parents[1]


def _load_script(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_execute_signed_axis_projection_and_unresolved_zero():
    pos = torch.tensor([[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]])
    # Force on atom 0 points along -x (-3, 4, 0), so signed projection onto u = +x must be (-3, 0, 0)
    v = torch.tensor([[[-3.0, 4.0, 0.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]])
    ops = ("force", "diff", "proj")

    y_proj = execute(ops, v, pos, torch.tensor([2]), torch.tensor([[0, 1]]))
    assert torch.allclose(y_proj, torch.tensor([[-3.0, 0.0, 0.0]]), atol=1e-5)

    y_diff = execute(ops, v, pos, torch.tensor([1]), torch.tensor([[0, 1]]))
    assert torch.allclose(y_diff, torch.tensor([[-4.0, 4.0, 0.0]]), atol=1e-5)

    # Unresolved atom or task returns zero vector
    y_fail = execute(ops, v, pos, torch.tensor([2]), torch.tensor([[0, -1]]))
    assert torch.allclose(y_fail, torch.zeros(1, 3))


