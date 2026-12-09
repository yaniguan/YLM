"""Label-free 3D-text pre-alignment phrases and atom-level InfoNCE for ChemSemanticQA (issue #138).

Pre-alignment phrases describe atoms with RDKit properties that no ChemSemanticQA role uses:
element name, local geometry (tetrahedral / planar / digonal, derived from hybridization),
aromaticity, smallest ring size ("k-atom loop"), number of neighbours and number of hydrogens.
A phrase is anchored on one heavy atom; every atom of the molecule with the same property values
is a positive. The loss is an InfoNCE over atoms through the cross-attention scores:

    L = -log sum_{i in positives} softmax_i(score(phrase, atom_i))

`vocabulary_leaks` checks that phrases share no word with any task template (train, held-out
OOD, or compositional) other than element names and function words, so held-out terminology
such as "sp2", "ring", "terminal" or "cyclic" cannot enter pre-alignment.
"""
from __future__ import annotations

from dataclasses import dataclass
import random
import re
from typing import Iterable, Optional, Sequence

import numpy as np
import torch

BOHR_TO_ANGSTROM = 0.529177210903
ELEMENT_NAMES = {1: "hydrogen", 6: "carbon", 7: "nitrogen", 8: "oxygen", 9: "fluorine"}
# Words that may appear both in phrases and task templates: element names and function words only
SHARED_OK = frozenset({"the", "atom", "with", "in", "of", "and", "is", *ELEMENT_NAMES.values()})
PROPERTY_KINDS = ("degree", "hydrogens", "geometry", "aromatic", "ring")
_WORD_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class AtomProps:
    z: int
    degree: int
    n_h: int
    geometry: Optional[str]  # "tetrahedral" | "planar" | "digonal" | None
    aromatic: Optional[bool]  # None when bond orders could not be perceived
    ring_size: int  # smallest ring containing the atom, 0 if acyclic


def _geometry_from_degree(z: int, degree: int) -> Optional[str]:
    table = {6: {4: "tetrahedral", 3: "planar", 2: "digonal"}, 7: {3: "tetrahedral", 2: "planar", 1: "digonal"},
             8: {2: "tetrahedral", 1: "planar"}}
    return table.get(z, {}).get(degree)


def rdkit_atom_properties(numbers: Sequence[int], pos_bohr: np.ndarray) -> list[AtomProps]:
    """Per-atom RDKit properties from 3D geometry (bond orders via rdDetermineBonds when possible)."""
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds

    zs = [int(z) for z in numbers]
    mol = Chem.RWMol()
    for z in zs:
        mol.AddAtom(Chem.Atom(z))
    conf = Chem.Conformer(len(zs))
    for i, xyz in enumerate(np.asarray(pos_bohr, dtype=np.float64) * BOHR_TO_ANGSTROM):
        conf.SetAtomPosition(i, [float(v) for v in xyz])
    mol.AddConformer(conf)
    with_orders = True
    try:
        rdDetermineBonds.DetermineBonds(mol, charge=0)
        m = mol.GetMol()
        Chem.SanitizeMol(m)
    except Exception:  # noqa: BLE001 - fall back to connectivity only
        with_orders = False
        mol = Chem.RWMol(mol.GetMol())
        for b in list(mol.GetBonds()):
            mol.RemoveBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx())
        rdDetermineBonds.DetermineConnectivity(mol)
        m = mol.GetMol()
        m.UpdatePropertyCache(strict=False)
    Chem.GetSymmSSSR(m)
    ri = m.GetRingInfo()
    hyb_map = {
        Chem.HybridizationType.SP3: "tetrahedral",
        Chem.HybridizationType.SP2: "planar",
        Chem.HybridizationType.SP: "digonal",
    }
    out = []
    for a in m.GetAtoms():
        i = a.GetIdx()
        nbrs = [n.GetAtomicNum() for n in a.GetNeighbors()]
        degree = len(nbrs)
        sizes = [len(r) for r in ri.AtomRings() if i in r]
        if with_orders:
            geom = hyb_map.get(a.GetHybridization())
            arom: Optional[bool] = bool(a.GetIsAromatic())
        else:
            geom = _geometry_from_degree(a.GetAtomicNum(), degree)
            arom = None
        out.append(AtomProps(a.GetAtomicNum(), degree, sum(1 for z in nbrs if z == 1), geom, arom, min(sizes) if sizes else 0))
    return out


def _value(p: AtomProps, kind: str):
    return {"degree": p.degree, "hydrogens": p.n_h, "geometry": p.geometry, "aromatic": p.aromatic, "ring": p.ring_size}[kind]


def describe(p: AtomProps, kinds: Iterable[str]) -> str:
    """Natural-language phrase for an atom using only the listed property kinds (plus element)."""
    kinds = set(kinds)
    pre, post = [], []
    if "aromatic" in kinds:
        pre.append("aromatic" if p.aromatic else "")
        if not p.aromatic:
            post.append("lacking aromaticity")
    if "geometry" in kinds and p.geometry:
        pre.append(p.geometry)
    if "degree" in kinds:
        post.append(f"with {p.degree} neighbours")
    if "hydrogens" in kinds:
        post.append(f"carrying {p.n_h} hydrogens")
    if "ring" in kinds:
        post.append(f"inside a {p.ring_size}-atom loop" if p.ring_size else "outside every loop")
    words = ["the", *[w for w in pre if w], ELEMENT_NAMES.get(p.z, f"element-{p.z}"), "atom"]
    return " ".join(words + ([", ".join(post)] if post else []))


def matches(p: AtomProps, anchor: AtomProps, kinds: Iterable[str]) -> bool:
    return p.z == anchor.z and all(_value(p, k) == _value(anchor, k) for k in kinds)


def sample_prealign_phrases(
    props: Sequence[AtomProps], rng: random.Random, n_phrases: int = 6, max_kinds: int = 2
) -> list[tuple[str, list[int]]]:
    """Sample (phrase, positive atom indices) pairs anchored on heavy atoms of one molecule."""
    heavy = [i for i, p in enumerate(props) if p.z != 1]
    out = []
    for _ in range(n_phrases if heavy else 0):
        anchor = props[rng.choice(heavy)]
        avail = [k for k in PROPERTY_KINDS if _value(anchor, k) is not None]
        kinds = rng.sample(avail, k=rng.randint(0, min(max_kinds, len(avail))))
        pos = [j for j, p in enumerate(props) if matches(p, anchor, kinds)]
        out.append((describe(anchor, kinds), pos))
    return out


def task_role_phrases(
    roles: dict[str, int], templates: dict[str, list[str]], rng: random.Random
) -> list[tuple[str, list[int]]]:
    """Leak-ceiling control: the actual task-role wordings with the role atom as the only positive."""
    return [(rng.choice(templates[r]), [idx]) for r, idx in roles.items() if r in templates]


def words(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower()))


def vocabulary_leaks(phrases: Iterable[str], template_texts: Iterable[str], allowed: frozenset = SHARED_OK) -> set[str]:
    """Words shared by pre-alignment phrases and task templates, excluding element/function words."""
    vocab: set[str] = set()
    for t in template_texts:
        vocab |= words(t)
    used: set[str] = set()
    for p in phrases:
        used |= words(p)
    return (used & vocab) - set(allowed)


def atom_infonce_loss(log_attn: torch.Tensor, pos_mask: torch.Tensor) -> torch.Tensor:
    """Multi-positive InfoNCE over atoms.

    log_attn: (B, N) log-softmax attention over atoms (padding at -inf), e.g. Option C pointer logits.
    pos_mask: (B, N) bool, True for atoms the phrase describes (at least one per row).
    """
    masked = log_attn.masked_fill(~pos_mask, float("-inf"))
    return -torch.logsumexp(masked, dim=-1).mean()
