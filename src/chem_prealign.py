"""Label-free 3D-text pre-alignment phrases and atom-level InfoNCE for ChemSemanticQA (issues #138, #141).

Pre-alignment phrases describe atoms with RDKit properties:
element name, local geometry (tetrahedral / planar / digonal, derived from hybridization),
aromaticity, smallest ring size ("k-atom loop"), number of neighbours and number of hydrogens.
A phrase is anchored on one heavy atom; every atom of the molecule with the same property values
is a positive. The loss is an InfoNCE over atoms through the cross-attention scores:

    L = -log sum_{i in positives} softmax_i(score(phrase, atom_i))

`vocabulary_leaks` checks exact word overlap with task templates (excluding element/function words).
`synonym_leaks` checks semantic paraphrases (e.g. "planar" ~ "sp2"/"oxo", "loop" ~ "ring"/"oxirane",
"1 neighbours" ~ "monovalent"/"terminal"), and `audit_phrase_role_overlap` measures how often a
phrase's positive set pins a held-out `perceive_unique_chem_roles` atom.
`sample_strict_prealign_phrases` filters out both synonym hits and exact single-role positives.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import random
import re
from typing import Collection, Iterable, Mapping, Optional, Sequence

import numpy as np
import torch

BOHR_TO_ANGSTROM = 0.529177210903
ELEMENT_NAMES = {1: "hydrogen", 6: "carbon", 7: "nitrogen", 8: "oxygen", 9: "fluorine"}
# Words that may appear both in phrases and task templates: element names and function words only
SHARED_OK = frozenset({"the", "atom", "with", "in", "of", "and", "is", *ELEMENT_NAMES.values()})
PROPERTY_KINDS = ("degree", "hydrogens", "geometry", "aromatic", "ring")
_WORD_RE = re.compile(r"[a-z0-9]+")

# Regex matched on lowercased pre-alignment phrases -> canonical template tokens they paraphrase.
SYNONYMS: dict[str, frozenset[str]] = {
    r"\bplanar\b": frozenset({"sp2", "oxo", "acyl", "trigonal", "unsaturated", "carbonyl"}),
    r"\btetrahedral\b": frozenset({"sp3", "amino", "saturated", "aliphatic", "carbinol", "alkylamino"}),
    r"\bdigonal\b": frozenset({"sp", "cyano", "linear", "nitrile", "triple"}),
    r"\bloop\b": frozenset({"ring", "cyclic", "oxirane", "epoxide", "membered"}),
    r"\b3-atom loop\b": frozenset({"three", "strained", "oxirane", "epoxide"}),
    r"\b1 neighbours\b": frozenset({"monovalent", "terminal", "terminus"}),
    r"\boutside every loop\b": frozenset({"non", "cyclic", "acyclic", "open", "chain", "unstrained"}),
    r"\bcarrying 1 hydrogens\b": frozenset({"hydroxyl", "hydroxylic", "protonated", "oh"}),
}
_COMPILED_SYNONYMS: tuple[tuple[str, re.Pattern[str], frozenset[str]], ...] = tuple(
    (pat, re.compile(pat), aliases) for pat, aliases in SYNONYMS.items()
)


@dataclass(frozen=True)
class AtomProps:
    z: int
    degree: int
    n_h: int
    geometry: Optional[str]  # "tetrahedral" | "planar" | "digonal" | None
    aromatic: Optional[bool]  # None when bond orders could not be perceived
    ring_size: int  # smallest ring containing the atom, 0 if acyclic


def _geometry_from_degree(z: int, degree: int) -> Optional[str]:
    table = {
        6: {4: "tetrahedral", 3: "planar", 2: "digonal"},
        7: {3: "tetrahedral", 2: "planar", 1: "digonal"},
        8: {2: "tetrahedral", 1: "planar"},
    }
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


def template_vocabulary(template_texts: Iterable[str]) -> frozenset[str]:
    vocab: set[str] = set()
    for t in template_texts:
        vocab |= words(t)
    return frozenset(vocab)


def vocabulary_leaks(phrases: Iterable[str], template_texts: Iterable[str], allowed: frozenset = SHARED_OK) -> set[str]:
    """Words shared by pre-alignment phrases and task templates, excluding element/function words."""
    vocab = set(template_vocabulary(template_texts))
    used: set[str] = set()
    for p in phrases:
        used |= words(p)
    return (used & vocab) - set(allowed)


def synonym_leaks(
    phrases: Iterable[str],
    template_texts: Optional[Iterable[str]] = None,
    *,
    template_vocab: Optional[frozenset[str]] = None,
    synonyms: Mapping[str, frozenset[str]] = SYNONYMS,
) -> dict[str, list[str]]:
    """Detect pre-alignment phrases that paraphrase held-out template terms via synonyms."""
    if template_vocab is None:
        if template_texts is None:
            raise ValueError("Provide either template_texts or template_vocab")
        vocab = template_vocabulary(template_texts)
    else:
        vocab = template_vocab

    compiled = (
        _COMPILED_SYNONYMS
        if synonyms is SYNONYMS
        else tuple((pat, re.compile(pat), frozenset(aliases)) for pat, aliases in synonyms.items())
    )
    hits: dict[str, set[str]] = {}
    for phrase in phrases:
        low = phrase.lower()
        for pat, rx, aliases in compiled:
            matched_aliases = aliases & vocab
            if matched_aliases and rx.search(low):
                hits.setdefault(pat, set()).update(matched_aliases)
    return {pat: sorted(vals) for pat, vals in sorted(hits.items())}


def leak_report(phrases: Iterable[str], template_texts: Iterable[str]) -> dict:
    """Combined exact-word and synonym leakage report against task templates."""
    phrase_list = list(phrases)
    template_list = list(template_texts)
    return {
        "shared_words": sorted(vocabulary_leaks(phrase_list, template_list)),
        "synonym_hits": synonym_leaks(phrase_list, template_list),
    }


def audit_phrase_role_overlap(
    items: Sequence[tuple[int, str, Sequence[int]]],
    roles_by_mol: Mapping[int, Mapping[str, int]],
) -> dict:
    """Measure how often pre-alignment phrase positive sets pin or contain task-role atoms."""
    n = len(items)
    exact_hits = 0
    contains_hits = 0
    exact_role_counts: Counter[str] = Counter()
    for mol_id, _phrase, pos in items:
        roles = roles_by_mol.get(mol_id, {})
        if not roles or not pos:
            continue
        pos_set = set(int(i) for i in pos)
        role_atoms = set(int(idx) for idx in roles.values())
        if pos_set & role_atoms:
            contains_hits += 1
        if len(pos_set) == 1:
            only_atom = next(iter(pos_set))
            matched_roles = [r for r, idx in roles.items() if int(idx) == only_atom]
            if matched_roles:
                exact_hits += 1
                for r in matched_roles:
                    exact_role_counts[r] += 1
    return {
        "n_phrases": n,
        "exact_role_positive_rate": round(exact_hits / n, 6) if n else 0.0,
        "contains_role_rate": round(contains_hits / n, 6) if n else 0.0,
        "exact_role_counts": dict(sorted(exact_role_counts.items())),
    }


def sample_strict_prealign_phrases(
    props: Sequence[AtomProps],
    role_atoms: Collection[int],
    template_vocab: frozenset[str],
    rng: random.Random,
    n_phrases: int = 6,
    max_kinds: int = 2,
    max_tries: Optional[int] = None,
) -> list[tuple[str, list[int]]]:
    """Sample pre-alignment phrases while rejecting synonym leaks and exact single-role positives."""
    heavy = [i for i, p in enumerate(props) if p.z != 1]
    if not heavy or n_phrases <= 0:
        return []
    role_set = {int(i) for i in role_atoms}
    budget = max_tries if max_tries is not None else max(40, 20 * n_phrases)
    out: list[tuple[str, list[int]]] = []
    for _ in range(budget):
        if len(out) >= n_phrases:
            break
        anchor = props[rng.choice(heavy)]
        avail = [k for k in PROPERTY_KINDS if _value(anchor, k) is not None]
        kinds = rng.sample(avail, k=rng.randint(0, min(max_kinds, len(avail))))
        pos = [j for j, p in enumerate(props) if matches(p, anchor, kinds)]
        if not pos:
            continue
        if len(pos) == 1 and pos[0] in role_set:
            continue
        phrase = describe(anchor, kinds)
        if synonym_leaks([phrase], template_vocab=template_vocab):
            continue
        out.append((phrase, pos))
    return out


def atom_infonce_loss(log_attn: torch.Tensor, pos_mask: torch.Tensor) -> torch.Tensor:
    """Multi-positive InfoNCE over atoms.

    log_attn: (B, N) log-softmax attention over atoms (padding at -inf), e.g. Option C pointer logits.
    pos_mask: (B, N) bool, True for atoms the phrase describes (at least one per row).
    """
    masked = log_attn.masked_fill(~pos_mask, float("-inf"))
    return -torch.logsumexp(masked, dim=-1).mean()
