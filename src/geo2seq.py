"""Geo2Seq-style invariant serialization for a text-only force baseline (issue #137).

A molecule plus a queried atom is written as plain text in a deterministic canonical local frame,
so a plain causal LM sees O(3)-invariant numbers only. The LM predicts the force in that local
frame; mapping it back with the frame matrix makes the lab-frame answer equivariant by construction.

Canonical frame (positions in Bohr, frame built from discrete graph keys so it is stable):
  origin  centroid of all atoms (unweighted)
  e1      centroid -> queried atom; if the queried atom sits on the centroid, centroid -> its
          heaviest bonded neighbor (ties broken by canonical RDKit rank)
  e2      Gram-Schmidt of centroid -> the first atom in (heaviest first, then canonical rank) order
          whose direction is not near-collinear with e1
  e3      +-(e1 x e2); the sign makes the first off-plane atom (same order) have z > 0, which
          turns reflections into exact frame reflections (F(Qx) = Q F(x) for det(Q) = -1 too)

Flags: `degenerate` (no usable e1 or e2, e.g. linear molecules or a near-collinear second
reference) and `planar` (no off-plane atom, so the e3 sign is a convention; `rotate_back` drops
the out-of-plane component there, which keeps reflections exact).

Serialization: atoms in canonical-rank order as `<element> r theta phi` with r in Angstrom and
angles in radians at a fixed number of decimals; the queried atom carries a `*` marker.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Optional, Sequence

import numpy as np

BOHR_TO_ANGSTROM = 0.529177210903
ELEMENT_SYMBOLS = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F", 15: "P", 16: "S", 17: "Cl"}
SYMBOL_TO_Z = {v: k for k, v in ELEMENT_SYMBOLS.items()}
# Covalent radii (Angstrom) for bonded-neighbor perception; unknown elements fall back to 0.75
_COV_RAD_ANG = {1: 0.32, 6: 0.77, 7: 0.71, 8: 0.66, 9: 0.64, 15: 1.07, 16: 1.05, 17: 1.02}
_FLOAT_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


@dataclass
class CanonicalFrame:
    origin: np.ndarray  # (3,) Bohr
    axes: np.ndarray  # (3, 3) columns e1, e2, e3; lab = origin + axes @ local
    order: list[int]  # canonical serialization order (atom indices)
    anchors: dict[str, int] = field(default_factory=dict)
    degenerate: bool = False
    planar: bool = False
    reasons: list[str] = field(default_factory=list)


def bonded_neighbors(numbers: Sequence[int], pos_bohr: np.ndarray, tol: float = 1.24) -> list[list[int]]:
    """Distance-based covalent neighbor lists (invariant to rotations and reflections)."""
    zs = [int(z) for z in numbers]
    pos_ang = np.asarray(pos_bohr, dtype=np.float64) * BOHR_TO_ANGSTROM
    dist = np.linalg.norm(pos_ang[:, None, :] - pos_ang[None, :, :], axis=-1)
    adj: list[list[int]] = [[] for _ in zs]
    for i in range(len(zs)):
        for j in range(i + 1, len(zs)):
            cut = tol * (_COV_RAD_ANG.get(zs[i], 0.75) + _COV_RAD_ANG.get(zs[j], 0.75))
            if 0.3 < dist[i, j] <= cut:
                adj[i].append(j)
                adj[j].append(i)
    return adj


def canonical_ranks(numbers: Sequence[int], pos_bohr: np.ndarray) -> list[int]:
    """Canonical RDKit atom ranks on the distance-perceived graph; falls back to (Z, index) order.

    Ranks depend only on the bond graph and the input atom order, never on the orientation.
    """
    zs = [int(z) for z in numbers]
    try:
        from rdkit import Chem
    except ImportError:  # pragma: no cover - rdkit is installed in CI
        Chem = None
    if Chem is not None:
        try:
            mol = Chem.RWMol()
            for z in zs:
                mol.AddAtom(Chem.Atom(z))
            for i, nbrs in enumerate(bonded_neighbors(zs, pos_bohr)):
                for j in nbrs:
                    if j > i:
                        mol.AddBond(i, j, Chem.BondType.SINGLE)
            m = mol.GetMol()
            m.UpdatePropertyCache(strict=False)
            return [int(r) for r in Chem.CanonicalRankAtoms(m, breakTies=True)]
        except Exception:  # noqa: BLE001 - fall back to a deterministic order
            pass
    order = sorted(range(len(zs)), key=lambda i: (-zs[i], i))
    ranks = [0] * len(zs)
    for r, i in enumerate(order):
        ranks[i] = r
    return ranks


def canonical_frame(
    numbers: Sequence[int],
    pos_bohr: np.ndarray,
    query_atom: int,
    ranks: Optional[Sequence[int]] = None,
    *,
    eps_bohr: float = 1e-2,
    min_sin: float = 0.1,
) -> CanonicalFrame:
    """Deterministic local frame for one (molecule, queried atom) pair. See module docstring."""
    zs = [int(z) for z in numbers]
    pos = np.asarray(pos_bohr, dtype=np.float64)
    n = len(zs)
    if ranks is None:
        ranks = canonical_ranks(zs, pos)
    origin = pos.mean(axis=0)
    rel = pos - origin
    order = sorted(range(n), key=lambda i: ranks[i])
    priority = sorted(range(n), key=lambda i: (-zs[i], ranks[i]))
    reasons: list[str] = []
    anchors: dict[str, int] = {}

    # e1: queried atom, else its heaviest bonded neighbor, else the first off-centroid atom
    e1 = None
    q = int(query_atom)
    if np.linalg.norm(rel[q]) > eps_bohr:
        anchors["e1"] = q
    else:
        nbrs = sorted(bonded_neighbors(zs, pos)[q], key=lambda j: (-zs[j], ranks[j]))
        cand = [j for j in nbrs if np.linalg.norm(rel[j]) > eps_bohr]
        if cand:
            anchors["e1"] = cand[0]
            reasons.append("e1_from_neighbor")
        else:
            cand = [j for j in priority if np.linalg.norm(rel[j]) > eps_bohr]
            if cand:
                anchors["e1"] = cand[0]
            reasons.append("e1_fallback")
    if "e1" in anchors:
        e1 = rel[anchors["e1"]] / np.linalg.norm(rel[anchors["e1"]])
    else:
        e1 = np.array([1.0, 0.0, 0.0])
        reasons.append("no_e1")

    # e2: first priority atom not near-collinear with e1
    e2 = None
    best_j, best_sin = -1, 0.0
    for j in priority:
        if j == anchors.get("e1", -1):
            continue
        r = np.linalg.norm(rel[j])
        if r <= eps_bohr:
            continue
        s = np.linalg.norm(np.cross(e1, rel[j] / r))
        if s >= min_sin:
            best_j, best_sin = j, s
            break
        if s > best_sin:
            best_j, best_sin = j, s
    if best_j >= 0 and best_sin > 1e-6:
        anchors["e2"] = best_j
        v = rel[best_j] - np.dot(rel[best_j], e1) * e1
        e2 = v / np.linalg.norm(v)
        if best_sin < min_sin:
            reasons.append("near_collinear_e2")
    else:
        # Linear molecule: any perpendicular works for invariant coordinates but breaks equivariance
        helper = np.eye(3)[int(np.argmin(np.abs(e1)))]
        v = helper - np.dot(helper, e1) * e1
        e2 = v / np.linalg.norm(v)
        reasons.append("linear_no_e2")

    # e3: handedness from the first off-plane atom in priority order
    n3 = np.cross(e1, e2)
    sign, planar = 1.0, True
    for j in priority:
        z = float(np.dot(rel[j], n3))
        if abs(z) > eps_bohr:
            sign = 1.0 if z > 0 else -1.0
            anchors["e3"] = j
            planar = False
            break
    axes = np.stack([e1, e2, sign * n3], axis=1)
    degenerate = any(r in reasons for r in ("no_e1", "e1_fallback", "near_collinear_e2", "linear_no_e2"))
    if planar:
        reasons.append("planar")
    return CanonicalFrame(origin, axes, order, anchors, degenerate, planar, reasons)


def to_local(pos_bohr: np.ndarray, frame: CanonicalFrame) -> np.ndarray:
    return (np.asarray(pos_bohr, dtype=np.float64) - frame.origin) @ frame.axes


def vector_to_lab(v_local: np.ndarray, frame: CanonicalFrame) -> np.ndarray:
    return np.asarray(v_local, dtype=np.float64) @ frame.axes.T


def rotate_back(v_local: np.ndarray, frame: CanonicalFrame) -> np.ndarray:
    """Local-frame prediction -> lab frame. For planar frames the out-of-plane component is dropped:
    a planar geometry is mapped to itself by the mirror through its plane, so an O(3)-equivariant
    vector must lie in that plane, and dropping it makes reflections exact as well."""
    v = np.array(v_local, dtype=np.float64).reshape(3)
    if frame.planar:
        v[2] = 0.0
    return vector_to_lab(v, frame)


def vector_to_local(v_lab: np.ndarray, frame: CanonicalFrame) -> np.ndarray:
    return np.asarray(v_lab, dtype=np.float64) @ frame.axes


def cartesian_to_spherical(xyz: np.ndarray) -> np.ndarray:
    xyz = np.asarray(xyz, dtype=np.float64)
    r = np.linalg.norm(xyz, axis=-1)
    theta = np.where(r > 1e-12, np.arccos(np.clip(xyz[..., 2] / np.maximum(r, 1e-12), -1.0, 1.0)), 0.0)
    phi = np.where(r > 1e-12, np.arctan2(xyz[..., 1], xyz[..., 0]), 0.0)
    return np.stack([r, theta, phi], axis=-1)


def spherical_to_cartesian(rtp: np.ndarray) -> np.ndarray:
    rtp = np.asarray(rtp, dtype=np.float64)
    r, t, p = rtp[..., 0], rtp[..., 1], rtp[..., 2]
    return np.stack([r * np.sin(t) * np.cos(p), r * np.sin(t) * np.sin(p), r * np.cos(t)], axis=-1)


def _fmt(x: float, decimals: int) -> str:
    s = f"{x:.{decimals}f}"
    # Avoid "-0.00" so equal geometries give identical strings
    return s[1:] if s.startswith("-") and float(s) == 0.0 else s


def serialize_geo2seq(
    numbers: Sequence[int],
    pos_bohr: np.ndarray,
    query_atom: int,
    ranks: Optional[Sequence[int]] = None,
    *,
    decimals: int = 2,
    frame: Optional[CanonicalFrame] = None,
) -> tuple[str, CanonicalFrame]:
    """Return (`"C 1.23 1.57 -2.04; O* ..."`, frame). r in Angstrom, theta/phi in radians."""
    zs = [int(z) for z in numbers]
    if frame is None:
        frame = canonical_frame(zs, pos_bohr, query_atom, ranks)
    sph = cartesian_to_spherical(to_local(pos_bohr, frame) * BOHR_TO_ANGSTROM)
    parts = []
    for i in frame.order:
        sym = ELEMENT_SYMBOLS.get(zs[i], f"Z{zs[i]}") + ("*" if i == int(query_atom) else "")
        r, t, p = sph[i]
        parts.append(f"{sym} {_fmt(r, decimals)} {_fmt(t, decimals)} {_fmt(p, decimals)}")
    return "; ".join(parts), frame


def parse_geo2seq(text: str) -> tuple[list[int], np.ndarray, int]:
    """Inverse of `serialize_geo2seq`: (Z in canonical order, local xyz in Bohr, query position)."""
    zs, rtp, q = [], [], -1
    for k, part in enumerate(p for p in text.split(";") if p.strip()):
        tok = part.split()
        sym = tok[0]
        if sym.endswith("*"):
            q, sym = k, sym[:-1]
        zs.append(SYMBOL_TO_Z[sym] if sym in SYMBOL_TO_Z else int(sym[1:]))
        rtp.append([float(v) for v in tok[1:4]])
    xyz = spherical_to_cartesian(np.asarray(rtp, dtype=np.float64)) / BOHR_TO_ANGSTROM
    return zs, xyz, q


def format_vector_answer(v_local: np.ndarray, decimals: int = 2) -> str:
    return " ".join(_fmt(float(x), decimals) for x in np.asarray(v_local).reshape(3))


def parse_vector_answer(text: str) -> Optional[np.ndarray]:
    """First three floats in `text`, or None when fewer than three are present."""
    vals = _FLOAT_RE.findall(text)
    if len(vals) < 3:
        return None
    try:
        out = np.asarray([float(v) for v in vals[:3]], dtype=np.float64)
    except ValueError:
        return None
    return out if np.isfinite(out).all() else None


def random_o3_matrices(n: int, seed: int = 0) -> np.ndarray:
    """`n` Haar-random rotations; every second one is turned into an improper reflection."""
    rng = np.random.default_rng(seed)
    out = np.empty((n, 3, 3))
    for k in range(n):
        q, r = np.linalg.qr(rng.normal(size=(3, 3)))
        q = q * np.sign(np.diag(r))
        if np.linalg.det(q) < 0:
            q[:, 0] = -q[:, 0]
        out[k] = -q if k % 2 == 1 else q
    return out


def frame_equivariance_check(
    numbers: Sequence[int],
    pos_bohr: np.ndarray,
    query_atom: int,
    n_transforms: int = 1000,
    seed: int = 0,
    decimals: int = 2,
) -> dict:
    """Round-trip checks of one (molecule, query) pair under random rotations and reflections.

    frame_err       max |F(Qx) - Q F(x)| over transforms (0 up to float round-off when exact)
    local_err       max |local(Qx) - local(x)| in Bohr (invariance of the serialized numbers)
    vec_rel_err     max rel. error of `rotate_back` for a fixed local vector: F(Qx) v vs Q F(x) v
    string_match    fraction of transforms whose serialization equals the reference string
    roundtrip_err   max |lab position rebuilt from the parsed string - true position| in Bohr
    """
    zs = [int(z) for z in numbers]
    pos = np.asarray(pos_bohr, dtype=np.float64)
    ranks = canonical_ranks(zs, pos)
    s0, f0 = serialize_geo2seq(zs, pos, query_atom, ranks, decimals=decimals)
    loc0 = to_local(pos, f0)
    _, xyz_parsed, _ = parse_geo2seq(s0)
    rebuilt = np.empty_like(pos)
    rebuilt[f0.order] = xyz_parsed @ f0.axes.T + f0.origin
    v = np.array([0.3, -0.5, 0.8])
    frame_err = local_err = vec_err = 0.0
    det_err = {"rot": 0.0, "ref": 0.0}
    match = 0
    for k, Q in enumerate(random_o3_matrices(n_transforms, seed=seed)):
        pr = pos @ Q.T
        s1, f1 = serialize_geo2seq(zs, pr, query_atom, ranks, decimals=decimals)
        frame_err = max(frame_err, float(np.abs(f1.axes - Q @ f0.axes).max()))
        local_err = max(local_err, float(np.abs(to_local(pr, f1) - loc0).max()))
        e = float(np.linalg.norm(rotate_back(v, f1) - Q @ rotate_back(v, f0)) / np.linalg.norm(v))
        vec_err = max(vec_err, e)
        key = "ref" if np.linalg.det(Q) < 0 else "rot"
        det_err[key] = max(det_err[key], e)
        match += int(s1 == s0)
    return {
        "degenerate": bool(f0.degenerate),
        "planar": bool(f0.planar),
        "reasons": list(f0.reasons),
        "frame_err": frame_err,
        "local_err": local_err,
        "vec_rel_err": vec_err,
        "vec_rel_err_rotations": det_err["rot"],
        "vec_rel_err_reflections": det_err["ref"],
        "string_match": match / max(1, n_transforms),
        "roundtrip_err": float(np.abs(rebuilt - pos).max()),
    }
