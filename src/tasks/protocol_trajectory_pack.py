"""Density-filtered protocol and interleaved-trajectory documents -> isolated packed batches.

Consumes the corpus written by `labbench-posttrain`'s `build_interleaved_protocol_dataset.py`:

- `protocols.jsonl` rows carry `protocol_id`, `clean_steps` / `enriched_steps` and a `density`
  report (`density_score`, `flags`, per-1k action / quantity / transition / wait rates);
- `trajectories.jsonl` rows follow the `protocol-trajectory/v1` schema (time-ordered events on a
  shared arm and deck, with time padding around tight windows) and carry a rendered `text`.

Protocols are filtered on physical-action density; trajectories are kept only if every protocol
they interleave survived the filter. Each document becomes one segment, documents longer than
`max_tokens` are split into independent chunks (never silently left-truncated), and segments are
packed with `pack_token_sequences` (position reset + block-diagonal mask) and exposed with a flat
`cu_seqlens` for varlen attention.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional, Sequence

import torch

from src.tasks.packing import (
    flat_varlen_metadata,
    optimized_best_fit_decreasing_bins,
    pack_token_sequences,
    validate_packed_isolation,
)

TRAJECTORY_SCHEMA = "protocol-trajectory/v1"


def load_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@dataclass
class DensityFilter:
    min_density_score: float = 40.0
    drop_flags: tuple[str, ...] = ("filler_heavy",)
    min_actions_per_1k: float = 0.0
    min_steps: int = 2

    def reason(self, row: dict) -> Optional[str]:
        dens = row.get("density") or {}
        steps = row.get("clean_steps") or row.get("steps") or []
        if len(steps) < self.min_steps:
            return "too_few_steps"
        flags = set(dens.get("flags") or [])
        for f in self.drop_flags:
            if f in flags:
                return f
        if float(dens.get("density_score", 0.0)) < self.min_density_score:
            return "low_density_score"
        if float(dens.get("actions_per_1k", 0.0)) < self.min_actions_per_1k:
            return "low_action_density"
        return None


@dataclass
class DocumentSet:
    documents: list[dict] = field(default_factory=list)
    dropped: dict[str, int] = field(default_factory=dict)


def protocol_text(row: dict, *, view: str = "enriched_steps") -> str:
    steps = row.get(view) or row.get("clean_steps") or row.get("steps") or []
    if isinstance(steps, str):
        steps = [steps]
    return f"<protocol id={row.get('protocol_id', row.get('id', '?'))}>\n" + "\n".join(str(s) for s in steps)


def trajectory_text(row: dict) -> str:
    if row.get("text"):
        return str(row["text"])
    lines = [f"<trajectory id={row.get('trajectory_id', '?')} protocols={len(row.get('protocol_ids', []))}>"]
    alias = {pid: f"P{i + 1}" for i, pid in enumerate(row.get("protocol_ids", []))}
    for e in row.get("events", []):
        pad = f" pad={e['pad_class']}" if e.get("pad_class") else ""
        lines.append(f"[{e['t_start']:.0f}-{e['t_end']:.0f}] {alias.get(e['protocol_id'], '?')}.op{int(e['op_index']) + 1} "
                     f"{str(e['kind']).upper()} {e['resource']}{pad} | {e.get('text', '')}")
    return "\n".join(lines)


def select_documents(
    protocols: Iterable[dict],
    trajectories: Iterable[dict] = (),
    *,
    density_filter: Optional[DensityFilter] = None,
    protocol_view: str = "enriched_steps",
    include_protocols: bool = True,
) -> DocumentSet:
    """Apply the density filter and return `{"key", "kind", "text"}` documents."""
    flt = density_filter or DensityFilter()
    out = DocumentSet()
    kept: set[str] = set()
    for row in protocols:
        why = flt.reason(row)
        pid = str(row.get("protocol_id", row.get("id")))
        if why:
            out.dropped[why] = out.dropped.get(why, 0) + 1
            continue
        kept.add(pid)
        if include_protocols:
            out.documents.append({"key": f"protocol:{pid}", "kind": "protocol", "text": protocol_text(row, view=protocol_view)})
    for row in trajectories:
        if row.get("schema", TRAJECTORY_SCHEMA) != TRAJECTORY_SCHEMA:
            out.dropped["bad_schema"] = out.dropped.get("bad_schema", 0) + 1
            continue
        if not all(str(p) in kept for p in row.get("protocol_ids", [])):
            out.dropped["trajectory_member_dropped"] = out.dropped.get("trajectory_member_dropped", 0) + 1
            continue
        out.documents.append({"key": f"trajectory:{row.get('trajectory_id')}", "kind": "trajectory", "text": trajectory_text(row)})
    return out


def documents_to_items(
    documents: Sequence[dict],
    encode: Callable[[str], list[int]],
    *,
    max_tokens: int,
    min_tokens: int = 2,
) -> list[dict]:
    """Tokenize documents into SFT items; long documents become several independent chunks."""
    items: list[dict] = []
    for doc in documents:
        ids = [int(t) for t in encode(doc["text"])]
        for k, start in enumerate(range(0, len(ids), max_tokens)):
            chunk = ids[start:start + max_tokens]
            if len(chunk) < min_tokens:
                continue
            items.append({"input_ids": chunk, "completion_mask": [1.0] * len(chunk), "key": f"{doc['key']}@{k}", "kind": doc["kind"]})
    return items


def pack_protocol_items(
    items: Sequence[dict],
    *,
    max_tokens: int,
    pad_token_id: int = 0,
    strategy: str = "obfd",
    mask_dtype: torch.dtype = torch.float32,
    check: bool = True,
) -> dict:
    """Pack items with per-segment isolation and attach flat varlen metadata and segment keys."""
    batch = pack_token_sequences(items, max_tokens=max_tokens, pad_token_id=pad_token_id, strategy=strategy,
                                 mask_dtype=mask_dtype, reset_position_ids=True, block_diagonal_mask=True)
    if check:
        errors = validate_packed_isolation(batch)
        if errors:
            raise AssertionError("packed batch is not isolated: " + "; ".join(errors[:5]))
    batch["segment_keys"] = [it.get("key", str(i)) for i, it in enumerate(items)]
    batch["varlen"] = flat_varlen_metadata(batch)
    return batch


def iter_packed_batches(
    items: Sequence[dict],
    *,
    max_tokens: int,
    rows_per_batch: int = 1,
    pad_token_id: int = 0,
    mask_dtype: torch.dtype = torch.float32,
    check: bool = True,
) -> Iterator[dict]:
    """Bin all items once (OBFD over the whole corpus), then yield isolated batches of `rows_per_batch` rows.

    Binning globally keeps packing efficiency high, while materialising the `(B, 1, T, T)` mask only
    per micro-batch keeps memory bounded.
    """
    bins = optimized_best_fit_decreasing_bins([len(it["input_ids"]) for it in items], max_tokens=max_tokens)
    for start in range(0, len(bins), rows_per_batch):
        group = bins[start:start + rows_per_batch]
        flat = [i for row in group for i in row]
        local = {g: k for k, g in enumerate(flat)}
        sub = [items[i] for i in flat]
        batch = pack_token_sequences(sub, max_tokens=max_tokens, pad_token_id=pad_token_id, mask_dtype=mask_dtype,
                                     precomputed_bins=[[local[i] for i in row] for row in group],
                                     reset_position_ids=True, block_diagonal_mask=True, pad_to_max_tokens=True)
        if check:
            errors = validate_packed_isolation(batch)
            if errors:
                raise AssertionError("packed batch is not isolated: " + "; ".join(errors[:5]))
        batch["segment_keys"] = [it.get("key", str(i)) for i, it in zip(flat, sub)]
        batch["varlen"] = flat_varlen_metadata(batch)
        yield batch


def corpus_items(
    corpus_dir: str | Path,
    encode: Callable[[str], list[int]],
    *,
    max_tokens: int = 4096,
    density_filter: Optional[DensityFilter] = None,
    include_protocols: bool = True,
) -> tuple[list[dict], dict]:
    """Load, density-filter and tokenize a corpus directory; returns `(items, stats)`."""
    corpus_dir = Path(corpus_dir)
    protocols = load_jsonl(corpus_dir / "protocols.jsonl")
    traj_path = corpus_dir / "trajectories.jsonl"
    trajectories = load_jsonl(traj_path) if traj_path.exists() else []
    docs = select_documents(protocols, trajectories, density_filter=density_filter, include_protocols=include_protocols)
    items = documents_to_items(docs.documents, encode, max_tokens=max_tokens)
    lengths = [len(it["input_ids"]) for it in items]
    bins = optimized_best_fit_decreasing_bins(lengths, max_tokens=max_tokens) if items else []
    stats = {
        "n_protocols_in": len(protocols),
        "n_trajectories_in": len(trajectories),
        "n_documents": len(docs.documents),
        "n_trajectory_documents": sum(d["kind"] == "trajectory" for d in docs.documents),
        "n_segments": len(items),
        "dropped": docs.dropped,
        "tokens": int(sum(lengths)),
        "rows": len(bins),
        "packing_efficiency": round(sum(lengths) / max(1, len(bins) * max_tokens), 4),
    }
    return items, stats


def build_from_corpus(
    corpus_dir: str | Path,
    encode: Callable[[str], list[int]],
    *,
    max_tokens: int = 4096,
    density_filter: Optional[DensityFilter] = None,
    include_protocols: bool = True,
    pad_token_id: int = 0,
) -> dict:
    """Pack a whole (small) corpus into one batch; use `corpus_items` + `iter_packed_batches` at scale."""
    corpus_dir = Path(corpus_dir)
    protocols = load_jsonl(corpus_dir / "protocols.jsonl")
    traj_path = corpus_dir / "trajectories.jsonl"
    trajectories = load_jsonl(traj_path) if traj_path.exists() else []
    docs = select_documents(protocols, trajectories, density_filter=density_filter, include_protocols=include_protocols)
    items = documents_to_items(docs.documents, encode, max_tokens=max_tokens)
    batch = pack_protocol_items(items, max_tokens=max_tokens, pad_token_id=pad_token_id)
    batch["dropped"] = docs.dropped
    batch["n_documents"] = len(docs.documents)
    return batch
