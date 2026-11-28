"""Evaluate a packaged v0 checkpoint on TensorQA-v0 (full splits or exact item subsets).

  python scripts/09_eval_checkpoint.py --ckpt checkpoints/v0/ylm_matscibert_s0.pt
  python scripts/09_eval_checkpoint.py --ckpt checkpoints/v0/ylm_matscibert_s0.pt --demo
  python scripts/09_eval_checkpoint.py --ckpt checkpoints/v0/ylm_matscibert_s0.pt --eval-ids checkpoints/generative_v0/eval_ids.json

Needs data/qm9_xtb.pkl and data/tensorqa_v0.json (plus data/text_<name>.pt, or embeds unique subset
questions on the fly when --eval-ids / --generative-v0-subset is used and the text cache is absent).
Checkpoints are made by scripts/10_package_checkpoints.py.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import pickle
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import src  # noqa: E402, F401
from e3nn import o3  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.model import YLM  # noqa: E402
from src.provenance import file_sha256  # noqa: E402
from src.toolkit.ingest import AU_DIPOLE_TO_DEBYE, AU_FORCE_TO_EV_ANG  # noqa: E402

spec = importlib.util.spec_from_file_location("train04", os.path.join(ROOT, "scripts", "04_train.py"))
train04 = importlib.util.module_from_spec(spec)
assert spec is not None and spec.loader is not None
spec.loader.exec_module(train04)

TEXT_MODELS = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "matscibert": "m3rg-iitd/matscibert",
}


def build_generative_v0_eval_ids(
    labels: list[dict],
    questions: list[dict],
    *,
    test_size: int = 200,
    seed: int = 0,
) -> dict[str, list[int]]:
    """Reproduce the exact global question IDs evaluated by scripts/65_train_generative_ylm.py.

    Matches `make_examples(labels, qs, split, test_size, seed=seed + offset)` where `offset=2` for
    `test` and `offset=3` for `test_heldout`.
    """
    out: dict[str, list[int]] = {}
    for split, offset in (("test", 2), ("test_heldout", 3)):
        rng = random.Random(seed + offset)
        dip_qs = [(gid, q) for gid, q in enumerate(questions) if q["split"] == split and q["task"] == "dipole"]
        frc_qs = [(gid, q) for gid, q in enumerate(questions) if q["split"] == split and q["task"] == "force"]
        rng.shuffle(dip_qs)
        rng.shuffle(frc_qs)
        half = test_size // 2
        selected = dip_qs[:half] + frc_qs[: test_size - half]
        rng.shuffle(selected)

        kept_ids: list[int] = []
        for gid, q in selected:
            lab = labels[int(q["mol"])]
            if q["task"] == "dipole":
                vec_phys = np.asarray(lab["dipole"], dtype=np.float64) * AU_DIPOLE_TO_DEBYE
            else:
                vec_phys = np.asarray(lab["forces"][int(q["atom"])], dtype=np.float64) * AU_FORCE_TO_EV_ANG
            if not np.isfinite(vec_phys).all() or np.linalg.norm(vec_phys) < 0.05:
                continue
            kept_ids.append(int(gid))
        out[split] = kept_ids
    return out


def parse_eval_ids_payload(payload: dict) -> tuple[str, dict[str, list[int]]]:
    """Accept either `{split: [global_ids]}` or `{"id_space": ..., "splits": {split: [ids]}}`."""
    if "splits" in payload and isinstance(payload["splits"], dict):
        id_space = str(payload.get("id_space", "global"))
        splits_map = {str(k): [int(i) for i in v] for k, v in payload["splits"].items()}
    else:
        id_space = "global"
        splits_map = {str(k): [int(i) for i in v] for k, v in payload.items() if isinstance(v, list)}
    if id_space not in {"global", "split_index"}:
        raise ValueError(f"Unsupported eval-ids id_space: {id_space!r}")
    return id_space, splits_map


def subset_split_by_ids(
    full_split: dict[str, torch.Tensor],
    questions: list[dict],
    split_name: str,
    wanted_ids: list[int],
    *,
    id_space: str = "global",
) -> dict[str, torch.Tensor]:
    """Select an ordered subset of `full_split` matching `wanted_ids` (`global` or `split_index`)."""
    if id_space == "global":
        global_to_local = {}
        local_idx = 0
        for gid, q in enumerate(questions):
            if q["split"] == split_name:
                global_to_local[gid] = local_idx
                local_idx += 1
        missing = [gid for gid in wanted_ids if gid not in global_to_local]
        if missing:
            raise ValueError(f"{len(missing)} global IDs not in split {split_name!r} (first: {missing[0]})")
        idx = torch.tensor([global_to_local[gid] for gid in wanted_ids], dtype=torch.long)
    else:
        n_sp = len(full_split["mol"])
        bad = [i for i in wanted_ids if i < 0 or i >= n_sp]
        if bad:
            raise ValueError(f"Out-of-range split_index IDs for {split_name!r}: {bad[:3]}")
        idx = torch.tensor(wanted_ids, dtype=torch.long)
    return {k: (v[idx] if torch.is_tensor(v) else v) for k, v in full_split.items()}


@torch.no_grad()
def build_on_the_fly_text_cache(questions: list[dict], text_name: str, needed_strings: set[str]) -> dict:
    """Embed `needed_strings` with the frozen HF encoder exactly as in scripts/03_embed_text.py."""
    from transformers import AutoModel, AutoTokenizer

    hf_name = TEXT_MODELS[text_name]
    tok = AutoTokenizer.from_pretrained(hf_name)
    lm = AutoModel.from_pretrained(hf_name).eval()
    dim = int(lm.config.hidden_size)
    all_unique = sorted({q["question"] for q in questions})
    states = {}
    dummy = torch.zeros((1, dim), dtype=torch.float32)
    for q_str in all_unique:
        if q_str in needed_strings:
            enc = tok(q_str, return_tensors="pt")
            states[q_str] = lm(**enc).last_hidden_state[0].clone().cpu()
        else:
            states[q_str] = dummy
    return {"dim": dim, "states": states}


def add_physical_units_and_counts(eval_res: dict, split_dict: dict[str, torch.Tensor]) -> dict:
    """Attach `n` per task and physical-unit MAEs (`mae_debye`, `mae_ev_ang`) for direct comparison."""
    enriched = json.loads(json.dumps(eval_res))
    task_t = split_dict["task"]
    n_dip = int((task_t == 0).sum().item())
    n_frc = int((task_t == 1).sum().item())
    if "dipole" in enriched:
        enriched["dipole"]["n"] = n_dip
        enriched["dipole"]["mae_debye"] = float(enriched["dipole"]["mae"]) * AU_DIPOLE_TO_DEBYE
    if "force" in enriched:
        enriched["force"]["n"] = n_frc
        enriched["force"]["mae_ev_ang"] = float(enriched["force"]["mae"]) * AU_FORCE_TO_EV_ANG
    return enriched


def main(argv: list[str] | None = None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--splits", nargs="+", default=["test", "test_heldout"])
    p.add_argument("--eval_rotations", type=int, default=32)
    p.add_argument("--reflections", action="store_true")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--demo", action="store_true", help="print one force question under a random rotation")
    p.add_argument("--data_dir", default=os.path.join(ROOT, "data"))
    p.add_argument("--labels", default=None, help="override path to qm9_xtb.pkl")
    p.add_argument("--questions", default=None, help="override path to tensorqa_v0.json")
    p.add_argument("--text_cache", default=None, help="override path to text_<name>.pt")
    p.add_argument(
        "--eval-ids",
        "--eval_ids",
        dest="eval_ids",
        default=None,
        help="JSON file mapping split names to ordered question IDs to score",
    )
    p.add_argument(
        "--generative-v0-subset",
        action="store_true",
        help="Evaluate on the exact 200 test and 200 test_heldout IDs used by scripts/65_train_generative_ylm.py",
    )
    p.add_argument("--save-eval-ids", default=None, help="Optional path to write resolved eval_ids JSON")
    p.add_argument("--out", default=None, help="Optional path to write JSON evaluation summary")
    args = p.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    text = ck["text"]
    labels_path = args.labels or f"{args.data_dir}/qm9_xtb.pkl"
    questions_path = args.questions or f"{args.data_dir}/tensorqa_v0.json"
    text_path = None if text == "taskid" else (args.text_cache or f"{args.data_dir}/text_{text}.pt")

    questions_raw = json.load(open(questions_path, encoding="utf-8"))
    eval_ids_map: dict[str, list[int]] | None = None
    id_space = "global"
    if args.eval_ids and args.generative_v0_subset:
        raise ValueError("Pass at most one of --eval-ids and --generative-v0-subset")
    if args.eval_ids:
        raw_ids = json.loads(Path(args.eval_ids).read_text(encoding="utf-8"))
        id_space, eval_ids_map = parse_eval_ids_payload(raw_ids)
    elif args.generative_v0_subset:
        labels_raw = pickle.load(open(labels_path, "rb"))
        eval_ids_map = build_generative_v0_eval_ids(labels_raw, questions_raw)
        id_space = "global"

    if args.save_eval_ids and eval_ids_map is not None:
        ids_payload = {
            "id_space": id_space,
            "generator": "scripts/65_train_generative_ylm.py:make_examples(test_size=200, seed=0)",
            "questions_sha256": file_sha256(questions_path),
            "ids_sha256": hashlib.sha256(
                json.dumps(eval_ids_map, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
            "splits": eval_ids_map,
        }
        save_p = Path(args.save_eval_ids)
        save_p.parent.mkdir(parents=True, exist_ok=True)
        save_p.write_text(json.dumps(ids_payload, indent=2) + "\n", encoding="utf-8")

    temp_text_file: Path | None = None
    if text_path is not None and not os.path.exists(text_path):
        if eval_ids_map is not None:
            needed_q: set[str] = set()
            for sp_name in args.splits:
                if sp_name not in eval_ids_map:
                    continue
                if id_space == "global":
                    for gid in eval_ids_map[sp_name]:
                        needed_q.add(questions_raw[gid]["question"])
                else:
                    sp_qs = [q for q in questions_raw if q["split"] == sp_name]
                    for loc_i in eval_ids_map[sp_name]:
                        needed_q.add(sp_qs[loc_i]["question"])
        else:
            needed_q = {q["question"] for q in questions_raw if q["split"] in set(args.splits)}
        cache_obj = build_on_the_fly_text_cache(questions_raw, text, needed_q)
        import tempfile

        fd, tmp_name = tempfile.mkstemp(suffix=f"_{text}.pt")
        os.close(fd)
        temp_text_file = Path(tmp_name)
        torch.save(cache_obj, temp_text_file)
        text_path = str(temp_text_file)

    try:
        data, splits = train04.load_data(labels_path, questions_path, text_path)
    finally:
        if temp_text_file is not None and temp_text_file.exists():
            temp_text_file.unlink()

    if eval_ids_map is not None:
        for sp_name in args.splits:
            if sp_name not in eval_ids_map:
                raise ValueError(f"Split {sp_name!r} missing from eval_ids ({sorted(eval_ids_map)})")
            splits[sp_name] = subset_split_by_ids(
                splits[sp_name], questions_raw, sp_name, eval_ids_map[sp_name], id_space=id_space
            )

    config = ck.get("args", {})
    tiny = (
        dict(hidden_irreps="8x0e + 2x0o + 4x1o + 2x1e + 2x2e", cross_irreps="4x0e + 4x1o + 2x1e + 2x2e")
        if config.get("tiny")
        else {}
    )
    model = YLM(
        text_dim=data["text_dim"],
        text_mode="taskid" if text == "taskid" else "text",
        option=config.get("option", "A"),
        b_score_mode=config.get("b_score_mode", "legacy"),
        c_tp_mode=config.get("c_tp_mode", "fully_connected"),
        legacy_odd_scalars=config.get("legacy_odd_scalars", False),
        n_cross_layers=config.get("n_cross_layers", 1),
        **tiny,
    ).to(device)
    model.load_state_dict(ck["state_dict"])
    scale = torch.tensor(ck["scale"])
    print(f"checkpoint {args.ckpt} | text={text} | seed={ck.get('seed')} | device={device}")

    summary_out = {
        "checkpoint": str(args.ckpt).replace("\\", "/"),
        "checkpoint_sha256": file_sha256(args.ckpt),
        "text": text,
        "seed": ck.get("seed"),
        "eval_rotations": int(args.eval_rotations),
        "reflections": bool(args.reflections),
        "subset_mode": (
            "generative_v0_subset"
            if args.generative_v0_subset
            else (str(args.eval_ids).replace("\\", "/") if args.eval_ids else "full_split")
        ),
        "splits": {},
    }
    if eval_ids_map is not None:
        summary_out["id_space"] = id_space
        summary_out["n_eval_ids"] = {k: len(v) for k, v in eval_ids_map.items()}

    for split in args.splits:
        r = train04.evaluate(
            model,
            data,
            splits[split],
            scale,
            device,
            n_rot=args.eval_rotations,
            batch_size=args.batch_size,
            reflection=args.reflections,
        )
        r_out = add_physical_units_and_counts(r, splits[split]) if eval_ids_map is not None else r
        summary_out["splits"][split] = r_out
        print(split, json.dumps(r_out))

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary_out, indent=2) + "\n", encoding="utf-8")

    if args.demo:
        q = next(q for q in questions_raw if q["split"] == "test" and q["task"] == "force")
        print("\nQuestion:", q["question"])
        sp = splits["test"]
        idx = torch.tensor(
            [next(i for i in range(len(sp["mol"])) if sp["atom"][i] == q["atom"] and sp["mol"][i] == q["mol"])]
        )
        R = o3.rand_matrix()
        model.eval()
        with torch.no_grad():
            (y0, _), (y1, _) = [model(*train04.get_batch(data, sp, idx, device, Rm)[0]) for Rm in (torch.eye(3), R)]
        y0, y1 = (y0 * scale[1]).cpu()[0], (y1 * scale[1]).cpu()[0]
        print("force, original frame :", y0.tolist())
        print("force, molecule rotated:", y1.tolist())
        print("R @ original           :", (R @ y0).tolist())
        print("difference             :", (y1 - R @ y0).norm().item())

    return summary_out


if __name__ == "__main__":
    main()
