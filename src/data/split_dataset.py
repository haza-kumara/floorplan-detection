"""Leakage-free stratified Train/Val/Test split generator (Anggota 1).

Usage:
    python -m src.data.split_dataset
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image

from src.data.audit_dataset import pair_image_mask_files


def _resolution_tier(width: int, height: int) -> str:
    max_dim = max(width, height)
    if max_dim >= 5000:
        return "ultra_hires"
    if max_dim >= 3000:
        return "high_res"
    return "std_res"


def _compute_image_signature(path: Path) -> Tuple[str, np.ndarray, Tuple[int, int]]:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    md5 = h.hexdigest()

    with Image.open(path) as img:
        w, h_px = img.size
        gray = np.asarray(img.convert("L"), dtype=np.uint8)
    sig = cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    return md5, sig, (w, h_px)


def _group_duplicates(
    pairs: Sequence[Tuple[Path, Path]],
    mad_threshold: float = 3.0,
) -> List[Dict[str, Any]]:
    """Group exact or near-duplicate X images together so they never split across sets."""
    records = []
    for xp, yp in pairs:
        md5, sig, (w, h) = _compute_image_signature(xp)
        records.append(
            {
                "sample_id": xp.stem,
                "x_path": xp,
                "y_path": yp,
                "md5": md5,
                "sig": sig,
                "tier": _resolution_tier(w, h),
            }
        )

    n = len(records)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    for i in range(n):
        for j in range(i + 1, n):
            if records[i]["md5"] == records[j]["md5"]:
                union(i, j)
            else:
                mad = float(np.mean(np.abs(records[i]["sig"] - records[j]["sig"])))
                if mad < mad_threshold:
                    union(i, j)

    groups_map: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for idx, rec in enumerate(records):
        groups_map[find(idx)].append(rec)

    grouped: List[Dict[str, Any]] = []
    for g_idx, members in enumerate(groups_map.values()):
        grouped.append(
            {
                "group_id": g_idx,
                "tier": members[0]["tier"],
                "members": members,
            }
        )
    return grouped


def create_splits(
    image_dir: Union[str, Path] = "dataset/raw/X",
    mask_dir: Union[str, Path] = "dataset/raw/Y",
    output_json: Union[str, Path] = "dataset/splits/splits.json",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    root_dir: Union[str, Path] = ".",
) -> Dict[str, Any]:
    """Create deterministic, duplicate-aware, stratified train/val/test splits."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    pairs, x_only, y_only = pair_image_mask_files(image_dir, mask_dir)
    if x_only or y_only:
        raise RuntimeError(
            f"Unmatched files detected! X-only={len(x_only)}, Y-only={len(y_only)}"
        )

    groups = _group_duplicates(pairs)
    by_tier: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for grp in groups:
        by_tier[grp["tier"]].append(grp)

    rng = np.random.default_rng(seed)
    split_records: Dict[str, List[Dict[str, Any]]] = {
        "train": [],
        "val": [],
        "test": [],
    }

    root = Path(root_dir).resolve()

    def _rel_posix(p: Path) -> str:
        try:
            return p.resolve().relative_to(root).as_posix()
        except ValueError:
            return p.as_posix()

    for tier in sorted(by_tier.keys()):
        tier_groups = list(by_tier[tier])
        perm = rng.permutation(len(tier_groups))
        shuffled = [tier_groups[i] for i in perm]

        n_g = len(shuffled)
        n_val = max(1, int(round(n_g * val_ratio))) if n_g >= 3 else 0
        n_test = max(1, int(round(n_g * test_ratio))) if n_g >= 3 else 0
        n_train = max(0, n_g - n_val - n_test)

        allocs = [
            ("train", shuffled[:n_train]),
            ("val", shuffled[n_train : n_train + n_val]),
            ("test", shuffled[n_train + n_val :]),
        ]
        for split_name, grp_list in allocs:
            for grp in grp_list:
                for m in grp["members"]:
                    split_records[split_name].append(
                        {
                            "sample_id": m["sample_id"],
                            "image": _rel_posix(m["x_path"]),
                            "mask": _rel_posix(m["y_path"]),
                            "tier": m["tier"],
                            "duplicate_group": grp["group_id"],
                        }
                    )

    # Sort each split deterministically by numeric sample_id for clean diffs
    for split_name in split_records:
        split_records[split_name].sort(
            key=lambda r: (0, int(r["sample_id"]))
            if r["sample_id"].isdigit()
            else (1, r["sample_id"])
        )

    # Verify strict zero-leakage and complete coverage
    train_ids = {r["sample_id"] for r in split_records["train"]}
    val_ids = {r["sample_id"] for r in split_records["val"]}
    test_ids = {r["sample_id"] for r in split_records["test"]}
    assert train_ids.isdisjoint(val_ids), "Data leakage between train and val!"
    assert train_ids.isdisjoint(test_ids), "Data leakage between train and test!"
    assert val_ids.isdisjoint(test_ids), "Data leakage between val and test!"
    assert len(train_ids) + len(val_ids) + len(test_ids) == len(pairs)

    payload: Dict[str, Any] = {
        "seed": seed,
        "ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "total_pairs": len(pairs),
        "duplicate_groups_count": len(groups),
        "counts": {k: len(v) for k, v in split_records.items()},
        "splits": split_records,
    }

    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return payload


if __name__ == "__main__":
    res = create_splits()
    print(
        json.dumps(
            {k: v for k, v in res.items() if k != "splits"},
            indent=2,
        )
    )
