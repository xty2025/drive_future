#!/usr/bin/env python3
"""Build a nested quarter train split from the audited real half-split metadata.

No new random split, image decoding, trajectory changes, or validation sampling.
The half selector is applied twice, preserving its per-log chronological rule.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "navsim/planning/script/config"
spec = importlib.util.spec_from_file_location("quarter_half_builder", ROOT / "tools/build_navtrain_half.py")
half = importlib.util.module_from_spec(spec)
spec.loader.exec_module(half)


def nested_quarter(logs: np.ndarray, timestamps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    selected_half = half.log_time_alternating(logs, timestamps)
    half_indices = np.flatnonzero(selected_half)
    selected_quarter = np.zeros(len(logs), dtype=bool)
    selected_quarter[half_indices[half.log_time_alternating(logs[half_indices], timestamps[half_indices])]] = True
    if selected_quarter.sum() != (len(logs) + 3) // 4:
        raise AssertionError("Quarter split did not reach ceil(N/4)")
    return selected_half, selected_quarter


def write_filter(source: Path, output: Path, tokens: list[str]) -> None:
    # Preserve every geometry/log setting. Quote IDs explicitly: unquoted IDs
    # such as 123e456 can become floats in Hydra and silently drop real scenes.
    source_text = source.read_text()
    section = re.search(r"^tokens:[ \t]*\r?\n", source_text, flags=re.MULTILINE)
    if section is None:
        raise ValueError("Source filter has no tokens section")
    prefix = source_text[:section.start()]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(prefix + "tokens:\n" + "".join("  - '" + t.replace("'", "''") + "'\n" for t in tokens))
    loaded = list(OmegaConf.load(output).tokens)
    if loaded != tokens or not all(isinstance(t, str) for t in loaded):
        raise AssertionError("Hydra token roundtrip changed scene IDs")


def build(output: Path, output_filter: Path) -> dict:
    csv_path = ROOT / "exp/navtrain_half/scene_statistics.csv"
    with csv_path.open() as handle:
        rows = list(csv.DictReader(handle))
    logs = np.asarray([r["log_name"] for r in rows])
    timestamps = np.asarray([int(r["timestamp_us"]) for r in rows], dtype=np.int64)
    selected_half, selected_quarter = nested_quarter(logs, timestamps)
    tokens = [r["token"] for r in rows]
    quarter_tokens = [tokens[i] for i in np.flatnonzero(selected_quarter)]
    original_half = (ROOT / "exp/navtrain_half/selected_train_tokens.txt").read_text().splitlines()
    assert [tokens[i] for i in np.flatnonzero(selected_half)] == original_half
    assert np.array_equal(selected_half, [r["selected_half"] == "1" for r in rows])
    source = CONFIG / "common/train_test_split/scene_filter/navtrain.yaml"
    source_cfg = OmegaConf.to_container(OmegaConf.load(source), resolve=True)
    split = half.read_yaml(CONFIG / "training/default_train_val_test_log_split.yaml")
    token_logs = half.read_token_logs(ROOT.parent / "data/metric_cache_navtrain/metadata/metric_cache_navtrain_metadata_node_0.csv")
    train_tokens, val_tokens = half.split_tokens(source_cfg, split, token_logs)
    assert tokens == train_tokens
    assert len(train_tokens) == 85109 and len(quarter_tokens) == 21278 and len(val_tokens) == 18179
    keep = set(quarter_tokens) | set(val_tokens)
    write_filter(source, output_filter, [t for t in source_cfg["tokens"] if t in keep])
    new_cfg = OmegaConf.to_container(OmegaConf.load(output_filter), resolve=True)
    new_train, new_val = half.split_tokens(new_cfg, split, token_logs)
    assert new_train == quarter_tokens and new_val == val_tokens
    assert {k: v for k, v in source_cfg.items() if k != "tokens"} == {k: v for k, v in new_cfg.items() if k != "tokens"}
    assert set(logs[selected_quarter]) == set(logs)
    # The second alternation selects every second retained half-scene, hence
    # every fourth original scene; log-specific phases/quota rounding are kept.
    for log in np.unique(logs):
        indices = np.flatnonzero(logs == log)
        indices = indices[np.argsort(timestamps[indices], kind="stable")]
        assert np.all(np.diff(np.flatnonzero(selected_quarter[indices])) == 4)
    assert set(quarter_tokens) <= set(original_half)
    assert not set(quarter_tokens) & set(val_tokens)
    output.mkdir(parents=True, exist_ok=True)
    (output / "selected_train_tokens.txt").write_text("\n".join(quarter_tokens) + "\n")
    (output / "retained_val_tokens.txt").write_text("\n".join(val_tokens) + "\n")
    counts = {name: dict(Counter(rows[i][name] for i in np.flatnonzero(selected_quarter)))
              for name in ("city", "command", "trajectory_category")}
    audit = dict(ok=True, method="existing_half_then_per_log_time_alternation",
        full_train_scenes=len(train_tokens), half_train_scenes=len(original_half),
        quarter_train_scenes=len(quarter_tokens), validation_scenes=len(val_tokens),
        training_logs=len(set(logs)), quarter_training_logs=len(set(logs[selected_quarter])),
        subset_of_half=True, original_temporal_index_spacing=4, validation_unchanged=True,
        geometry_and_log_lists_unchanged=True, hydra_token_roundtrip_unchanged=True,
        action_poses=8, future_frames=8, registers_per_frame=4, proposal_num=64,
        epochs=25, global_batch=64, optimizer_steps=8325, warmup_steps=832,
        scheduler_dataset_size=21278, split_filter=str(output_filter),
        split_sha256=hashlib.sha256(output_filter.read_bytes()).hexdigest(),
        source_metadata_sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        distributions=counts)
    (output / "validation.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "exp/navtrain_quarter")
    parser.add_argument("--output-filter", type=Path,
        default=CONFIG / "common/train_test_split/scene_filter/navtrain_quarter.yaml")
    args = parser.parse_args()
    result = build(args.output, args.output_filter)
    print(json.dumps({k: v for k, v in result.items() if k != "distributions"}, ensure_ascii=False))
