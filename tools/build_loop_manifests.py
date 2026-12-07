"""Freeze fit/val/calibration/navtest log manifests for Loop Evolution (plan v2 §7.3).

Splits by driving log, derived deterministically from the official
default_train_val_test_log_split.yaml:
  calibration = last --calibration-logs entries of official train_logs
  fit         = official train_logs minus calibration
  val         = official val_logs (unchanged)
  test        = official test_logs (navtest, untouched)
Asserts pairwise disjointness and writes loop_evolution_log_split.yaml next to
the official split. Re-run only to regenerate; the frozen file is the manifest.
"""
import argparse
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
CFG = HERE.parent / "navsim/planning/script/config/training"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibration-logs", type=int, default=16)
    args = ap.parse_args()
    official = yaml.safe_load((CFG / "default_train_val_test_log_split.yaml").read_text())
    train, val, test = official["train_logs"], official["val_logs"], official["test_logs"]
    cal = train[-args.calibration_logs:]
    fit = train[:-args.calibration_logs]
    sets = {"fit": set(fit), "val": set(val), "calibration": set(cal), "navtest": set(test)}
    names = list(sets)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert not (sets[names[i]] & sets[names[j]]), f"{names[i]} intersects {names[j]}"
    out = {"train_logs": fit, "val_logs": val, "calibration_logs": cal, "test_logs": test}
    path = CFG / "loop_evolution_log_split.yaml"
    path.write_text(yaml.safe_dump(out, sort_keys=False))
    print(f"wrote {path}: fit={len(fit)} val={len(val)} calibration={len(cal)} navtest={len(test)}")


if __name__ == "__main__":
    main()