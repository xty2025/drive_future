"""Calibrate the preserve threshold from a DRIVOR_DUMP_DIAG eval pickle.

Merges per-token teacher_root_pred / selected generation with the official-clean
navtest score, then reports the teacher pred distribution per difficulty bucket and
what was actually selected. This reveals the teacher's true pred_pdms scale so the
preserve threshold can be set to protect easy scenes (instead of guessing).

Usage: python calibrate_preserve.py <diag.pkl> <official_clean.csv>
"""
import sys
import pickle
import numpy as np
import pandas as pd


def bucket(s):
    if s < 0.5:
        return "hard"
    if s <= 0.8:
        return "medium"
    return "easy"


if __name__ == "__main__":
    diag = pickle.load(open(sys.argv[1], "rb"))
    off = pd.read_csv(sys.argv[2])
    off = off[off.token != "average"][["token", "score"]]
    rows = []
    for tok, v in diag.items():
        if "teacher_root_pred" not in v:
            continue
        sel = int(v["selected"]) if "selected" in v else -1
        gen = int(v["generation"][sel]) if ("generation" in v and sel >= 0) else -1
        rows.append({"token": tok, "trp": float(v["teacher_root_pred"]),
                     "sel_gen": gen,
                     "gmax": int(v["gmax"]) if "gmax" in v else -1})
    df = pd.DataFrame(rows).merge(off, on="token")
    df["bucket"] = df.score.map(bucket)
    print(f"matched {len(df)} scenes with teacher_root_pred")
    for b in ("hard", "medium", "easy"):
        sub = df[df.bucket == b]
        if len(sub) == 0:
            continue
        q = np.percentile(sub.trp, [5, 25, 50, 75, 95])
        print(f"\n{b:6s} n={len(sub):4d} official_mean={sub.score.mean():.3f}")
        print(f"  teacher_root_pred pct[5,25,50,75,95]="
              f"{q[0]:.2f},{q[1]:.2f},{q[2]:.2f},{q[3]:.2f},{q[4]:.2f}")
        print(f"  selected child(gen>0): {(sub.sel_gen > 0).mean()*100:.1f}%  "
              f"gmax==0(preserved): {(sub.gmax == 0).mean()*100:.1f}%")
    # threshold sweep: fraction of each bucket preserved (teacher_root_pred > thr)
    print("\nthreshold sweep (fraction preserved = teacher_root_pred > thr):")
    for thr in (4, 5, 6, 7, 8, 9, 10, 11):
        line = f"  thr={thr:2d}: "
        for b in ("hard", "medium", "easy"):
            sub = df[df.bucket == b]
            line += f"{b}={(sub.trp > thr).mean()*100:5.1f}%  "
        print(line)