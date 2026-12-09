"""GPT diagnostic: best safety-valid candidate real gain vs identity (baseline anchor),
bucketed by baseline anchor score. Tells whether hard scenes have positive-gain candidates
(evolution potential) and whether easy scenes' best candidate gain is ~0 (preserve).

Usage: python local_repro/analyze_offline_candidates.py exp/offline_edits_768.pt
"""
import sys
import torch
import numpy as np


def main(path):
    recs = torch.load(path, weights_only=True)
    rows = []
    for r in recs:
        gv = r["geometry_valid"].bool()
        gain = r["raw_gain"]
        anchor = float(r["anchor_score"])
        valid_gain = gain[gv]
        best_valid = float(valid_gain.max()) if valid_gain.numel() else 0.0
        n_pos = int((valid_gain > 0.01).sum())
        # best among non-identity valid candidates (identity is index 0)
        nonid = gv.clone(); nonid[0] = False
        best_nonid = float(gain[nonid].max()) if nonid.any() else 0.0
        rows.append((anchor, best_valid, best_nonid, n_pos))
    a = np.array([r[0] for r in rows])
    bv = np.array([r[1] for r in rows])
    bn = np.array([r[2] for r in rows])
    np_ = np.array([r[3] for r in rows])
    print(f"scenes={len(rows)}")
    for name, lo, hi in [("hard", -1, 0.5), ("medium", 0.5, 0.8), ("easy", 0.8, 2)]:
        m = (a >= lo) & (a < hi)
        if m.sum() == 0:
            continue
        print(f"\n{name} n={m.sum()} anchor_mean={a[m].mean():.3f}")
        print(f"  best_valid_gain mean={bv[m].mean():.4f} pct[50,90]={np.percentile(bv[m],[50,90]).round(4)}")
        print(f"  best_nonidentity_gain mean={bn[m].mean():.4f} pct[50,90]={np.percentile(bn[m],[50,90]).round(4)}")
        print(f"  #positive(>0.01)cand mean={np_[m].mean():.2f}  scenes_with_pos={(np_[m]>0).mean()*100:.1f}%")
        print(f"  best_valid>0.01 fraction={(bv[m]>0.01).mean()*100:.1f}%")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "exp/offline_edits_768.pt")