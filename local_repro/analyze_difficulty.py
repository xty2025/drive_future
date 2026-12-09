"""Per-scene difficulty analysis: candidate navtest CSV vs baseline CSV.

Buckets by BASELINE score (hard<0.5, medium 0.5-0.8, easy>0.8) so we can verify
the core goal: hard scenes gain while easy scenes do NOT drift. Reports per-bucket
mean gain (points = 100*score), fraction of scenes worse, and overall gain.

Usage: python analyze_difficulty.py <baseline.csv> <candidate.csv> [candidate2.csv ...]
"""
import sys
import pandas as pd


def load(path):
    df = pd.read_csv(path)
    df = df[df["token"] != "average"].copy()
    return df[["token", "score"]].rename(columns={"score": "s"})


def bucket(s):
    if s < 0.5:
        return "hard"
    if s <= 0.8:
        return "medium"
    return "easy"


def report(base, cand, name):
    m = base.merge(cand, on="token", suffixes=("_b", "_c"))
    m["gain"] = (m["s_c"] - m["s_b"]) * 100.0
    m["bucket"] = m["s_b"].map(bucket)
    print(f"\n=== {name}  (matched {len(m)} scenes) ===")
    print(f"overall: base {m['s_b'].mean():.4f} -> cand {m['s_c'].mean():.4f} "
          f"| gain {m['gain'].mean():+.2f} pts | worse {(m['gain'] < -1e-9).mean()*100:.1f}%")
    for b in ("hard", "medium", "easy"):
        sub = m[m["bucket"] == b]
        if len(sub) == 0:
            continue
        print(f"  {b:6s} n={len(sub):4d} base {sub['s_b'].mean():.4f} "
              f"cand {sub['s_c'].mean():.4f} gain {sub['gain'].mean():+6.2f} pts "
              f"worse {(sub['gain'] < -1e-9).mean()*100:5.1f}% "
              f"better {(sub['gain'] > 1e-9).mean()*100:5.1f}%")
    return m


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    base = load(sys.argv[1])
    for path in sys.argv[2:]:
        report(base, load(path), path)