"""Plan v2 §8 speed acceptance: same card / precision / batch=1, CUDA events,
P50/P95 + peak memory. Baseline = official scorer segment on 64 fixed geometries
(4 blocks, one 64-wide readout). Loop = full online scorer+two edit rounds+
selection on 48 fixed roots (7 waves, readouts 48 h1 + 16 h2 + 64 h3 = 128).
"""
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from navsim.agents.drivoR.drivor_model import DrivoRModel  # noqa: E402


def realistic_roots(n=64, v0=6.0):
    g = torch.zeros(1, n, 8, 3)
    for i in range(n):
        v = v0 * (1 - 0.02 * i)
        psi = 0.0
        x = y = 0.0
        for t in range(8):
            dpsi = 0.01 * ((i % 5) - 2)
            psi_mid = psi + dpsi / 2
            x += v * 0.5 * float(np.cos(psi_mid))
            y += v * 0.5 * float(np.sin(psi_mid))
            psi += dpsi
            g[0, i, t] = torch.tensor([x, y, psi])
    return g


def bench(fn, iters=30, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    return np.percentile(times, 50), np.percentile(times, 95)


def main():
    torch.manual_seed(0)
    base_cfg = OmegaConf.load(ROOT / "navsim/planning/script/config/common/agent/drivoR.yaml").config
    loop_yaml = OmegaConf.load(ROOT / "navsim/planning/script/config/common/agent/drivoR_loop_evolution.yaml")
    loop_cfg = OmegaConf.merge(base_cfg, loop_yaml.config)
    base = DrivoRModel(base_cfg).cuda().eval()
    loop = DrivoRModel(loop_cfg).cuda().eval()
    scene = torch.randn(1, 64, 256, device="cuda")
    ego = torch.randn(1, 1, 256, device="cuda")
    props = realistic_roots(64).cuda()
    v0 = torch.tensor([6.0], device="cuda")

    def baseline_scorer():
        emb = base.pos_embed(props.reshape(1, 64, -1))
        out = base.scorer_attention(emb, scene) + ego
        return base.scorer.score_components(out)

    def loop_online():
        return loop.loop_evolution(props[:, :48], scene, ego, v0)

    with torch.no_grad():
        b50, b95 = bench(baseline_scorer)
        torch.cuda.reset_peak_memory_stats()
        l50, l95 = bench(loop_online)
        peak = torch.cuda.max_memory_allocated() / 1e6
    print(f"baseline scorer-only (64 geom, 4 blocks, 64 readouts): P50={b50:.2f}ms P95={b95:.2f}ms")
    print(f"loop online (48 roots, 7 waves, 128 readouts + edits): P50={l50:.2f}ms P95={l95:.2f}ms")
    print(f"ratio P50={l50/b50:.3f} P95={l95/b95:.3f}  (plan target <=1.10)")
    print(f"loop peak mem {peak:.1f} MB")


if __name__ == "__main__":
    main()