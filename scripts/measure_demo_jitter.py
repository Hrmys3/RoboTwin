#!/usr/bin/env python3
"""Measure the official jitter metric on the expert demonstrations themselves.

The harness computes J = mean|d2| / mean|d1| over the 12 arm joints of actual qpos,
sampled once per policy query — i.e. every 50 sim steps (fps=50, so every ~1 s).
Here we apply the same formula to demonstration qpos at the same 50-frame stride.
That tells us whether J<=0.8 (full marks) is reachable by imitation at all.
"""
import glob
import json
import sys

import numpy as np
import pyarrow.parquet as pq

ROOT = "/home/catlab/robotwin-vla-miniloop/data/lerobot/RoboTwin-bread-demo-clean-local50-aloha_agilex-joint"
ARM = [(0, 6), (7, 13)]


def jitter(joint_states):
    q = np.asarray(joint_states, dtype=float)
    if q.ndim != 2 or len(q) < 3 or q.shape[1] < 14:
        return None
    arm = np.concatenate([q[:, a:b] for a, b in ARM], axis=1)
    d1 = np.abs(np.diff(arm, axis=0))
    d2 = np.abs(np.diff(arm, axis=0, n=2))
    return float(d2.mean() / (d1.mean() + 1e-6))


def load_episodes():
    eps = {}
    for path in sorted(glob.glob(f"{ROOT}/data/chunk-*/file-*.parquet")):
        table = pq.read_table(path, columns=["episode_index", "frame_index",
                                             "observation.state", "action"])
        df = table.to_pydict()
        for i, ep in enumerate(df["episode_index"]):
            eps.setdefault(int(ep), []).append(
                (int(df["frame_index"][i]),
                 np.asarray(df["observation.state"][i], dtype=float),
                 np.asarray(df["action"][i], dtype=float)))
    for ep in eps:
        eps[ep].sort(key=lambda r: r[0])
    return eps


def summarize(name, values):
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if not len(v):
        print(f"{name}: no data")
        return
    stab = 20 * max(0.0, min(1.0, (2.0 - v.mean()) / 1.2))
    print(f"{name:28s} n={len(v):3d}  mean={v.mean():.4f}  median={np.median(v):.4f}  "
          f"min={v.min():.4f}  p10={np.percentile(v, 10):.4f}  max={v.max():.4f}  "
          f"-> 稳定度 {stab:.1f}/20")


def main():
    eps = load_episodes()
    print(f"episodes: {len(eps)}  frames: {sum(len(v) for v in eps.values())}")
    lens = [len(v) for v in eps.values()]
    print(f"episode length: mean={np.mean(lens):.1f} min={min(lens)} max={max(lens)} "
          f"(fps=50 -> {np.mean(lens)/50:.1f}s)")

    series = {ep: np.stack([r[1] for r in rows]) for ep, rows in eps.items()}
    acts = {ep: np.stack([r[2] for r in rows]) for ep, rows in eps.items()}

    print("\n--- J on demonstration qpos, stride = 50 (what the harness samples) ---")
    j50 = [jitter(q[::50]) for q in series.values()]
    summarize("demo qpos stride 50", j50)

    print("\n--- stride sensitivity (shows how much J is a sampling artefact) ---")
    for s in (10, 25, 50, 100):
        summarize(f"demo qpos stride {s}", [jitter(q[::s]) for q in series.values()])

    print("\n--- J on recorded actions (the policy's regression target) ---")
    summarize("demo action stride 50", [jitter(a[::50]) for a in acts.values()])

    print("\n--- per-episode (stride 50) ---")
    per = sorted(((e, j) for e, j in zip(series, j50) if j is not None), key=lambda t: -t[1])
    print(f"{'ep':>4} {'frames':>7} {'J':>8} {'stable/20':>10}")
    for e, j in per:
        print(f"{e:>4} {len(series[e]):>7} {j:>8.4f} {20*max(0,min(1,(2-j)/1.2)):>10.1f}")

    out = {
        "source": ROOT,
        "stride": 50,
        "fps": 50,
        "episodes": len(eps),
        "mean_episode_frames": float(np.mean(lens)),
        "jitter_qpos_mean": float(np.nanmean(j50)),
        "jitter_qpos_median": float(np.nanmedian(j50)),
        "jitter_qpos_min": float(np.nanmin(j50)),
        "jitter_qpos_max": float(np.nanmax(j50)),
        "implied_stability_score": float(20 * max(0.0, min(1.0, (2.0 - np.nanmean(j50)) / 1.2))),
        "per_episode": {str(e): j for e, j in zip(series, j50)},
    }
    with open("/home/catlab/RoboTwin/docs/demo-jitter-baseline.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nwrote docs/demo-jitter-baseline.json")


if __name__ == "__main__":
    main()
