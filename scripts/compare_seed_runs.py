#!/usr/bin/env python3
"""Paired comparison of two 50-seed official runs, seed by seed."""
import json
import statistics as st
import sys
from pathlib import Path


def load(path):
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    return {int(r["seed"]): r for r in rows}


a_path, a_name, b_path, b_name = sys.argv[1:5]
A, B = load(a_path), load(b_path)
seeds = sorted(set(A) & set(B))


def score(rows):
    rows = list(rows)
    n = len(rows)
    ok = [r for r in rows if r["success"]]
    S = len(ok) / n if n else 0
    succ_score = 40 * min(1.0, S / 0.60)
    steps = st.mean([r["steps"] for r in ok]) if ok else None
    eff = 0.0 if steps is None else (1.0 if steps <= 200 else max(0.0, 1 - (steps - 200) / 200))
    js = [r["jitter"] for r in rows if r.get("jitter") is not None]
    J = st.mean(js) if js else None
    stab = max(0.0, min(1.0, (2.0 - J) / 1.2)) if J is not None else 0.0
    return dict(n=n, success=len(ok), rate=S, steps=steps, jitter=J,
                total=(None if J is None else succ_score + 40 * eff + 20 * stab),
                succ_score=succ_score, eff_score=40 * eff,
                stab_score=(20 * stab if J is not None else None))


sa, sb = score([A[s] for s in seeds]), score([B[s] for s in seeds])


def fmt(name, s):
    stp = f"{s['steps']:.0f}" if s["steps"] else "-"
    jit = f"{s['jitter']:.4f}" if s["jitter"] is not None else "n/a"
    tot = f"{s['total']:.1f}" if s["total"] is not None else "n/a (jsonl has no jitter)"
    sb = f"{s['stab_score']:.1f}" if s["stab_score"] is not None else "n/a"
    print(f"{name:14s} {s['success']:>3}/{s['n']:<3} {s['rate']*100:>5.1f}%  "
          f"steps {stp:>4}  J {jit:>6}  "
          f"[{s['succ_score']:.1f}+{s['eff_score']:.1f}+{sb}] = {tot}")


print(f"paired on {len(seeds)} seeds")
fmt(a_name, sa)
fmt(b_name, sb)

flip_a = [s for s in seeds if A[s]["success"] and not B[s]["success"]]
flip_b = [s for s in seeds if B[s]["success"] and not A[s]["success"]]
print(f"\nonly {a_name}: {flip_a}")
print(f"only {b_name}: {flip_b}")
print(f"net success delta: {sb['success'] - sa['success']:+d}")
if sa["jitter"] is not None and sb["jitter"] is not None:
    print(f"jitter delta: {sb['jitter'] - sa['jitter']:+.4f}")
if sa["total"] is not None and sb["total"] is not None:
    print(f"score delta: {sb['total'] - sa['total']:+.1f}")
