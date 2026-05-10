#!/usr/bin/env python
"""Compute per-cluster phase composition for §4.4 of the thesis.

Reuses collect_subgoals from visualize_subgoals.py, pools across the 10
rewdoor-deep HDORL DoorKey seeds, runs k-means with k=25, and reports
per-cluster phase histograms plus summary statistics.
"""
from __future__ import annotations
import os, sys, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))  # code/
sys.path.insert(0, str(HERE))                # phase2/

from visualize_subgoals import collect_subgoals, GAMES, SEEDS, EXPERIMENTS_DIR  # type: ignore

GAME = "doorkey"
SUFFIX = "rewdoor_deep"
EPISODES = 20
K = 25
SEED = 0

def main():
    all_subgoals = []
    all_labels = []
    used_seeds = []
    for s in SEEDS:
        exp = f"{GAME}_hdorl_{SUFFIX}_s{s}"
        mp = EXPERIMENTS_DIR / exp / "final_model.zip"
        if not mp.exists():
            print(f"skip {exp}"); continue
        used_seeds.append(s)
        print(f"collecting {exp} ...")
        d = collect_subgoals(model_path=mp, game=GAME, n_episodes=EPISODES, device="auto")
        all_subgoals.append(d["subgoals"])
        all_labels.extend([st["state_label"] for st in d["states"]])
    X = np.concatenate(all_subgoals, axis=0)
    labels = np.array(all_labels)
    print(f"\nTotal: {X.shape}, seeds={used_seeds}")

    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=K, n_init=10, random_state=SEED)
    cid = km.fit_predict(X)

    phases = ["no_key", "has_key", "door_open"]
    rows = []
    for c in range(K):
        m = cid == c
        n = int(m.sum())
        counts = {p: int(((labels == p) & m).sum()) for p in phases}
        frac = {p: counts[p] / max(n, 1) for p in phases}
        dom_p = max(frac, key=frac.get)
        rows.append({"cluster": c, "n": n, "counts": counts, "frac": frac,
                     "dominant_phase": dom_p, "dominant_frac": frac[dom_p]})
    rows.sort(key=lambda r: -r["n"])

    # Summary
    print("\n cl    n   no_key  has_key door_open  dom    domfrac")
    for r in rows:
        print(f" {r['cluster']:2d} {r['n']:6d}   {r['frac']['no_key']:.2f}    "
              f"{r['frac']['has_key']:.2f}    {r['frac']['door_open']:.2f}    "
              f"{r['dominant_phase']:<10s} {r['dominant_frac']:.2f}")

    pure_60 = sum(1 for r in rows if r["dominant_frac"] >= 0.60)
    pure_80 = sum(1 for r in rows if r["dominant_frac"] >= 0.80)
    mixed   = sum(1 for r in rows if r["dominant_frac"] <  0.60)
    print(f"\nClusters where no phase exceeds 60%: {mixed}/{K}")
    print(f"Clusters with dominant phase >=60%: {pure_60}/{K}")
    print(f"Clusters with dominant phase >=80%: {pure_80}/{K}")

    # Save
    out = {
        "game": GAME, "suffix": SUFFIX, "k": K, "seed": SEED,
        "n_total": int(X.shape[0]),
        "seeds": used_seeds,
        "phase_totals": {p: int((labels == p).sum()) for p in phases},
        "clusters": rows,
        "summary": {
            "mixed_lt60": mixed,
            "dominant_ge60": pure_60,
            "dominant_ge80": pure_80,
        },
    }
    out_path = EXPERIMENTS_DIR / "phase2_subgoal_viz" / "doorkey_hdorl_all_seeds" / "cluster_phase_composition.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved: {out_path}")

if __name__ == "__main__":
    main()
