#!/usr/bin/env python
"""
Re-render the DoorKey HDORL subgoal-codebook figures (PCA, t-SNE, k-means
temporal-clusters, key-possession) using the thesis Results-figure style:
serif font, top/right spines off, 300 dpi PNG + PDF.

Reuses the rollout/subgoal-collection logic from ``visualize_subgoals.py`` and
caches the raw 64-d subgoal vectors + per-step metadata to a NumPy ``.npz``
file so subsequent runs (e.g. re-styling) skip the model rollouts entirely.

Outputs land in ``HDORL_Vault/Writing/Figures/`` with consistent
``fig_codebook_*`` filenames so the LaTeX ``\\includegraphics`` paths stay
uniform with the other Results figures.

Usage:
    python scripts/phase2/replot_subgoals_styled.py             # uses cache if present
    python scripts/phase2/replot_subgoals_styled.py --refresh   # force fresh rollout
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

SCRIPT_DIR = Path(__file__).parent
CODE_DIR = SCRIPT_DIR.parent.parent
ROOT = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

from visualize_subgoals import (  # type: ignore  # noqa: E402
    EXPERIMENTS_DIR,
    SEEDS,
    collect_subgoals,
)

GAME = "doorkey"
SUFFIX = "rewdoor_deep"
N_EPISODES_PER_SEED = 20
N_CLUSTERS = 25
TSNE_PERPLEXITY = 30

CACHE_PATH = (
    EXPERIMENTS_DIR / "phase2_subgoal_viz" / "doorkey_hdorl_all_seeds" / "cached_subgoals.npz"
)
FIG_DIR = ROOT / "HDORL_Vault" / "Writing" / "Figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

PHASE_COLOURS = {
    "no_key":    "#4C78A8",   # blue
    "has_key":   "#F58518",   # orange
    "door_open": "#54A24B",   # green
}
PHASE_ORDER = ["no_key", "has_key", "door_open"]
PHASE_LABEL = {
    "no_key":    "Pre-key",
    "has_key":   "Has key (door closed)",
    "door_open": "Door open",
}

matplotlib.rcParams.update(
    {
        "font.size": 10,
        "font.family": "serif",
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


# ---------------------------------------------------------------------------
# Data collection / caching
# ---------------------------------------------------------------------------

def collect_all_seeds() -> dict:
    """Run rollouts for all available DoorKey HDORL seeds and concatenate."""
    print(f"Collecting subgoals across seeds {SEEDS} ...")
    all_subgoals = []
    all_step = []
    all_episode = []
    all_label = []
    all_has_key = []
    all_door_open = []
    ep_offset = 0
    seeds_used = []

    for seed in SEEDS:
        exp_name = f"{GAME}_hdorl_{SUFFIX}_s{seed}"
        model_path = EXPERIMENTS_DIR / exp_name / "final_model.zip"
        if not model_path.exists():
            print(f"  WARN: missing {model_path}, skipping")
            continue
        print(f"  -> seed {seed}")
        data = collect_subgoals(
            model_path=model_path,
            game=GAME,
            n_episodes=N_EPISODES_PER_SEED,
            device="auto",
        )
        all_subgoals.append(data["subgoals"].astype(np.float32))
        all_step.append(np.array([s["step"] for s in data["states"]], dtype=np.int32))
        all_episode.append(data["episode_ids"].astype(np.int32) + ep_offset)
        all_label.append(np.array([s["state_label"] for s in data["states"]]))
        all_has_key.append(
            np.array([1 if s.get("has_key", False) else 0 for s in data["states"]], dtype=np.int8)
        )
        all_door_open.append(
            np.array([1 if s.get("door_open", False) else 0 for s in data["states"]], dtype=np.int8)
        )
        ep_offset = int(all_episode[-1].max()) + 1
        seeds_used.append(seed)

    return {
        "subgoals": np.concatenate(all_subgoals, axis=0),
        "step": np.concatenate(all_step, axis=0),
        "episode_id": np.concatenate(all_episode, axis=0),
        "state_label": np.concatenate(all_label, axis=0),
        "has_key": np.concatenate(all_has_key, axis=0),
        "door_open": np.concatenate(all_door_open, axis=0),
        "seeds": np.array(seeds_used, dtype=np.int32),
    }


def load_or_collect(refresh: bool = False) -> dict:
    if not refresh and CACHE_PATH.exists():
        print(f"Loading cached rollouts from {CACHE_PATH}")
        npz = np.load(CACHE_PATH, allow_pickle=False)
        return {k: npz[k] for k in npz.files}
    bundle = collect_all_seeds()
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE_PATH, **bundle)
    print(f"Cached rollouts -> {CACHE_PATH}  ({bundle['subgoals'].shape[0]} vectors)")
    return bundle


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def save(fig, name: str) -> None:
    for ext in ("png", "pdf"):
        out = FIG_DIR / f"{name}.{ext}"
        fig.savefig(out)
        print(f"  saved {out}")
    plt.close(fig)


def scatter_by_phase(ax, xy: np.ndarray, labels: np.ndarray, *, alpha: float = 0.45, s: float = 5.0):
    for phase in PHASE_ORDER:
        mask = labels == phase
        if not mask.any():
            continue
        ax.scatter(
            xy[mask, 0], xy[mask, 1],
            c=PHASE_COLOURS[phase], label=PHASE_LABEL[phase],
            alpha=alpha, s=s, edgecolors="none", rasterized=True,
        )


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig_pca(subgoals: np.ndarray, labels: np.ndarray):
    from sklearn.decomposition import PCA
    print("PCA fit ...")
    pca = PCA(n_components=2, random_state=42)
    xy = pca.fit_transform(subgoals)
    ev = pca.explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(6.0, 4.4))
    scatter_by_phase(ax, xy, labels)
    ax.set_xlabel(f"PC1 ({ev[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({ev[1]:.1%} variance)")
    leg = ax.legend(loc="best", markerscale=3.0, framealpha=0.9)
    for h in leg.legend_handles:
        h.set_alpha(1.0)
    fig.tight_layout()
    save(fig, "fig_codebook_pca")
    return xy, ev


def fig_tsne(subgoals: np.ndarray, labels: np.ndarray):
    from sklearn.manifold import TSNE
    print(f"t-SNE fit (n={len(subgoals)}, perplexity={TSNE_PERPLEXITY}) ...")
    tsne = TSNE(
        n_components=2,
        perplexity=TSNE_PERPLEXITY,
        random_state=42,
        max_iter=1000,
        init="pca",
        learning_rate="auto",
    )
    xy = tsne.fit_transform(subgoals)

    fig, ax = plt.subplots(figsize=(6.0, 4.4))
    scatter_by_phase(ax, xy, labels, alpha=0.5, s=4.0)
    ax.set_xlabel("t-SNE dimension 1")
    ax.set_ylabel("t-SNE dimension 2")
    leg = ax.legend(loc="best", markerscale=3.0, framealpha=0.9)
    for h in leg.legend_handles:
        h.set_alpha(1.0)
    fig.tight_layout()
    save(fig, "fig_codebook_tsne")
    return xy


def fig_key_possession(xy_pca: np.ndarray, has_key: np.ndarray, ev: np.ndarray):
    fig, ax = plt.subplots(figsize=(6.0, 4.4))
    for val, label, color in [(0, "No key", "#E45756"), (1, "Carrying key", "#4C78A8")]:
        mask = has_key == val
        ax.scatter(
            xy_pca[mask, 0], xy_pca[mask, 1],
            c=color, label=label, alpha=0.45, s=5,
            edgecolors="none", rasterized=True,
        )
    ax.set_xlabel(f"PC1 ({ev[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({ev[1]:.1%} variance)")
    leg = ax.legend(loc="best", markerscale=3.0, framealpha=0.9)
    for h in leg.legend_handles:
        h.set_alpha(1.0)
    fig.tight_layout()
    save(fig, "fig_codebook_key_possession")


def fig_temporal_clusters(subgoals: np.ndarray, data: dict):
    from sklearn.cluster import KMeans
    print(f"k-means fit (k={N_CLUSTERS}) ...")
    km = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
    cluster_ids = km.fit_predict(subgoals)

    states_label = data["state_label"]
    episode_ids = data["episode_id"]
    steps = data["step"]

    # Pick 4 episodes that traverse all 3 phases.
    unique_eps = np.unique(episode_ids)
    chosen = []
    for ep in unique_eps:
        m = episode_ids == ep
        phases = set(states_label[m].tolist())
        if {"no_key", "has_key", "door_open"} <= phases:
            chosen.append(int(ep))
        if len(chosen) >= 4:
            break
    if not chosen:
        chosen = unique_eps[:4].tolist()

    fig, axes = plt.subplots(len(chosen), 1, figsize=(9.5, 1.9 * len(chosen)), sharex=False)
    if len(chosen) == 1:
        axes = [axes]

    band_alpha = 0.30
    for ax, ep in zip(axes, chosen):
        m = episode_ids == ep
        ep_steps = steps[m]
        ep_clusters = cluster_ids[m]
        ep_labels = states_label[m]

        # Phase background bands.
        prev = ep_labels[0]
        band_start = ep_steps[0]
        for i in range(1, len(ep_steps)):
            if ep_labels[i] != prev:
                ax.axvspan(band_start, ep_steps[i],
                           color=PHASE_COLOURS.get(prev, "#cccccc"),
                           alpha=band_alpha, zorder=0)
                ax.axvline(ep_steps[i], color="#555", lw=0.8, ls="--", alpha=0.6, zorder=1)
                prev = ep_labels[i]
                band_start = ep_steps[i]
        ax.axvspan(band_start, ep_steps[-1] + 1,
                   color=PHASE_COLOURS.get(prev, "#cccccc"),
                   alpha=band_alpha, zorder=0)

        ax.step(ep_steps, ep_clusters, where="mid", lw=1.3, color="#222", alpha=0.95, zorder=2)
        ax.scatter(ep_steps, ep_clusters, c="#222", s=8, edgecolors="none", alpha=0.85, zorder=3)
        ax.set_ylabel("Cluster ID")
        ax.set_ylim(-1, N_CLUSTERS)
        ax.set_xlim(ep_steps[0] - 1, ep_steps[-1] + 1)
        ax.set_title(f"Episode {ep}", fontsize=9, loc="left")

    axes[-1].set_xlabel("Timestep within episode")

    legend_patches = [
        Patch(facecolor=PHASE_COLOURS[p], alpha=band_alpha + 0.15, label=PHASE_LABEL[p])
        for p in PHASE_ORDER
    ]
    fig.legend(handles=legend_patches, loc="upper right",
               bbox_to_anchor=(0.995, 0.995), ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, "fig_codebook_temporal_clusters")


# ---------------------------------------------------------------------------
# Cluster-purity summary (for caption)
# ---------------------------------------------------------------------------

def write_purity_summary(subgoals: np.ndarray, labels: np.ndarray):
    """Re-derive the per-cluster phase composition from the cached vectors so the
    caption numbers stay in sync with the figure."""
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
    cids = km.fit_predict(subgoals)

    rows = []
    for c in range(N_CLUSTERS):
        m = cids == c
        n = int(m.sum())
        if n == 0:
            continue
        counts = {p: int((labels[m] == p).sum()) for p in PHASE_ORDER}
        fracs = {p: counts[p] / n for p in PHASE_ORDER}
        dom = max(fracs, key=fracs.get)
        rows.append({"cluster": c, "n": n, "dominant": dom, "dominant_frac": fracs[dom],
                     "counts": counts})
    rows.sort(key=lambda r: -r["n"])
    pure80 = sum(1 for r in rows if r["dominant_frac"] >= 0.80)
    breakdown = {p: sum(1 for r in rows if r["dominant_frac"] >= 0.80 and r["dominant"] == p)
                 for p in PHASE_ORDER}
    summary = {
        "k": N_CLUSTERS,
        "n_clusters_with_data": len(rows),
        "n_total": int(len(subgoals)),
        "pure80_total": pure80,
        "pure80_breakdown": breakdown,
        "rows": rows,
    }
    out = FIG_DIR / "fig_codebook_cluster_purity.json"
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  saved {out}")
    print(f"  >= 80% phase-pure clusters: {pure80}/{len(rows)}  breakdown={breakdown}")
    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--refresh", action="store_true",
                   help="Re-run rollouts even if cache exists.")
    return p.parse_args()


def main():
    args = parse_args()
    data = load_or_collect(refresh=args.refresh)

    subgoals = data["subgoals"]
    labels = data["state_label"].astype(str)
    has_key = data["has_key"]
    print(f"Loaded {subgoals.shape[0]} subgoal vectors (dim={subgoals.shape[1]}).")

    xy_pca, ev = fig_pca(subgoals, labels)
    fig_key_possession(xy_pca, has_key, ev)
    fig_tsne(subgoals, labels)
    fig_temporal_clusters(subgoals, data)
    write_purity_summary(subgoals, labels)


if __name__ == "__main__":
    main()
