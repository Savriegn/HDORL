"""
Generate all Chapter 4 (Results) figures for the thesis.

Inputs:
  - code/experiments/analysis/tb_training_curves.csv    (training curves)
  - code/experiments/evaluations/evaluation_20260216_203226.csv   (Phase 1 eval)
  - code/experiments/phase2_evaluations/phase2_eval_20260315_235441.csv  (Phase 2 baseline eval)
  - code/experiments/phase2_evaluations/phase2_eval_20260321_141933.csv  (Phase 2 Ablation 3 eval)
  - code/experiments/phase2_evaluations/zero_subgoal_20260323_200814.json  (Analysis 1)

Outputs (PNG + PDF, 300 dpi):
  - HDORL_Vault/Writing/Figures/fig_phase1_training_curves.{png,pdf}
  - HDORL_Vault/Writing/Figures/fig_phase1_gen_bars.{png,pdf}
  - HDORL_Vault/Writing/Figures/fig_phase2_training_curves.{png,pdf}
  - HDORL_Vault/Writing/Figures/fig_doorkey_ablation_chain.{png,pdf}
  - HDORL_Vault/Writing/Figures/fig_subgoal_signreversal.{png,pdf}

Usage:
  cd /home/pandzephyr/Documents/Thesis
  source .venv/bin/activate
  python code/scripts/generate_results_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent.parent
EXP = ROOT / "code" / "experiments"
TB_CSV = EXP / "analysis" / "tb_training_curves.csv"
PHASE1_EVAL = EXP / "evaluations" / "evaluation_20260216_203226.csv"
PHASE2_BASELINE_EVAL = EXP / "phase2_evaluations" / "phase2_eval_20260315_235441.csv"
PHASE2_ABL3_EVAL = EXP / "phase2_evaluations" / "phase2_eval_20260321_141933.csv"
ZERO_SUBGOAL = EXP / "phase2_evaluations" / "zero_subgoal_20260323_200814.json"

OUT_DIR = ROOT / "HDORL_Vault" / "Writing" / "Figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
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

DORL_COLOUR = "#1f77b4"   # blue
HDORL_COLOUR = "#d62728"  # red
PHASE1_SEEDS = {42, 123, 456, 789, 1000}


def save(fig, name: str) -> None:
    for ext in ("png", "pdf"):
        path = OUT_DIR / f"{name}.{ext}"
        fig.savefig(path)
        print(f"  -> {path}")


def colour_for(model: str) -> str:
    return DORL_COLOUR if model == "dorl" else HDORL_COLOUR


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def aggregate_curve(df: pd.DataFrame, n_bins: int = 60) -> pd.DataFrame:
    """Bin step axis and compute mean + std of ep_rew_mean across seeds.

    Returns DataFrame with columns: bin_centre, mean, std, n.
    """
    if df.empty:
        return pd.DataFrame(columns=["bin_centre", "mean", "std", "n"])

    step_min, step_max = df["step"].min(), df["step"].max()
    edges = np.linspace(step_min, step_max, n_bins + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])

    df = df.copy()
    df["bin"] = pd.cut(df["step"], bins=edges, include_lowest=True, labels=False)

    # Per-seed mean within bin, then mean+/-std across seeds
    per_seed = (
        df.groupby(["seed", "bin"], dropna=True)["ep_rew_mean"].mean().reset_index()
    )
    agg = (
        per_seed.groupby("bin")["ep_rew_mean"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    agg["bin_centre"] = centres[agg["bin"].astype(int).values]
    agg = agg.rename(columns={"count": "n"})
    return agg[["bin_centre", "mean", "std", "n"]].dropna(subset=["mean"])


def plot_curve(ax, agg: pd.DataFrame, label: str, colour: str) -> None:
    if agg.empty:
        return
    ax.plot(agg["bin_centre"], agg["mean"], label=label, color=colour, linewidth=1.6)
    ax.fill_between(
        agg["bin_centre"],
        agg["mean"] - agg["std"].fillna(0),
        agg["mean"] + agg["std"].fillna(0),
        color=colour,
        alpha=0.18,
        linewidth=0,
    )


def format_step_axis(ax, max_step: float) -> None:
    if max_step >= 1e6:
        ax.xaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda x, _: f"{x/1e6:g}M")
        )
        ax.set_xlabel("Training steps")
    else:
        ax.xaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda x, _: f"{x/1e3:g}k")
        )
        ax.set_xlabel("Training steps")


# ---------------------------------------------------------------------------
# Figure 1: Phase 1 training curves
# ---------------------------------------------------------------------------
def fig_phase1_training_curves(tb: pd.DataFrame) -> None:
    print("\n[Figure 1] Phase 1 training curves")
    games = ["aliens", "zelda", "sokoban"]
    titles = {"aliens": "Aliens (dense)", "zelda": "Zelda (periodic)", "sokoban": "Sokoban (sparse)"}

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharex=False)
    for ax, game in zip(axes, games):
        sub = tb[
            (tb["game"] == game)
            & (tb["variant"] == "baseline")
            & (tb["seed"].isin(PHASE1_SEEDS))
        ]
        for model in ("dorl", "hdorl"):
            agg = aggregate_curve(sub[sub["model"] == model])
            plot_curve(ax, agg, model.upper(), colour_for(model))
        ax.set_title(titles[game])
        ax.grid(True, alpha=0.25, linewidth=0.5)
        if not sub.empty:
            format_step_axis(ax, sub["step"].max())
    axes[0].set_ylabel("Mean episode reward")
    axes[-1].legend(loc="best", frameon=False)
    fig.tight_layout()
    save(fig, "fig_phase1_training_curves")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Phase 1 generalisation bars (train vs test)
# ---------------------------------------------------------------------------
def fig_phase1_gen_bars() -> None:
    print("\n[Figure 2] Phase 1 generalisation bar chart")
    df = pd.read_csv(PHASE1_EVAL)
    games = sorted(df["game"].unique())  # aliens, sokoban, zelda

    # Aggregate per (game, model, is_train): mean over seeds of per-seed mean
    per_seed = (
        df.dropna(subset=["mean_reward"])
        .groupby(["game", "model", "seed", "is_train"])["mean_reward"]
        .mean()
        .reset_index()
    )
    summary = (
        per_seed.groupby(["game", "model", "is_train"])["mean_reward"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(games))
    bar_w = 0.18
    offsets = {
        ("dorl", 1): -1.5 * bar_w,
        ("dorl", 0): -0.5 * bar_w,
        ("hdorl", 1): +0.5 * bar_w,
        ("hdorl", 0): +1.5 * bar_w,
    }
    labels = {
        ("dorl", 1): "DORL train",
        ("dorl", 0): "DORL test",
        ("hdorl", 1): "HDORL train",
        ("hdorl", 0): "HDORL test",
    }
    hatch = {1: "", 0: "//"}

    for (model, is_train), off in offsets.items():
        means = []
        stds = []
        for game in games:
            row = summary[
                (summary["game"] == game)
                & (summary["model"] == model)
                & (summary["is_train"] == is_train)
            ]
            means.append(row["mean"].iloc[0] if len(row) else 0.0)
            stds.append(row["std"].iloc[0] if len(row) else 0.0)
        ax.bar(
            x + off,
            means,
            bar_w,
            yerr=stds,
            capsize=2,
            color=colour_for(model),
            alpha=0.55 if is_train == 0 else 0.95,
            hatch=hatch[is_train],
            edgecolor="white",
            linewidth=0.5,
            label=labels[(model, is_train)],
        )

    ax.set_xticks(x)
    ax.set_xticklabels([g.capitalize() for g in games])
    ax.set_ylabel("Mean episode reward (deterministic eval)")
    ax.set_title("Phase 1: Train vs zero-shot test reward (5 seeds, mean $\\pm$ std)")
    ax.grid(True, axis="y", alpha=0.25, linewidth=0.5)
    ax.legend(ncol=2, frameon=False, loc="best")
    fig.tight_layout()
    save(fig, "fig_phase1_gen_bars")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Phase 2 baseline training curves
# ---------------------------------------------------------------------------
def fig_phase2_training_curves(tb: pd.DataFrame) -> None:
    print("\n[Figure 3] Phase 2 baseline training curves")
    games = ["obstacles", "doorkey", "multiroom"]
    titles = {
        "obstacles": "Obstacles (dense)",
        "doorkey": "DoorKey (periodic)",
        "multiroom": "MultiRoom (sparse)",
    }

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharex=True)
    for ax, game in zip(axes, games):
        sub = tb[(tb["game"] == game) & (tb["variant"] == "baseline")]
        for model in ("dorl", "hdorl"):
            agg = aggregate_curve(sub[sub["model"] == model])
            plot_curve(ax, agg, model.upper(), colour_for(model))
        ax.set_title(titles[game])
        ax.grid(True, alpha=0.25, linewidth=0.5)
        if not sub.empty:
            format_step_axis(ax, sub["step"].max())
    axes[0].set_ylabel("Mean episode reward")
    axes[-1].legend(loc="best", frameon=False)
    fig.tight_layout()
    save(fig, "fig_phase2_training_curves")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: DoorKey ablation chain
# ---------------------------------------------------------------------------
def fig_doorkey_ablation_chain(tb: pd.DataFrame) -> None:
    print("\n[Figure 4] DoorKey ablation chain")
    panels = [
        ("baseline", "Baseline"),
        ("ablation1_entropy", "Ablation 1: +entropy"),
        ("ablation2_entropy_capacity", "Ablation 2: +entropy +capacity"),
        ("ablation3_reward", "Ablation 3: +entropy +capacity +reward"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.0), sharey=True)
    for ax, (variant, title) in zip(axes, panels):
        sub = tb[(tb["game"] == "doorkey") & (tb["variant"] == variant)]
        for model in ("dorl", "hdorl"):
            agg = aggregate_curve(sub[sub["model"] == model])
            plot_curve(ax, agg, model.upper(), colour_for(model))
        ax.set_title(title)
        ax.grid(True, alpha=0.25, linewidth=0.5)
        if not sub.empty:
            format_step_axis(ax, sub["step"].max())
        ax.axhline(2.0, color="grey", linestyle=":", linewidth=0.8, alpha=0.6)
    axes[0].set_ylabel("Mean episode reward")
    axes[-1].legend(loc="best", frameon=False)
    fig.suptitle("DoorKey: progressive diagnostic chain (dotted = max possible reward = 2.0)", y=1.02)
    fig.tight_layout()
    save(fig, "fig_doorkey_ablation_chain")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: Subgoal-zeroed sign reversal
# ---------------------------------------------------------------------------
def fig_subgoal_signreversal() -> None:
    print("\n[Figure 5] Subgoal-zeroed sign reversal")
    with open(ZERO_SUBGOAL) as f:
        payload = json.load(f)
    rows = []
    for entry in payload["results"]:
        for grid in ("16x16", "32x32"):
            rows.append(
                {
                    "seed": entry["seed"],
                    "grid": grid,
                    "normal": entry[grid]["normal"]["mean"],
                    "zeroed": entry[grid]["zeroed"]["mean"],
                }
            )
    df = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharey=False)
    grids = [("16x16", "Train complexity ($16{\\times}16$)"), ("32x32", "Novel complexity ($32{\\times}32$)")]

    for ax, (grid, title) in zip(axes, grids):
        sub = df[df["grid"] == grid]
        seeds = sub["seed"].tolist()
        normal = sub["normal"].values
        zeroed = sub["zeroed"].values

        x = np.arange(len(seeds))
        bar_w = 0.38
        ax.bar(
            x - bar_w / 2,
            normal,
            bar_w,
            color=HDORL_COLOUR,
            alpha=0.95,
            label="Normal subgoal",
            edgecolor="white",
            linewidth=0.5,
        )
        ax.bar(
            x + bar_w / 2,
            zeroed,
            bar_w,
            color=HDORL_COLOUR,
            alpha=0.45,
            hatch="//",
            label="Zeroed subgoal",
            edgecolor="white",
            linewidth=0.5,
        )
        # Per-seed delta line
        for xi, n, z in zip(x, normal, zeroed):
            ax.plot([xi - bar_w / 2, xi + bar_w / 2], [n, z], color="black", linewidth=0.7, alpha=0.6)

        # Aggregate annotation
        mean_normal = float(np.mean(normal))
        mean_zeroed = float(np.mean(zeroed))
        delta = mean_normal - mean_zeroed
        ax.set_title(f"{title}\nmean $\\Delta$ = {delta:+.2f}")
        ax.set_xticks(x)
        ax.set_xticklabels(seeds, rotation=0)
        ax.set_xlabel("Seed")
        ax.grid(True, axis="y", alpha=0.25, linewidth=0.5)

    axes[0].set_ylabel("Mean reward (deterministic eval)")
    axes[0].legend(loc="best", frameon=False)
    fig.suptitle("Analysis 1: subgoal zeroing helps at training complexity, harms at novel complexity", y=1.02)
    fig.tight_layout()
    save(fig, "fig_subgoal_signreversal")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print(f"Loading TensorBoard CSV: {TB_CSV}")
    tb = pd.read_csv(TB_CSV)
    print(f"  {len(tb):,} rows; variants: {sorted(tb['variant'].unique())}")
    print(f"Output directory: {OUT_DIR}")

    fig_phase1_training_curves(tb)
    fig_phase1_gen_bars()
    fig_phase2_training_curves(tb)
    fig_doorkey_ablation_chain(tb)
    fig_subgoal_signreversal()
    print("\nAll figures generated.")


if __name__ == "__main__":
    main()
