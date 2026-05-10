"""
Extract rollout/ep_rew_mean from all TensorBoard runs into a single CSV.
Usage: python code/scripts/extract_tb_curves.py
Output: code/experiments/analysis/tb_training_curves.csv
"""

from pathlib import Path
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import csv
import re

EXPERIMENTS_DIR = Path(__file__).parent.parent / "experiments"
OUTPUT_CSV = EXPERIMENTS_DIR / "analysis" / "tb_training_curves.csv"

TAG = "rollout/ep_rew_mean"

# Subdirectory naming convention: {game}_{model}_{variant?}_s{seed}
# e.g. aliens_hdorl_s42, doorkey_dorl_rewdoor_deep_s1000
SEED_RE = re.compile(r"_s(\d+)$")


def classify_run(name: str) -> dict:
    """Parse run directory name into metadata fields."""
    # Strip trailing seed
    seed_match = SEED_RE.search(name)
    seed = int(seed_match.group(1)) if seed_match else None
    base = SEED_RE.sub("", name) if seed_match else name

    # Split on first underscore for game
    parts = base.split("_")
    game = parts[0]
    rest = "_".join(parts[1:])  # e.g. 'hdorl', 'dorl_rewdoor_deep', 'hdorl_ent01'

    # Determine model (dorl or hdorl)
    if rest.startswith("hdorl"):
        model = "hdorl"
        variant_str = rest[len("hdorl"):].lstrip("_") or "baseline"
    elif rest.startswith("dorl"):
        model = "dorl"
        variant_str = rest[len("dorl"):].lstrip("_") or "baseline"
    else:
        model = rest
        variant_str = "baseline"

    # Normalise variant labels to match ablation chain naming
    variant_map = {
        "": "baseline",
        "ent01": "ablation1_entropy",
        "deep_ent01": "ablation2_entropy_capacity",
        "rewdoor_deep": "ablation3_reward",
    }
    variant = variant_map.get(variant_str, variant_str)

    return {"game": game, "model": model, "variant": variant, "seed": seed}


def load_scalar(tb_path: Path, tag: str):
    """Return list of (step, value) for a given tag from a TensorBoard run dir."""
    ea = EventAccumulator(str(tb_path), size_guidance={tag: 0})
    ea.Reload()
    tags = ea.Tags().get("scalars", [])
    if tag not in tags:
        return []
    return [(e.step, e.value) for e in ea.Scalars(tag)]


def main():
    rows = []
    run_dirs = sorted(
        d for d in EXPERIMENTS_DIR.iterdir()
        if d.is_dir() and not d.name.startswith("_")
        and d.name not in ("analysis", "evaluations", "phase2_evaluations",
                           "phase2_subgoal_viz")
        and SEED_RE.search(d.name)
    )

    print(f"Found {len(run_dirs)} run directories.")

    for run_dir in run_dirs:
        meta = classify_run(run_dir.name)
        tb_dir = run_dir / "tensorboard" / "PPO_1"
        if not tb_dir.exists():
            print(f"  SKIP (no tensorboard): {run_dir.name}")
            continue

        scalars = load_scalar(tb_dir, TAG)
        if not scalars:
            print(f"  SKIP (no {TAG}): {run_dir.name}")
            continue

        for step, value in scalars:
            rows.append({
                "run": run_dir.name,
                "game": meta["game"],
                "model": meta["model"],
                "variant": meta["variant"],
                "seed": meta["seed"],
                "step": step,
                "ep_rew_mean": value,
            })

        print(f"  OK ({len(scalars)} points): {run_dir.name}")

    OUTPUT_CSV.parent.mkdir(exist_ok=True)
    fieldnames = ["run", "game", "model", "variant", "seed", "step", "ep_rew_mean"]
    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nDone. {len(rows)} rows written to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
