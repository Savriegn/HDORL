#!/usr/bin/env python
"""Unified statistical battery for HDORL thesis Chapter 4.

Loads the five preserved per-seed evaluation JSONs and runs, for every paired
DORL vs HDORL comparison, the same statistical battery:

    - Paired t-test                              (scipy.stats.ttest_rel)
    - Wilcoxon signed-rank test                  (scipy.stats.wilcoxon)
    - Shapiro-Wilk on differences (diagnostic)   (scipy.stats.shapiro)
    - Cohen's d_z                                (mean(diff) / sd(diff, ddof=1))
    - Analytical 95% CI on mean difference       (t_{n-1, .975})
    - Percentile bootstrap 95% CI, 10000 resamples
        (scipy.stats.bootstrap, method='percentile')
        cite: Agarwal et al. 2021, Section A.5 (percentile preferred over BCa
        in the few-run deep RL regime).
    - Probability of improvement P(HDORL > DORL)
        (Phase 1 and Ablation 3 only, per scope decision)
        Equation A.2 of Agarwal et al. 2021: Mann-Whitney U with mid-rank ties,
        normalised by N*K.
        Percentile bootstrap 95% CI on P, 10000 resamples (resample paired
        seed indices with replacement).

After all per-cell tests are computed, Benjamini-Hochberg FDR is applied at
q = 0.05 within each pre-registered family:

    (a) Phase 1 between-architecture            (3 games)
    (b) Phase 2 baseline between-architecture   (3 games)
    (c) Phase 2 generalisation-gap difference   (3 games)
    (d) Ablation 3 cross-complexity             (DoorKey-16 train + DoorKey-32 test)
    (e) Analysis 1 zero-subgoal                 (16x16 + 32x32 = 2; both Wilcoxon)

Generalisation-gap statistic (family c) is the additive paired difference
    delta_i = (train_HDORL_i - test_HDORL_i) - (train_DORL_i - test_DORL_i)
i.e. one paired test per game (Option A, agreed in plan).

Outputs (timestamped):
    code/experiments/analysis/full_statistical_summary_<ts>.md
    code/experiments/analysis/full_statistical_summary_<ts>.json

This script does not retrain or re-evaluate; it only reads JSONs already
written by phase-1, phase-2, and zero-subgoal evaluations.
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
CODE_DIR = SCRIPT_DIR.parent
EXPERIMENTS_DIR = CODE_DIR / "experiments"
ANALYSIS_DIR = EXPERIMENTS_DIR / "analysis"
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

PHASE1_JSON = EXPERIMENTS_DIR / "evaluations" / "evaluation_20260216_203226.json"
PHASE2_BASELINE_JSON = EXPERIMENTS_DIR / "phase2_evaluations" / "phase2_eval_20260315_235441.json"
ABLATION3_JSON = EXPERIMENTS_DIR / "phase2_evaluations" / "phase2_eval_20260321_141933.json"
ZERO_SUBGOAL_JSON = EXPERIMENTS_DIR / "phase2_evaluations" / "zero_subgoal_20260323_200814.json"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ALPHA = 0.05
N_BOOTSTRAP = 10_000
RNG_SEED = 20260501  # for reproducibility of the bootstrap


# ---------------------------------------------------------------------------
# Statistical primitives
# ---------------------------------------------------------------------------

def cohen_d_label(d: float) -> str:
    a = abs(d)
    if a < 0.2:
        return "negligible"
    if a < 0.5:
        return "small"
    if a < 0.8:
        return "medium"
    return "large"


def analytical_ci(diffs: np.ndarray, alpha: float = ALPHA) -> tuple[float, float]:
    """Two-sided analytical CI on the mean of `diffs` using t_{n-1}."""
    n = len(diffs)
    if n < 2:
        return (float("nan"), float("nan"))
    mean = float(np.mean(diffs))
    se = float(np.std(diffs, ddof=1) / math.sqrt(n))
    t_crit = float(stats.t.ppf(1 - alpha / 2, df=n - 1))
    return (mean - t_crit * se, mean + t_crit * se)


def percentile_bootstrap_ci_mean(
    diffs: np.ndarray,
    n_resamples: int = N_BOOTSTRAP,
    rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """Percentile bootstrap CI on the mean of `diffs`.

    Cite: Agarwal et al. 2021, Section A.5 (percentile preferred over BCa
    at small N).
    """
    if rng is None:
        rng = np.random.default_rng(RNG_SEED)
    res = stats.bootstrap(
        (diffs,),
        statistic=np.mean,
        n_resamples=n_resamples,
        method="percentile",
        confidence_level=1 - ALPHA,
        random_state=rng,
        vectorized=True,
    )
    return (float(res.confidence_interval.low), float(res.confidence_interval.high))


def probability_of_improvement(x: np.ndarray, y: np.ndarray) -> float:
    """P(X > Y) per Agarwal et al. 2021 Equation A.2 with mid-rank ties.

    P = (1/(N*K)) * sum_{i,j} S(x_i, y_j)
        with S(x,y) = 1 if y < x, 0.5 if y == x, 0 if y > x.

    Equivalent to mannwhitneyu(x, y).statistic / (N*K).
    """
    n, k = len(x), len(y)
    if n == 0 or k == 0:
        return float("nan")
    u = float(stats.mannwhitneyu(x, y, alternative="two-sided", method="auto").statistic)
    return u / (n * k)


def bootstrap_ci_prob_improvement(
    x: np.ndarray,
    y: np.ndarray,
    n_resamples: int = N_BOOTSTRAP,
    rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """Percentile bootstrap CI on P(X > Y).

    Resamples seed indices with replacement *independently* for each algorithm
    (matching Agarwal et al. 2021 stratified bootstrap with independent
    sampling, Figure A.28).
    """
    if rng is None:
        rng = np.random.default_rng(RNG_SEED + 1)
    n, k = len(x), len(y)
    samples = np.empty(n_resamples)
    for b in range(n_resamples):
        ix = rng.integers(0, n, size=n)
        iy = rng.integers(0, k, size=k)
        samples[b] = probability_of_improvement(x[ix], y[iy])
    lo = float(np.percentile(samples, 100 * (ALPHA / 2)))
    hi = float(np.percentile(samples, 100 * (1 - ALPHA / 2)))
    return (lo, hi)


def benjamini_hochberg_adjusted(p_values: list[float]) -> list[float]:
    """BH-adjusted p-values via SciPy (canonical implementation).

    Returns adjusted p-values; reject at FDR <= q iff adjusted_p <= q.
    Cross-validated against a manual linear step-up implementation on the
    real run families and synthetic edge cases (see development log).
    """
    if len(p_values) == 0:
        return []
    # SciPy requires finite values in [0, 1]; clamp NaN -> 1.0 (most conservative)
    cleaned = [1.0 if (p is None or (isinstance(p, float) and math.isnan(p))) else float(p)
               for p in p_values]
    return [float(p) for p in stats.false_discovery_control(cleaned, method="bh")]


def benjamini_hochberg(p_values: list[float], q: float = ALPHA) -> list[bool]:
    """Return rejection booleans at FDR <= q (thin wrapper for back-compat)."""
    adj = benjamini_hochberg_adjusted(p_values)
    return [bool(a <= q) for a in adj]


# ---------------------------------------------------------------------------
# JSON loaders -> paired arrays
# ---------------------------------------------------------------------------

def _seed_results_to_dict(seed_results: Any) -> dict[int, dict]:
    """Normalise seed_results to dict keyed by int(seed)."""
    if isinstance(seed_results, dict):
        return {int(k): v for k, v in seed_results.items()}
    if isinstance(seed_results, list):
        return {int(item["seed"]): item for item in seed_results}
    raise TypeError(f"Unexpected seed_results type: {type(seed_results)}")


def load_phase1() -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """Phase 1: -> {game: {model: {'train': arr, 'test': arr, 'seeds': arr}}}.

    Some Phase 1 cells (Sokoban) have `avg_test_reward = None` because the
    held-out evaluation did not produce a test reward; we propagate as NaN
    arrays which the comparison runner detects and skips.
    """
    data = json.loads(PHASE1_JSON.read_text())
    out: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for cell in data:
        game = cell["game"]
        model = cell["model"]
        sr = _seed_results_to_dict(cell["seed_results"])
        seeds = sorted(sr.keys())

        def _safe(values: list[Any]) -> np.ndarray:
            return np.array(
                [float(v) if v is not None else float("nan") for v in values],
                dtype=float,
            )

        train = _safe([sr[s]["avg_train_reward"] for s in seeds])
        test = _safe([sr[s]["avg_test_reward"] for s in seeds])
        out.setdefault(game, {})[model] = {
            "train": train,
            "test": test,
            "seeds": np.array(seeds),
        }
    return out


def load_phase2_like(json_path: Path) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """Phase 2 baseline / Ablation 3: nested train/test dicts with mean_reward."""
    data = json.loads(json_path.read_text())
    out: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for cell in data:
        game = cell["game"]
        model = cell["model"]
        sr = _seed_results_to_dict(cell["seed_results"])
        seeds = sorted(sr.keys())
        train = np.array([sr[s]["train"]["mean_reward"] for s in seeds], dtype=float)
        test = np.array([sr[s]["test"]["mean_reward"] for s in seeds], dtype=float)
        out.setdefault(game, {})[model] = {
            "train": train,
            "test": test,
            "seeds": np.array(seeds),
        }
    return out


def load_zero_subgoal() -> dict[str, dict[str, np.ndarray]]:
    """Zero-subgoal: -> {size_label: {'normal': arr, 'zeroed': arr, 'seeds': arr}}."""
    data = json.loads(ZERO_SUBGOAL_JSON.read_text())
    results = data["results"]
    out: dict[str, dict[str, np.ndarray]] = {}
    seeds = [int(r["seed"]) for r in results]
    order = np.argsort(seeds)
    seeds_sorted = np.array(seeds)[order]
    for size_label in ("16x16", "32x32"):
        normal = np.array([results[i][size_label]["normal"]["mean"] for i in order], dtype=float)
        zeroed = np.array([results[i][size_label]["zeroed"]["mean"] for i in order], dtype=float)
        out[size_label] = {
            "normal": normal,
            "zeroed": zeroed,
            "seeds": seeds_sorted,
        }
    return out


# ---------------------------------------------------------------------------
# Comparison runner
# ---------------------------------------------------------------------------

def run_paired_comparison(
    name: str,
    family: str,
    a: np.ndarray,                # the "treatment" / HDORL / normal arm
    b: np.ndarray,                # the "control" / DORL / zeroed arm
    a_label: str,
    b_label: str,
    seeds_a: np.ndarray,
    seeds_b: np.ndarray,
    *,
    compute_prob_improvement: bool,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Run the full battery on a paired comparison.

    `a` and `b` must be aligned by seed (paired). The diff is a - b.
    `compute_prob_improvement` is True for Phase 1 + Ablation 3, False elsewhere.
    """
    assert len(a) == len(b), f"{name}: paired arrays length mismatch {len(a)} vs {len(b)}"
    assert np.array_equal(seeds_a, seeds_b), (
        f"{name}: seed mismatch a={seeds_a.tolist()} b={seeds_b.tolist()}"
    )

    # Drop pairs where either side is NaN (e.g. Phase 1 Sokoban has
    # avg_test_reward = None for every seed).
    finite = np.isfinite(a) & np.isfinite(b)
    if not finite.all():
        a = a[finite]
        b = b[finite]
        seeds_a = seeds_a[finite]
        seeds_b = seeds_b[finite]

    n = len(a)
    if n < 2:
        return {
            "name": name,
            "family": family,
            "n": n,
            "a_label": a_label,
            "b_label": b_label,
            "no_data": True,
            "note": "Insufficient paired data (NaN/None in source JSON).",
        }
    diffs = a - b

    # Means / SDs
    a_mean, a_sd = float(np.mean(a)), float(np.std(a, ddof=1))
    b_mean, b_sd = float(np.mean(b)), float(np.std(b, ddof=1))
    diff_mean = float(np.mean(diffs))
    diff_sd = float(np.std(diffs, ddof=1))

    # Paired t
    t_stat, t_p = stats.ttest_rel(a, b)
    # Wilcoxon — two-sided. Need to handle all-zero diffs gracefully.
    if np.allclose(diffs, 0):
        w_stat, w_p = float("nan"), 1.0
    else:
        w_res = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
        w_stat, w_p = float(w_res.statistic), float(w_res.pvalue)
    # Shapiro on the differences (diagnostic; needs n >= 3)
    if n >= 3 and diff_sd > 0:
        sh = stats.shapiro(diffs)
        shapiro_stat, shapiro_p = float(sh.statistic), float(sh.pvalue)
    else:
        shapiro_stat, shapiro_p = float("nan"), float("nan")
    # Cohen's d_z
    d_z = diff_mean / diff_sd if diff_sd > 0 else float("nan")

    # CIs on mean diff
    ci_analytical = analytical_ci(diffs)
    ci_bootstrap = percentile_bootstrap_ci_mean(diffs, rng=rng)

    # Win counts and sign test
    a_wins = int(np.sum(diffs > 0))
    b_wins = int(np.sum(diffs < 0))
    ties = int(np.sum(diffs == 0))
    if a_wins + b_wins > 0:
        bin_p = float(stats.binomtest(a_wins, a_wins + b_wins, 0.5,
                                      alternative="two-sided").pvalue)
    else:
        bin_p = 1.0

    out: dict[str, Any] = {
        "name": name,
        "family": family,
        "n": n,
        "a_label": a_label,
        "b_label": b_label,
        "a_mean": a_mean, "a_sd": a_sd,
        "b_mean": b_mean, "b_sd": b_sd,
        "diff_mean": diff_mean, "diff_sd": diff_sd,
        "paired_t": {"t": float(t_stat), "p": float(t_p)},
        "wilcoxon": {"W": w_stat, "p": w_p},
        "shapiro_on_diff": {"W": shapiro_stat, "p": shapiro_p},
        "cohens_d_z": float(d_z) if not math.isnan(d_z) else None,
        "cohens_d_z_label": cohen_d_label(d_z) if not math.isnan(d_z) else None,
        "ci95_mean_diff_analytical": [ci_analytical[0], ci_analytical[1]],
        "ci95_mean_diff_bootstrap_percentile": [ci_bootstrap[0], ci_bootstrap[1]],
        "wins_a": a_wins, "wins_b": b_wins, "ties": ties,
        "sign_test_p": bin_p,
    }

    if compute_prob_improvement:
        p_imp = probability_of_improvement(a, b)
        p_imp_lo, p_imp_hi = bootstrap_ci_prob_improvement(a, b, rng=rng)
        # Per Agarwal et al. 2021 Section A.7: significant iff P > 0.5 and the
        # 95% CI does not contain 0.5 (lower CI > 0.5 in the favourable
        # direction); meaningful iff additionally upper CI > 0.75.
        is_sig = bool(p_imp > 0.5 and p_imp_lo > 0.5)
        is_meaningful = bool(is_sig and p_imp_hi > 0.75)
        out["prob_improvement"] = {
            "P": float(p_imp),
            "ci95": [p_imp_lo, p_imp_hi],
            "significant_per_agarwal": is_sig,
            "meaningful_per_agarwal": is_meaningful,
        }

    return out


# ---------------------------------------------------------------------------
# Family driver
# ---------------------------------------------------------------------------

def main() -> None:
    rng = np.random.default_rng(RNG_SEED)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # ---- Load all data
    phase1 = load_phase1()
    phase2 = load_phase2_like(PHASE2_BASELINE_JSON)
    abl3 = load_phase2_like(ABLATION3_JSON)
    zero = load_zero_subgoal()

    all_results: list[dict[str, Any]] = []

    # =========================================================================
    # Family (a) Phase 1 between-architecture (HDORL vs DORL on test rewards)
    # =========================================================================
    family_a_games = ["aliens", "zelda", "sokoban"]
    for game in family_a_games:
        d = phase1[game]["dorl"]
        h = phase1[game]["hdorl"]
        all_results.append(run_paired_comparison(
            name=f"phase1__{game}__test_reward",
            family="(a) Phase 1 between-architecture",
            a=h["test"], b=d["test"],
            a_label="HDORL", b_label="DORL",
            seeds_a=h["seeds"], seeds_b=d["seeds"],
            compute_prob_improvement=True,
            rng=rng,
        ))

    # =========================================================================
    # Family (b) Phase 2 baseline between-architecture (test reward)
    # =========================================================================
    family_b_games = ["obstacles", "doorkey", "multiroom"]
    for game in family_b_games:
        d = phase2[game]["dorl"]
        h = phase2[game]["hdorl"]
        all_results.append(run_paired_comparison(
            name=f"phase2__{game}__test_reward",
            family="(b) Phase 2 baseline between-architecture",
            a=h["test"], b=d["test"],
            a_label="HDORL", b_label="DORL",
            seeds_a=h["seeds"], seeds_b=d["seeds"],
            compute_prob_improvement=False,
            rng=rng,
        ))

    # =========================================================================
    # Family (c) Phase 2 generalisation-gap difference (Option A: additive)
    #     delta_i = (train_HDORL - test_HDORL)_i - (train_DORL - test_DORL)_i
    #
    # We frame this as a paired comparison of per-seed gaps:
    #     a_i = train_HDORL_i - test_HDORL_i      (HDORL gap)
    #     b_i = train_DORL_i  - test_DORL_i       (DORL gap)
    # so diff = a - b = the additive interaction. Smaller is better; we test
    # both directions via two-sided test.
    # =========================================================================
    for game in family_b_games:
        d = phase2[game]["dorl"]
        h = phase2[game]["hdorl"]
        a = h["train"] - h["test"]
        b = d["train"] - d["test"]
        all_results.append(run_paired_comparison(
            name=f"phase2__{game}__gap_difference",
            family="(c) Phase 2 generalisation-gap difference",
            a=a, b=b,
            a_label="HDORL gap", b_label="DORL gap",
            seeds_a=h["seeds"], seeds_b=d["seeds"],
            compute_prob_improvement=False,
            rng=rng,
        ))

    # =========================================================================
    # Family (d) Ablation 3 cross-complexity (DoorKey-16 train, DoorKey-32 test)
    # =========================================================================
    d = abl3["doorkey"]["dorl"]
    h = abl3["doorkey"]["hdorl"]
    for split in ("train", "test"):
        all_results.append(run_paired_comparison(
            name=f"ablation3__doorkey__{split}",
            family="(d) Ablation 3 cross-complexity",
            a=h[split], b=d[split],
            a_label="HDORL", b_label="DORL",
            seeds_a=h["seeds"], seeds_b=d["seeds"],
            compute_prob_improvement=True,
            rng=rng,
        ))

    # =========================================================================
    # Family (e) Analysis 1 zero-subgoal (normal vs zeroed)
    # =========================================================================
    for size_label in ("16x16", "32x32"):
        z = zero[size_label]
        all_results.append(run_paired_comparison(
            name=f"analysis1__doorkey_{size_label}__normal_vs_zeroed",
            family="(e) Analysis 1 zero-subgoal",
            a=z["normal"], b=z["zeroed"],
            a_label="Normal", b_label="Zeroed",
            seeds_a=z["seeds"], seeds_b=z["seeds"],
            compute_prob_improvement=False,
            rng=rng,
        ))

    # =========================================================================
    # BH-FDR within each family on paired-t p-values (Wilcoxon p kept raw for
    # reference). Apply at q = 0.05.
    # =========================================================================
    families = sorted({r["family"] for r in all_results})
    for fam in families:
        idxs = [i for i, r in enumerate(all_results) if r["family"] == fam
                and not r.get("no_data", False)]
        # Paired-t adjusted q-values via SciPy
        ps = [all_results[i]["paired_t"]["p"] for i in idxs]
        adj_t = benjamini_hochberg_adjusted(ps)
        for i, q_adj in zip(idxs, adj_t):
            all_results[i]["paired_t"]["q_bh"] = float(q_adj)
            all_results[i]["bh_fdr_paired_t_q05"] = bool(q_adj <= ALPHA)
        # Wilcoxon adjusted q-values via SciPy (NaN -> 1.0 for BH purposes)
        ps_w = [all_results[i]["wilcoxon"]["p"] for i in idxs]
        ps_w_clean = [1.0 if math.isnan(p) else p for p in ps_w]
        adj_w = benjamini_hochberg_adjusted(ps_w_clean)
        for i, q_adj in zip(idxs, adj_w):
            all_results[i]["wilcoxon"]["q_bh"] = float(q_adj)
            all_results[i]["bh_fdr_wilcoxon_q05"] = bool(q_adj <= ALPHA)

    # =========================================================================
    # Write outputs
    # =========================================================================
    json_path = ANALYSIS_DIR / f"full_statistical_summary_{timestamp}.json"
    md_path = ANALYSIS_DIR / f"full_statistical_summary_{timestamp}.md"

    payload = {
        "timestamp": timestamp,
        "config": {
            "alpha": ALPHA,
            "n_bootstrap": N_BOOTSTRAP,
            "rng_seed": RNG_SEED,
            "bh_fdr_q": ALPHA,
            "bh_fdr_implementation": "scipy.stats.false_discovery_control(method='bh')",
            "bootstrap_method": "percentile",
            "bootstrap_citation": "Agarwal et al. 2021, Section A.5",
            "prob_improvement_citation": "Agarwal et al. 2021, Equation A.2",
            "paired_t_wilcoxon_citation": "Henderson et al. 2018",
            "bh_fdr_citation": "Benjamini & Hochberg 1995",
        },
        "input_files": {
            "phase1": str(PHASE1_JSON),
            "phase2_baseline": str(PHASE2_BASELINE_JSON),
            "ablation3": str(ABLATION3_JSON),
            "zero_subgoal": str(ZERO_SUBGOAL_JSON),
        },
        "results": all_results,
    }
    json_path.write_text(json.dumps(payload, indent=2))
    md_path.write_text(render_markdown(payload))

    print(f"\nWrote {json_path}")
    print(f"Wrote {md_path}\n")
    print_terminal_summary(all_results)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def fmt_p(p: float | None) -> str:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "n/a"
    if p < 1e-4:
        return "<1e-4"
    return f"{p:.4f}"


def fmt_ci(lo: float, hi: float) -> str:
    return f"[{lo:+.3f}, {hi:+.3f}]"


def render_markdown(payload: dict[str, Any]) -> str:
    cfg = payload["config"]
    lines: list[str] = []
    lines.append(f"# Full Statistical Summary  ({payload['timestamp']})")
    lines.append("")
    lines.append("Generated by `code/scripts/analyze_all_stats.py`. ")
    lines.append("Single source of truth for §m-stats and Chapter 4 tables. ")
    lines.append(f"Bootstrap: percentile, {cfg['n_bootstrap']:,} resamples "
                 f"(Agarwal et al. 2021, Section A.5). ")
    lines.append(f"Probability of improvement: Equation A.2, mid-rank ties; "
                 f"CI via independent percentile bootstrap.  ")
    lines.append(f"BH-FDR at q = {cfg['bh_fdr_q']} applied within each family on "
                 f"paired-t and Wilcoxon p-values separately.")
    lines.append("")

    families = sorted({r["family"] for r in payload["results"]})
    for fam in families:
        lines.append(f"## {fam}")
        lines.append("")
        rows = [r for r in payload["results"] if r["family"] == fam]
        any_pi = any("prob_improvement" in r for r in rows)

        header = [
            "Comparison", "n",
            f"{rows[0]['a_label']} (mean ± sd)",
            f"{rows[0]['b_label']} (mean ± sd)",
            "Δ mean (a-b)",
            "Cohen's d_z",
            "Paired-t p", "q_BH(t)", "BH(t)",
            "Wilcoxon p", "q_BH(W)", "BH(W)",
            "Shapiro p",
            "95% CI analytical",
            "95% CI bootstrap",
            "Wins (a/b/ties)",
        ]
        if any_pi:
            header += ["P(a>b)", "P CI"]

        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "|".join(["---"] * len(header)) + "|")

        for r in rows:
            if r.get("no_data"):
                cells = [f"`{r['name']}`", f"{r['n']}"]
                cells += [r["note"]] + ["—"] * (len(header) - 3)
                lines.append("| " + " | ".join(cells) + " |")
                continue
            cells = [
                f"`{r['name']}`",
                f"{r['n']}",
                f"{r['a_mean']:.3f} ± {r['a_sd']:.3f}",
                f"{r['b_mean']:.3f} ± {r['b_sd']:.3f}",
                f"{r['diff_mean']:+.3f}",
                (f"{r['cohens_d_z']:+.3f} ({r['cohens_d_z_label']})"
                 if r['cohens_d_z'] is not None else "n/a"),
                fmt_p(r["paired_t"]["p"]),
                fmt_p(r["paired_t"].get("q_bh")),
                "✓" if r["bh_fdr_paired_t_q05"] else "—",
                fmt_p(r["wilcoxon"]["p"]),
                fmt_p(r["wilcoxon"].get("q_bh")),
                "✓" if r["bh_fdr_wilcoxon_q05"] else "—",
                fmt_p(r["shapiro_on_diff"]["p"]),
                fmt_ci(*r["ci95_mean_diff_analytical"]),
                fmt_ci(*r["ci95_mean_diff_bootstrap_percentile"]),
                f"{r['wins_a']}/{r['wins_b']}/{r['ties']}",
            ]
            if any_pi:
                if "prob_improvement" in r:
                    pi = r["prob_improvement"]
                    pi_flag = ""
                    if pi["meaningful_per_agarwal"]:
                        pi_flag = " ★★"
                    elif pi["significant_per_agarwal"]:
                        pi_flag = " ★"
                    cells += [
                        f"{pi['P']:.3f}{pi_flag}",
                        f"[{pi['ci95'][0]:.3f}, {pi['ci95'][1]:.3f}]",
                    ]
                else:
                    cells += ["—", "—"]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("**Legend.** ")
    lines.append("`Δ mean` is the paired difference (a − b). ")
    lines.append("`Cohen's d_z = mean(diff) / sd(diff, ddof=1)`. ")
    lines.append("`BH(t)` and `BH(W)` mark rejection at FDR q = 0.05 within the family on paired-t and Wilcoxon p-values respectively; `q_BH(t)` and `q_BH(W)` are the corresponding BH-adjusted p-values from `scipy.stats.false_discovery_control`. ")
    lines.append("`Shapiro p` is the Shapiro–Wilk p-value on the *differences* and is reported as a diagnostic only — it does not gate test selection. ")
    lines.append("`P(a>b)` is Agarwal's probability of improvement (Equation A.2, mid-rank ties); ")
    lines.append("★ = `P > 0.5` and the lower CI is also `> 0.5` (statistically significant per Agarwal); ")
    lines.append("★★ = the upper CI exceeds 0.75 (statistically meaningful per Bouthillier et al.). ")
    lines.append("Wins counts seeds where the paired difference is strictly positive / negative / zero.")
    return "\n".join(lines) + "\n"


def print_terminal_summary(results: list[dict[str, Any]]) -> None:
    print("=" * 80)
    print(" SUMMARY (paired DORL/Zeroed vs HDORL/Normal)")
    print("=" * 80)
    fam_now = ""
    for r in results:
        if r["family"] != fam_now:
            fam_now = r["family"]
            print()
            print(f"  {fam_now}")
            print(f"  {'-' * 76}")
        if r.get("no_data"):
            print(f"    {r['name']:<48} n={r['n']:<3} -- {r['note']}")
            continue
        d_label = r["cohens_d_z_label"] or "n/a"
        d_val = r["cohens_d_z"] if r["cohens_d_z"] is not None else float("nan")
        bh_t = "BH✓" if r["bh_fdr_paired_t_q05"] else "BH—"
        ci_lo, ci_hi = r["ci95_mean_diff_bootstrap_percentile"]
        line = (
            f"    {r['name']:<48} n={r['n']:<3} "
            f"Δ={r['diff_mean']:+.3f}  "
            f"d_z={d_val:+.2f} ({d_label[:4]})  "
            f"t-p={fmt_p(r['paired_t']['p']):>7} {bh_t}  "
            f"boot95=[{ci_lo:+.3f},{ci_hi:+.3f}]"
        )
        if "prob_improvement" in r:
            pi = r["prob_improvement"]
            line += f"  P={pi['P']:.2f}"
            if pi["meaningful_per_agarwal"]:
                line += "★★"
            elif pi["significant_per_agarwal"]:
                line += "★"
        print(line)
    print()


if __name__ == "__main__":
    main()
