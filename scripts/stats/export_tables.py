"""
export_tables: Aggregates the tidy dataset into per-metric stats tables.

For each metric in [reward, unmet_kwh, diesel_liters, battery_cycles]:
  - Groups by algorithm
  - Computes mean, std, CI bounds, n_seeds
  - Optionally runs pairwise Mann-Whitney U tests with Holm-Bonferroni correction
    and computes Hedges' g or Cliff's delta effect sizes

Writes reports/tables/{metric}_stats.csv for each metric.

Usage:
    python -m scripts.stats.export_tables --tidy results/tidy/master.parquet
    python -m scripts.stats.export_tables --tidy results/tidy/master.parquet --significance
"""
from __future__ import annotations
import argparse
import logging
import sys
from itertools import combinations
from pathlib import Path

import pandas as pd

from scripts.stats.ci import bootstrap_ci, se_ci
from scripts.stats.compare import pairwise_test, holm_bonferroni
from scripts.stats.effect_size import hedges_g, cliffs_delta

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

METRICS = ["reward", "unmet_kwh", "diesel_liters", "battery_cycles"]

# Map metric name → tidy column name (per-seed mean)
_METRIC_COL = {m: f"{m}_mean" for m in METRICS}


def _compute_stats(
    tidy_df: pd.DataFrame,
    metric: str,
    ci_method: str,
    n_resamples: int,
    confidence: float,
    significance: bool,
    effect_size_method: str,
) -> pd.DataFrame:
    """Compute stats table rows for one metric."""
    col = _METRIC_COL[metric]
    if col not in tidy_df.columns:
        logger.warning("Column %s not found — skipping metric %s", col, metric)
        return pd.DataFrame()

    algos = tidy_df["algorithm"].unique().tolist()
    algo_values: dict[str, list[float]] = {}
    for algo in algos:
        vals = tidy_df.loc[tidy_df["algorithm"] == algo, col].dropna().tolist()
        algo_values[algo] = vals

    rows = []
    for algo, vals in algo_values.items():
        n = len(vals)
        mean = sum(vals) / n if n > 0 else float("nan")
        std = pd.Series(vals).std(ddof=1) if n > 1 else 0.0

        if n == 1:
            logger.warning(
                "CI cannot be computed with n_seeds=1 for algorithm=%s metric=%s — setting CI to NaN",
                algo, metric,
            )
            ci_lo, ci_hi = float("nan"), float("nan")
        elif ci_method == "bootstrap":
            ci_lo, ci_hi = bootstrap_ci(vals, confidence=confidence, n_resamples=n_resamples)
        else:
            ci_lo, ci_hi = se_ci(vals, confidence=confidence)

        rows.append({
            "algorithm": algo,
            "metric": metric,
            "mean": mean,
            "std": std,
            "ci_lower": ci_lo,
            "ci_upper": ci_hi,
            "n_seeds": n,
            "ci_method": ci_method,
            "effect_size": None,
            "effect_size_metric": None,
            "p_raw": None,
            "p_corrected": None,
            "comparison_algorithm": None,
        })

    if not significance or len(algos) < 2:
        return pd.DataFrame(rows)

    # Pairwise significance tests
    pairs = list(combinations(algos, 2))
    raw_p_values = []
    pair_results = []
    for a1, a2 in pairs:
        result = pairwise_test(algo_values[a1], algo_values[a2])
        raw_p_values.append(result["p_raw"])

        es: float
        if effect_size_method == "cliffs_delta":
            es = cliffs_delta(algo_values[a1], algo_values[a2])
        else:
            es = hedges_g(algo_values[a1], algo_values[a2])

        pair_results.append({
            "algorithm": a1,
            "comparison_algorithm": a2,
            "p_raw": result["p_raw"],
            "statistic": result["statistic"],
            "effect_size": es,
        })

    corrected = holm_bonferroni(raw_p_values)

    pairwise_rows = []
    for pr, p_corr in zip(pair_results, corrected):
        pairwise_rows.append({
            "algorithm": pr["algorithm"],
            "metric": metric,
            "mean": None,
            "std": None,
            "ci_lower": None,
            "ci_upper": None,
            "n_seeds": len(algo_values[pr["algorithm"]]),
            "ci_method": ci_method,
            "effect_size": pr["effect_size"],
            "effect_size_metric": effect_size_method,
            "p_raw": pr["p_raw"],
            "p_corrected": p_corr,
            "comparison_algorithm": pr["comparison_algorithm"],
        })

    return pd.DataFrame(rows + pairwise_rows)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Export per-metric stats tables from the tidy dataset"
    )
    p.add_argument("--tidy", default="results/tidy/master.parquet")
    p.add_argument("--out-dir", default="reports/tables")
    p.add_argument("--significance", action="store_true", default=False)
    p.add_argument(
        "--ci-method", choices=["bootstrap", "se"], default="bootstrap",
        help="CI method: bootstrap (default) or se (standard error)"
    )
    p.add_argument("--n-resamples", type=int, default=9999)
    p.add_argument("--confidence", type=float, default=0.95)
    p.add_argument(
        "--effect-size", choices=["hedges_g", "cliffs_delta"], default="hedges_g",
        dest="effect_size_method",
    )
    args = p.parse_args()

    tidy_path = Path(args.tidy)
    if not tidy_path.exists():
        logger.error("Tidy dataset not found: %s", tidy_path)
        sys.exit(2)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if tidy_path.suffix == ".parquet":
        tidy_df = pd.read_parquet(tidy_path)
    else:
        tidy_df = pd.read_csv(tidy_path)

    logger.info("Loaded %d rows from %s", len(tidy_df), tidy_path)

    for metric in METRICS:
        df_stats = _compute_stats(
            tidy_df, metric,
            ci_method=args.ci_method,
            n_resamples=args.n_resamples,
            confidence=args.confidence,
            significance=args.significance,
            effect_size_method=args.effect_size_method,
        )
        if df_stats.empty:
            continue
        out_path = out_dir / f"{metric}_stats.csv"
        df_stats.to_csv(out_path, index=False)
        logger.info("Written %s", out_path)

    logger.info("Stats tables complete.")


if __name__ == "__main__":
    main()
