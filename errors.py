"""Percentile confidence interval for image-level ROC AUC, resampling groups.

Install: python -m pip install numpy pandas scikit-learn
Run:     python group_bootstrap_auc.py data.csv --n-bootstrap 10000 --seed 42

Assumes independent groups, binary targets (0/1), and column '1' containing
the probability of class 1. The 'predictions' column is not needed for AUC.
All rows within a selected group stay together. Groups drawn multiple times
contribute their rows multiple times. Groups may contain mixed target labels.
This estimates pooled image-level AUC, not AUC after averaging by group.
"""

import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def group_bootstrap_auc(df, n_bootstrap=10000, confidence_level=0.95, seed=42):
    """Return observed AUC, percentile CI, valid bootstrap AUCs and skip count.

    Draw G groups uniformly with replacement per iteration, where G is the
    number of distinct group IDs. The resulting number of rows can vary.
    Single-class resamples have undefined AUC and are excluded (and reported).
    The CI therefore uses only resamples containing both target classes.
    """
    required = ["group_id", "targets", "1"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if df.empty:
        raise ValueError("The input contains no rows.")
    if df[required].isna().any().any():
        raise ValueError("group_id, targets and '1' must not contain missing values.")
    if not isinstance(n_bootstrap, (int, np.integer)) or n_bootstrap < 2:
        raise ValueError("n_bootstrap must be an integer of at least 2.")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1.")

    targets = pd.to_numeric(df["targets"], errors="raise").to_numpy(dtype=float)
    scores = pd.to_numeric(df["1"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(targets).all() or not np.isfinite(scores).all():
        raise ValueError("Targets and class-1 probabilities must be finite.")
    if set(np.unique(targets)) != {0, 1}:
        raise ValueError("targets must contain both classes, encoded as 0 and 1.")
    if np.any((scores < 0) | (scores > 1)):
        raise ValueError("Column '1' must contain class-1 probabilities in [0, 1].")

    # Factorize keeps a stable ordering and uses positions, not DataFrame labels.
    group_codes, group_ids = pd.factorize(df["group_id"], sort=False)
    n_groups = len(group_ids)
    if n_groups < 2:
        raise ValueError("At least two distinct groups are required.")
    group_rows = [np.flatnonzero(group_codes == i) for i in range(n_groups)]

    observed_auc = float(roc_auc_score(targets, scores))
    rng = np.random.default_rng(seed)
    bootstrap_aucs = []
    skipped = 0

    for _ in range(n_bootstrap):
        sampled_groups = rng.integers(0, n_groups, size=n_groups)

        # Concatenation preserves repeated draws. Using isin() would lose them.
        sampled_rows = np.concatenate([group_rows[i] for i in sampled_groups])
        sampled_targets = targets[sampled_rows]
        if np.unique(sampled_targets).size < 2:
            skipped += 1
            continue

        bootstrap_aucs.append(
            roc_auc_score(sampled_targets, scores[sampled_rows])
        )

    if skipped:
        warnings.warn(
            f"Excluded {skipped}/{n_bootstrap} single-class resamples. "
            "The CI is conditional on resamples containing both classes; "
            "frequent exclusions indicate an unstable interval.",
            stacklevel=2,
        )
    if len(bootstrap_aucs) < 2:
        raise ValueError("Too few valid resamples to estimate a confidence interval.")

    bootstrap_aucs = np.asarray(bootstrap_aucs)
    alpha = 1 - confidence_level
    lower, upper = np.quantile(bootstrap_aucs, [alpha / 2, 1 - alpha / 2])
    return {
        "auc": observed_auc,
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "confidence_level": confidence_level,
        "n_groups": n_groups,
        "n_valid": len(bootstrap_aucs),
        "n_skipped": skipped,
        "bootstrap_aucs": bootstrap_aucs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", help="CSV containing group_id, targets and '1'.")
    parser.add_argument("--n-bootstrap", type=int, default=10000)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sep", default=",", help="CSV delimiter (default: comma).")
    args = parser.parse_args()

    # Reading group IDs as strings preserves IDs such as '001' and '01'.
    df = pd.read_csv(args.csv_path, sep=args.sep, dtype={"group_id": "string"})
    result = group_bootstrap_auc(
        df, args.n_bootstrap, args.confidence_level, args.seed
    )
    print(f"Images: {len(df)}; groups: {result['n_groups']}")
    print(f"ROC AUC: {result['auc']:.4f}")
    print(
        f"{100 * result['confidence_level']:g}% percentile CI: "
        f"[{result['ci_lower']:.4f}, {result['ci_upper']:.4f}]"
    )
    print(
        f"Valid resamples: {result['n_valid']}; "
        f"single-class resamples excluded: {result['n_skipped']}"
    )


if __name__ == "__main__":
    main()
    
