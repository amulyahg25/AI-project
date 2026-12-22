import pandas as pd
import numpy as np


def calculate_correlation(observations, min_samples=20):
    """Calculate Spearman correlations using pairwise valid observations."""

    if not observations:
        return {
            "status": "insufficient_data",
            "correlations": [],
            "sample_count": 0
        }

    df = pd.DataFrame(observations)
    numeric_df = df.select_dtypes(include="number")
    numeric_df = numeric_df.replace([np.inf, -np.inf], np.nan)

    columns = list(numeric_df.columns)
    results = []
    eligible_pairs = 0
    max_pair_samples = 0

    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            metric_a = columns[i]
            metric_b = columns[j]

            pair_df = numeric_df[[metric_a, metric_b]].dropna()
            pair_sample_count = len(pair_df)

            if pair_sample_count < min_samples:
                continue

            eligible_pairs += 1
            max_pair_samples = max(max_pair_samples, pair_sample_count)

            value = pair_df[metric_a].corr(
                pair_df[metric_b],
                method="spearman"
            )

            if pd.notna(value) and abs(value) >= 0.7:
                results.append({
                    "metric_a": metric_a,
                    "metric_b": metric_b,
                    "correlation": round(float(value), 3),
                    "relationship": (
                        "positive" if value > 0 else "negative"
                    ),
                    "sample_count": pair_sample_count
                })

    return {
        "status": "success" if eligible_pairs else "insufficient_data",
        "correlations": results,
        "sample_count": max_pair_samples
    }


def explain_feature_deviations(
    current,
    baseline
):

    results = []

    for metric, value in current.items():

        if metric not in baseline:
            continue

        mean = baseline[metric]["mean"]
        std = baseline[metric]["std"]

        if std <= 0:
            continue

        z_score = (
            value - mean
        ) / std

        results.append({

            "metric": metric,

            "current": float(value),

            "baseline": float(mean),

            "z_score": round(
                float(z_score), 2
            ),

            "deviation": (
                "high"
                if z_score > 0
                else "low"
            )

        })

    results.sort(
        key=lambda x: abs(x["z_score"]),
        reverse=True
    )

    return results
