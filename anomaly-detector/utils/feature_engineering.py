import numpy as np
import pandas as pd


# Features used by the release-aware Isolation Forest model
ML_FEATURES = [
    "request_rate",
    "token_rate",
    "latency_avg",
    "error_pct",
    "cpu_usage",
    "mem_rss_mb",
    "mem_pct",
    "net_tx",
    "queue_depth",
]


def build_feature_dataframe(observations):

    if not observations:
        return pd.DataFrame(columns=ML_FEATURES)

    df = pd.DataFrame(observations)

    missing = [
        feature
        for feature in ML_FEATURES
        if feature not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing features: {missing}"
        )

    df = df[ML_FEATURES].copy()

    for feature in ML_FEATURES:
        df[feature] = pd.to_numeric(
            df[feature],
            errors="coerce"
        )

    return df


def validate_features(df):

    if df.empty:
        return False

    if not all(feature in df.columns for feature in ML_FEATURES):
        return False

    values = df[ML_FEATURES].to_numpy(dtype=float)

    # Reject NaN and infinity
    if not np.isfinite(values).all():
        return False

    return True
