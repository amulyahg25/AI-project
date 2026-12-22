import numpy as np
import detector


def test_constant_metric():
    """Constant historical values should not generate a Z-score."""
    values = [10.0] * 10 + [15.0]

    result = detector.detect_statistical(
        values, "test_constant"
    )

    assert result is None
    print("PASS: Constant metric is ignored")


def test_near_zero_variance():
    """Near-zero historical variance should be ignored."""
    values = [10.0 + (i * 1e-14) for i in range(10)]
    values.append(15.0)

    result = detector.detect_statistical(
        values, "test_near_zero"
    )

    assert result is None
    print("PASS: Near-zero variance is ignored")


def test_normal_variation():
    """A normal observation should not trigger an anomaly."""
    values = [
        10.0, 10.2, 9.9, 10.1, 10.0,
        9.8, 10.2, 10.1, 9.9, 10.0,
        10.1
    ]

    result = detector.detect_statistical(
        values, "test_normal"
    )

    assert result is None
    print("PASS: Normal variation is not flagged")


def test_significant_deviation():
    """A sufficiently large deviation should be detected."""
    values = [
        10.0, 10.1, 9.9, 10.0, 10.2,
        9.8, 10.1, 10.0, 9.9, 10.1,
        20.0
    ]

    result = detector.detect_statistical(
        values, "test_anomaly"
    )

    assert result is not None
    assert result["metric"] == "test_anomaly"
    assert result["z_score"] > 2.5

    print(
        "PASS: Significant deviation detected; "
        f"Z-score={result['z_score']}"
    )


def run_tests():
    tests = [
        test_constant_metric,
        test_near_zero_variance,
        test_normal_variation,
        test_significant_deviation,
    ]

    for test in tests:
        test()

    print("\nAll statistical validation tests passed.")


if __name__ == "__main__":
    run_tests()


def test_ml_anomaly_explanation():
    """Verify v4 explanations skip near-zero variance metrics."""

    from unittest.mock import patch

    feature_names = list(detector.historical_data.keys())

    # Reset release history for isolated test data.
    history = detector.get_release_history("test-v4")
    for key in history:
        history[key].clear()

    # Create 20 observations for all 16 features.
    for i in range(20):
        for key in feature_names:
            history[key].append(10.0)

    # Simulated current observation.
    history["mem_pct"][-1] = 0.20
    history["mem_rss_mb"][-1] = 120.0
    history["cpu_usage"][-1] = 20.0
    history["net_rx"][-1] = 40.0
    history["net_tx"][-1] = 60.0

    # Simulated original v1.0 baseline statistics.
    means = {key: 10.0 for key in feature_names}
    stds = {key: 2.0 for key in feature_names}

    # These metrics have zero or near-zero variation.
    means["mem_pct"] = 0.1469266717613793
    stds["mem_pct"] = 5.602278556055906e-17

    means["mem_rss_mb"] = 93.9296875
    stds["mem_rss_mb"] = 0.0

    # A fake model forces the anomaly branch.
    class FakeModel:
        def score_samples(self, data):
            return np.array([-0.45])

        def predict(self, data):
            return np.array([-1])

    old_state = (
        detector._baseline_model,
        detector._baseline_stats,
        detector._baseline_version,
    )

    try:
        detector._baseline_model = FakeModel()
        detector._baseline_stats = {
            "mean": means,
            "std": stds,
        }
        detector._baseline_version = "v1.0"

        result = detector.detect_ml_anomalies("test-v4")

        assert len(result) == 1

        anomaly = result[0]
        abnormal = anomaly["abnormal_metrics"]

        assert "mem_pct" not in abnormal
        assert "mem_rss_mb" not in abnormal

        assert "cpu_usage" in abnormal
        assert "net_rx" in abnormal
        assert "net_tx" in abnormal

        expected_primary = max(
            abnormal,
            key=lambda key: abs(abnormal[key]["z_score"])
        )

        assert anomaly["primary_metric"] == expected_primary

        print("PASS: Near-zero variance metrics excluded")
        print("PASS: Valid metric Z-scores calculated")
        print(
            "PASS: Primary metric selected:",
            anomaly["primary_metric"]
        )
        print("ML anomaly explanation:", abnormal)

    finally:
        detector._baseline_model = old_state[0]
        detector._baseline_stats = old_state[1]
        detector._baseline_version = old_state[2]

        for key in history:
            history[key].clear()


# Extend the existing test runner.
_original_run_tests = run_tests


def run_tests():
    _original_run_tests()
    test_ml_anomaly_explanation()


if __name__ == "__main__":
    run_tests()
