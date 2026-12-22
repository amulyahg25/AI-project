from utils.correlation import calculate_correlation


def run_tests():

    # Test 1: Strong positive correlation.
    observations = [
        {
            "cpu_usage": float(i),
            "mem_usage": float(i * 2),
        }
        for i in range(30)
    ]

    result = calculate_correlation(observations)

    positive = [
        item for item in result["correlations"]
        if item["metric_a"] == "cpu_usage"
        and item["metric_b"] == "mem_usage"
    ]

    assert positive
    assert positive[0]["correlation"] == 1.0
    assert positive[0]["relationship"] == "positive"

    print("PASS: Strong positive correlation detected.")

    # Test 2: Strong negative correlation.
    observations = [
        {
            "cpu_usage": float(i),
            "free_memory": float(100 - i),
        }
        for i in range(30)
    ]

    result = calculate_correlation(observations)

    negative = [
        item for item in result["correlations"]
        if item["metric_a"] == "cpu_usage"
        and item["metric_b"] == "free_memory"
    ]

    assert negative
    assert negative[0]["correlation"] == -1.0
    assert negative[0]["relationship"] == "negative"

    print("PASS: Strong negative correlation detected.")

    # Test 3: Weak correlation.
    observations = [
        {
            "cpu_usage": float(i),
            "alternating_metric": float(i % 2),
        }
        for i in range(30)
    ]

    result = calculate_correlation(observations)

    assert not any(
        {
            item["metric_a"],
            item["metric_b"]
        } == {"cpu_usage", "alternating_metric"}
        for item in result["correlations"]
    )

    print("PASS: Weak correlation is not reported.")

    # Test 4: Insufficient observations.
    observations = [
        {
            "cpu_usage": float(i),
            "mem_usage": float(i * 2),
        }
        for i in range(19)
    ]

    result = calculate_correlation(observations)

    assert result["status"] == "insufficient_data"
    assert result["correlations"] == []

    print("PASS: Fewer than 20 observations rejected.")

    # Test 5: Constant metric.
    observations = [
        {
            "cpu_usage": float(i),
            "constant_metric": 10.0,
        }
        for i in range(30)
    ]

    result = calculate_correlation(observations)

    assert result["status"] == "success"

    assert not any(
        "constant_metric" in (
            item["metric_a"],
            item["metric_b"]
        )
        for item in result["correlations"]
    )

    print("PASS: Constant metric does not produce a correlation.")

    print("\nAll correlation validation tests passed.")


if __name__ == "__main__":
    run_tests()
