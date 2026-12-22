import numpy as np
from utils.correlation import calculate_correlation


def run_tests():

    observations = []

    for i in range(30):
        observations.append({
            "cpu_usage": float(i),
            "mem_usage": float(i * 2),
            "network_usage": float(i * 3),
        })

    observations[5]["cpu_usage"] = np.nan
    observations[10]["mem_usage"] = np.inf
    observations[15]["network_usage"] = -np.inf

    result = calculate_correlation(observations)

    print("Result status:", result["status"])
    print("Detected correlations:", result["correlations"])

    print("\nInvalid-value validation completed.")


if __name__ == "__main__":
    run_tests()
