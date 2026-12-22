import os
import hashlib
import tempfile

from utils.release_baseline_service import (
    ReleaseBaselineService,
    FEATURE_MAP,
)


def checksum(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        digest.update(f.read())
    return digest.hexdigest()


def make_history(sample_count=60, offset=10):
    history = {}

    for feature, history_key in FEATURE_MAP.items():
        history[history_key] = [
            float(i + offset) for i in range(sample_count)
        ]

    return history


def make_history_observations(sample_count=60, offset=10):
    return [
        {
            feature: float(i + offset)
            for feature in FEATURE_MAP
        }
        for i in range(sample_count)
    ]


def run_tests():
    with tempfile.TemporaryDirectory(
        prefix="aiops-baseline-test-"
    ) as temp_dir:

        print("Temporary test directory:", temp_dir)

        service = ReleaseBaselineService(
            base_dir=temp_dir,
            min_samples=60
        )

        # Create isolated v1.0 and v1.1 baseline fixtures.
        service.manager.save_baseline(
            "v1.0",
            make_history_observations(offset=10),
            list(FEATURE_MAP.keys())
        )

        service.manager.save_baseline(
            "v1.1",
            make_history_observations(offset=20),
            list(FEATURE_MAP.keys())
        )

        v10_path = os.path.join(
            temp_dir, "v1.0_baseline.json"
        )
        v11_path = os.path.join(
            temp_dir, "v1.1_baseline.json"
        )

        v10_before = checksum(v10_path)
        v11_before = checksum(v11_path)

        # Test 1: Existing v1.0 baseline is loaded.
        result = service.create_or_load_baseline(
            "v1.0", make_history()
        )
        assert result["status"] == "existing"
        assert checksum(v10_path) == v10_before
        print("PASS: Existing v1.0 baseline was not overwritten.")

        # Test 2: Existing v1.1 baseline is loaded.
        result = service.create_or_load_baseline(
            "v1.1", make_history()
        )
        assert result["status"] == "existing"
        assert checksum(v11_path) == v11_before
        print("PASS: Existing v1.1 baseline was not overwritten.")

        # Test 3: A new v1.2 baseline is created.
        result = service.create_or_load_baseline(
            "v1.2", make_history()
        )
        assert result["status"] == "created"
        assert result["sample_count"] == 60

        v12_path = os.path.join(
            temp_dir, "v1.2_baseline.json"
        )
        assert os.path.exists(v12_path)
        print("PASS: New v1.2 baseline created.")

        # Test 4: Direct duplicate save is rejected.
        try:
            service.manager.save_baseline(
                "v1.2",
                make_history_observations(),
                list(FEATURE_MAP.keys())
            )
        except FileExistsError:
            print("PASS: Duplicate v1.2 save rejected.")
        else:
            raise AssertionError(
                "Duplicate save unexpectedly overwrote v1.2."
            )

        # Test 5: Compare v1.0 and v1.2.
        comparison = service.compare_releases(
            "v1.0", "v1.2"
        )
        assert comparison["previous_version"] == "v1.0"
        assert comparison["current_version"] == "v1.2"
        assert len(comparison["metrics"]) > 0

        comparison_path = os.path.join(
            temp_dir,
            "v1.0_to_v1.2_comparison.json"
        )
        assert os.path.exists(comparison_path)
        print("PASS: v1.0-to-v1.2 comparison generated.")

        # Confirm original temporary baselines remain unchanged.
        assert checksum(v10_path) == v10_before
        assert checksum(v11_path) == v11_before

        print("\nAll release baseline isolation tests passed.")


if __name__ == "__main__":
    run_tests()
