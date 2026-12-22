import os
import json
import tempfile

from utils.release_baseline_service import (
    ReleaseBaselineService,
    FEATURE_MAP,
)


def create_history(count=60):
    return {
        history_key: [float(i + 10) for i in range(count)]
        for history_key in FEATURE_MAP.values()
    }


def run_tests():
    with tempfile.TemporaryDirectory(
        prefix="aiops-release-state-"
    ) as temp_dir:

        service = ReleaseBaselineService(
            base_dir=temp_dir,
            min_samples=60
        )

        # Test 1: First release.
        state = service.record_version("v1.0")

        assert state["active_version"] == "v1.0"
        assert state["previous_version"] is None
        assert state["comparison_pending"] is False

        print("PASS: Initial v1.0 release recorded.")

        # Test 2: Re-recording the same release.
        state = service.record_version("v1.0")

        assert state["active_version"] == "v1.0"
        assert state["previous_version"] is None
        assert state["comparison_pending"] is False

        print("PASS: Same release does not create a transition.")

        # Test 3: Upgrade to v1.1.
        state = service.record_version("v1.1")

        assert state["active_version"] == "v1.1"
        assert state["previous_version"] == "v1.0"
        assert state["comparison_pending"] is True

        print("PASS: v1.0 -> v1.1 transition recorded.")

        # Test 4: Comparison waits for missing baselines.
        result = service.compare_pending_release()

        assert result["status"] == "waiting_for_baselines"
        print("PASS: Comparison waits when baselines are missing.")

        # Create baselines for v1.0 and v1.1.
        history = create_history()

        for version in ("v1.0", "v1.1"):
            result = service.create_or_load_baseline(
                version, history
            )
            assert result["status"] == "created"

        # Test 5: Pending comparison completes.
        result = service.compare_pending_release()

        assert result["status"] == "completed"

        state = service._load_state()

        assert state["active_version"] == "v1.1"
        assert state["previous_version"] == "v1.0"
        assert state["comparison_pending"] is False
        assert state["comparison_file"] == (
            "v1.0_to_v1.1_comparison.json"
        )

        print("PASS: v1.0 -> v1.1 comparison completed.")

        # Test 6: Repeated comparison does not run again.
        result = service.compare_pending_release()

        assert result["status"] == "no_pending_comparison"
        print("PASS: Completed comparison is not repeated.")

        # Test 7: Upgrade to v1.2.
        state = service.record_version("v1.2")

        assert state["active_version"] == "v1.2"
        assert state["previous_version"] == "v1.1"
        assert state["comparison_pending"] is True

        print("PASS: v1.1 -> v1.2 transition recorded.")

        # Test 8: Missing v1.2 baseline.
        result = service.compare_pending_release()

        assert result["status"] == "waiting_for_baselines"
        print("PASS: v1.1 -> v1.2 waits for its baseline.")

        # Create v1.2 baseline and complete comparison.
        result = service.create_or_load_baseline(
            "v1.2", history
        )
        assert result["status"] == "created"

        result = service.compare_pending_release()

        assert result["status"] == "completed"

        state = service._load_state()

        assert state["active_version"] == "v1.2"
        assert state["previous_version"] == "v1.1"
        assert state["comparison_pending"] is False

        print("PASS: v1.1 -> v1.2 comparison completed.")

        # Test 9: Invalid version is rejected.
        try:
            service.record_version("unknown")
        except ValueError:
            print("PASS: Invalid release version rejected.")
        else:
            raise AssertionError(
                "Invalid release version was accepted."
            )

        print("\nAll release-state tests passed.")


if __name__ == "__main__":
    run_tests()
