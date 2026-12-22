import os
import re
import json
import numpy as np
from datetime import datetime, timezone

from utils.baseline_manager import BaselineManager
from utils.release_comparator import compare_baselines
from utils.correlation import calculate_correlation


FEATURE_MAP = {
    "token_rate": "token_rates",
    "request_rate": "request_rates",
    "error_pct": "error_rates",
    "cost_rate": "cost_rates",
    "latency_avg": "latency_avgs",
    "cpu_usage": "cpu_usage",
    "mem_rss_mb": "mem_rss_mb",
    "mem_pct": "mem_pct",
    "gc_pause": "gc_pause",
    "thread_count": "thread_count",
    "fd_count": "fd_count",
    "net_rx": "net_rx",
    "net_tx": "net_tx",
    "disk_read": "disk_read",
    "disk_write": "disk_write",
    "queue_depth": "queue_depth",
}


class ReleaseBaselineService:

    def __init__(self, base_dir, min_samples=60):

        self.base_dir = base_dir
        self.min_samples = min_samples

        self.manager = BaselineManager(base_dir)

    def validate_version(self, version):

        if (
            not version
            or version == "unknown"
            or not re.fullmatch(r"[A-Za-z0-9._-]+", version)
        ):
            raise ValueError("Invalid application version")

    def build_observations(self, history):

        lengths = [
            len(history[hist_key])
            for hist_key in FEATURE_MAP.values()
        ]
        if not lengths:
            return []
        sample_count = min(lengths)

        rows = []

        for i in range(sample_count):

            row = {}
            valid_row = True

            for feature, hist_key in FEATURE_MAP.items():
               value = float(history[hist_key][i])

               if not np.isfinite(value):
                   valid_row = False
                   break

               row[feature] = value
            if valid_row:
                rows.append(row)


        return rows

    def build_correlation_observations(self, history):
        """Build partial observations for pairwise correlation analysis."""

        lengths = [
            len(history[hist_key])
            for hist_key in FEATURE_MAP.values()
        ]

        if not lengths:
            return []

        sample_count = min(lengths)
        rows = []

        for i in range(sample_count):
            row = {}

            for feature, hist_key in FEATURE_MAP.items():
                try:
                    value = float(history[hist_key][i])
                except (TypeError, ValueError, IndexError):
                    continue

                if np.isfinite(value):
                    row[feature] = value

            if row:
                rows.append(row)

        return rows

    def create_or_load_baseline(self, version, history):

        self.validate_version(version)

        observations = self.build_observations(history)

        baseline_path = os.path.join(
            self.base_dir,
            f"{version}_baseline.json"
        )

        # Never overwrite an existing release baseline.
        if os.path.exists(baseline_path):

            baseline = self.manager.load_baseline(version)

            return {
                "status": "existing",
                "version": version,
                "sample_count": baseline["sample_count"],
                "baseline": baseline,
            }

        if len(observations) < self.min_samples:

            return {
                "status": "collecting",
                "version": version,
                "sample_count": len(observations),
                "required_samples": self.min_samples,
            }

        path = self.manager.save_baseline(
            version,
            observations,
            list(FEATURE_MAP.keys())
        )

        return {
            "status": "created",
            "version": version,
            "sample_count": len(observations),
            "path": path,
            "baseline": self.manager.load_baseline(version),
        }

    def compare_releases(self, previous_version, current_version):

        self.validate_version(previous_version)
        self.validate_version(current_version)

        old_baseline = self.manager.load_baseline(previous_version)
        new_baseline = self.manager.load_baseline(current_version)

        comparison = compare_baselines(
            old_baseline,
            new_baseline
        )

        result = {
            "previous_version": previous_version,
            "current_version": current_version,
            "comparison_time": datetime.now(timezone.utc).isoformat(),
            "metrics": comparison,
        }

        os.makedirs(self.base_dir, exist_ok=True)

        output_path = os.path.join(
            self.base_dir,
            f"{previous_version}_to_{current_version}_comparison.json"
        )

        temporary_path = output_path + ".tmp"

        with open(temporary_path, "w") as f:
            json.dump(result, f, indent=4)

        os.replace(temporary_path, output_path)

        return result

    def _state_path(self):
        return os.path.join(self.base_dir, "release_state.json")

    def _save_state(self, state):
        os.makedirs(self.base_dir, exist_ok=True)

        path = self._state_path()
        temporary_path = path + ".tmp"

        with open(temporary_path, "w") as f:
            json.dump(state, f, indent=4)

        os.replace(temporary_path, path)

    def _load_state(self):
        path = self._state_path()

        if not os.path.exists(path):
            return {
                "active_version": None,
                "previous_version": None,
                "comparison_pending": False
            }

        with open(path) as f:
            return json.load(f)

    def record_version(self, version):
        self.validate_version(version)

        state = self._load_state()
        active_version = state.get("active_version")

        if active_version is None:
            state["active_version"] = version

        elif active_version != version:
            state["previous_version"] = active_version
            state["active_version"] = version
            state["comparison_pending"] = True

        self._save_state(state)

        return state

    def compare_pending_release(self):
        state = self._load_state()

        if not state.get("comparison_pending"):
            return {"status": "no_pending_comparison"}

        previous_version = state.get("previous_version")
        current_version = state.get("active_version")

        if not previous_version or not current_version:
            return {"status": "invalid_transition"}

        old_path = os.path.join(
            self.base_dir,
            f"{previous_version}_baseline.json"
        )

        new_path = os.path.join(
            self.base_dir,
            f"{current_version}_baseline.json"
        )

        if not os.path.exists(old_path) or not os.path.exists(new_path):
            return {
                "status": "waiting_for_baselines",
                "previous_version": previous_version,
                "current_version": current_version
            }

        result = self.compare_releases(
            previous_version,
            current_version
        )

        state["comparison_pending"] = False
        state["comparison_file"] = (
            f"{previous_version}_to_{current_version}_comparison.json"
        )

        self._save_state(state)

        return {
            "status": "completed",
            "comparison": result
        }

    def analyze_correlations(self, observations):

        return calculate_correlation(observations)
