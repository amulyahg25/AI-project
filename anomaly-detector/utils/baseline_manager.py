import os
import json
import numpy as np


class BaselineManager:

    def __init__(self, base_dir):

        self.base_dir = base_dir

    def save_baseline(
        self,
        version,
        observations,
        features,
        overwrite=False
    ):

        if not observations:
            raise ValueError(
                "Cannot create baseline without observations"
            )

        if not features:
            raise ValueError(
                "Feature list cannot be empty"
            )

        os.makedirs(
            self.base_dir,
            exist_ok=True
        )

        baseline = {
            "version": version,
            "features": features,
            "sample_count": len(observations),
            "metrics": {}
        }

        for feature in features:

            values = np.array(
                [
                    row[feature]
                    for row in observations
                ],
                dtype=float
            )

            if not np.isfinite(values).all():
                raise ValueError(
                    f"Invalid values found for {feature}"
                )

            if len(values) == 0:
                raise ValueError(
                    f"No observations for {feature}"
                )

            baseline["metrics"][feature] = {

                "mean": float(np.mean(values)),

                "std": float(np.std(values)),

                "min": float(np.min(values)),

                "max": float(np.max(values))

            }

        path = os.path.join(
            self.base_dir,
            f"{version}_baseline.json"
        )

        if os.path.exists(path) and not overwrite:
            raise FileExistsError(
                f"Baseline already exists for version {version}: {path}"
           )

        with open(path, "w") as f:

            json.dump(
                baseline,
                f,
                indent=4
            )

        return path

    def load_baseline(self, version):

        path = os.path.join(
            self.base_dir,
            f"{version}_baseline.json"
        )

        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Baseline not found: {path}"
            )

        with open(path) as f:
            return json.load(f)
