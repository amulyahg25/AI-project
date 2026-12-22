def compare_baselines(
    old_baseline,
    new_baseline
):

    results = []

    old_metrics = old_baseline["metrics"]

    new_metrics = new_baseline["metrics"]

    common_features = (
        set(old_metrics)
        & set(new_metrics)
    )

    for feature in sorted(common_features):

        old_mean = old_metrics[feature]["mean"]

        new_mean = new_metrics[feature]["mean"]

        change = new_mean - old_mean

        if abs(old_mean) > 1e-9:

            percentage = (
                change / abs(old_mean)
            ) * 100

        else:

            percentage = None

        results.append({

            "metric": feature,

            "old_baseline": old_mean,

            "new_baseline": new_mean,

            "absolute_change": change,

            "percentage_change": percentage

        })

    return results
