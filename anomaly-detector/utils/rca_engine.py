def generate_rca(
    anomaly,
    changed_metrics,
    correlations,
    release_context
):

    explanation = []

    if "latency_avg" in changed_metrics:
        explanation.append(
            "Application latency increased."
        )

    if "cpu_usage" in changed_metrics:
        explanation.append(
            "CPU utilization also increased."
        )

    if release_context.get("recent_release"):

        explanation.append(
            "The changes occurred after a software deployment."
        )

    return {

        "primary_anomaly": anomaly,

        "changed_metrics": changed_metrics,

        "correlations": correlations,

        "release_context": release_context,

        "evidence": explanation,

        "root_cause_hypothesis": (
            "The observed changes are associated "
            "with the recent release. Further "
            "investigation is required to establish "
            "the cause."
        )

    }
