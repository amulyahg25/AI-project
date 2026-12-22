import os
import json
import time
import joblib
import threading
import logging
import hashlib
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests
from flask import Flask, jsonify
from prometheus_client import Counter, Gauge, generate_latest, CONTENT_TYPE_LATEST
from sklearn.ensemble import IsolationForest
from utils.release_baseline_service import ReleaseBaselineService, FEATURE_MAP
from collections import deque

# ============================================================
# CONFIG
# ============================================================

PROMETHEUS_URL = os.environ.get(
    "PROMETHEUS_URL",
    "http://prometheus-server.monitoring.svc.cluster.local"
)

CHECK_INTERVAL = int(
    os.environ.get("CHECK_INTERVAL", "30")
)

# LLM application configuration
LLM_APP_URL = os.environ.get(
    "LLM_APP_URL",
    "http://llm-app-service"
)

VERSION_CHECK_INTERVAL = int(
    os.environ.get("VERSION_CHECK_INTERVAL", "60")
)

CURRENT_APP_VERSION = "unknown"
LAST_VERSION_CHECK = 0
DEDUP_WINDOW_SECONDS  = int(os.environ.get("DEDUP_WINDOW_SECONDS", "120"))

# ============================================================
# FLASK + LOGGING
# ============================================================

app = Flask(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("anomaly-detector")

# ============================================================
# PROMETHEUS METRICS (self-telemetry)
# ============================================================

ANOMALIES_DETECTED  = Counter('aiops_anomalies_detected_total',  'Total anomalies detected',         ['anomaly_type', 'severity'])
ANOMALY_SCORE       = Gauge  ('aiops_anomaly_score',              'Current anomaly score',             ['metric_name'])
ISOLATION_FOREST_SCORE = Gauge(
    'aiops_isolation_forest_score',
    'Isolation Forest decision score; lower values are more anomalous'
)
DETECTOR_RUNS       = Counter('aiops_detector_runs_total',        'Total detection cycles run')

# LLM app metrics
TOKEN_RATE_G    = Gauge('aiops_token_rate_per_minute',   'Token rate/min')
REQUEST_RATE_G  = Gauge('aiops_request_rate_per_minute', 'Request rate/min')
ERROR_RATE_G    = Gauge('aiops_error_rate_percent',      'Error rate %')
COST_RATE_G     = Gauge('aiops_cost_rate_per_minute',    'Cost rate $/min')

# System metrics (our app's own resource usage)
CPU_USAGE_G     = Gauge('aiops_app_cpu_usage_percent',       'App CPU usage %')
MEM_RSS_G       = Gauge('aiops_app_memory_rss_mb',           'App RSS memory MB')
MEM_PCT_G       = Gauge('aiops_app_memory_percent',          'App memory usage %')
GC_PAUSE_G      = Gauge('aiops_app_gc_pause_seconds',        'GC pause time seconds')
THREAD_COUNT_G  = Gauge('aiops_app_thread_count',            'App thread count')
FD_COUNT_G      = Gauge('aiops_app_open_fds',                'Open file descriptors')
NET_RX_G        = Gauge('aiops_app_network_rx_bytes_per_sec','Network RX bytes/sec')
NET_TX_G        = Gauge('aiops_app_network_tx_bytes_per_sec','Network TX bytes/sec')
DISK_READ_G     = Gauge('aiops_app_disk_read_bytes_per_sec', 'Disk read bytes/sec')
DISK_WRITE_G    = Gauge('aiops_app_disk_write_bytes_per_sec','Disk write bytes/sec')
GOROUTINES_G    = Gauge('aiops_app_goroutines',              'Goroutine / worker count')
QUEUE_DEPTH_G   = Gauge('aiops_app_queue_depth',             'Request queue depth')

# ============================================================
# STATE
# ============================================================

recent_alerts: deque      = deque(maxlen=200)
_alert_dedup: dict        = {}
_last_metrics: dict       = {}
_baseline_model: IsolationForest | None = None
_baseline_trained_at: float = 0

# Persistent shared Isolation Forest model.
SHARED_MODEL_PATH = os.environ.get(
    "SHARED_MODEL_PATH",
    os.path.join(
        os.path.dirname(__file__),
        "models",
        "shared_isolation_forest.joblib"
    )
)

_baseline_stats: dict = {}
_baseline_version = "unknown"
BASELINE_MIN_SAMPLES = int(os.environ.get("BASELINE_MIN_SAMPLES", "60"))  # need 60 clean points (~30 min)


# All metric streams we track (LLM + system)
historical_data = {
    # LLM metrics
    "token_rates":      deque(maxlen=200),
    "request_rates":    deque(maxlen=200),
    "error_rates":      deque(maxlen=200),
    "cost_rates":       deque(maxlen=200),
    "latency_avgs":     deque(maxlen=200),
    # System / infrastructure
    "cpu_usage":        deque(maxlen=200),
    "mem_rss_mb":       deque(maxlen=200),
    "mem_pct":          deque(maxlen=200),
    "gc_pause":         deque(maxlen=200),
    "thread_count":     deque(maxlen=200),
    "fd_count":         deque(maxlen=200),
    "net_rx":           deque(maxlen=200),
    "net_tx":           deque(maxlen=200),
    "disk_read":        deque(maxlen=200),
    "disk_write":       deque(maxlen=200),
    "queue_depth":      deque(maxlen=200),
}

# ============================================================
# RELEASE-SPECIFIC HISTORICAL DATA
# ============================================================

release_historical_data = {}

release_models = {}

release_model_trained_at = {}

previous_app_version = None

RELEASE_BASELINE_DIR = os.environ.get(
    "RELEASE_BASELINE_DIR",
    os.path.join(os.path.dirname(__file__), "baselines")
)

# Release-specific baseline management
release_baseline_service = ReleaseBaselineService(
    base_dir=RELEASE_BASELINE_DIR,
    min_samples=BASELINE_MIN_SAMPLES
)

# Latest historical correlation analysis for the active release.
LATEST_RELEASE_CORRELATIONS = {
    "version": "unknown",
    "status": "insufficient_data",
    "sample_count": 0,
    "correlations": [],
    "updated_at": None
}

# ============================================================
# RELEASE-SPECIFIC HISTORY INITIALIZATION
# ============================================================

def get_release_history(version):

    if version not in release_historical_data:

        release_historical_data[version] = {
            key: deque(maxlen=200)
            for key in historical_data.keys()
        }

        logger.info(
            f"Initialized separate historical data "
            f"for application version: {version}"
        )

    return release_historical_data[version]

# ============================================================
# CORRELATION MAP
# (describes which system metric is affected by which LLM metric)
# Used by RCA to find cross-metric root causes.
# ============================================================

CORRELATION_RULES = [
    # (trigger_metric_pattern, correlated_system_metric, explanation)
    ("token",    "cpu_usage",    "High token throughput drives CPU-intensive tokenisation and inference"),
    ("token",    "mem_rss_mb",   "Large token batches require proportionally more heap memory"),
    ("token",    "net_tx",       "Bigger completions mean more bytes sent over the wire"),
    ("request",  "cpu_usage",    "High request rate increases per-request CPU overhead (auth, routing, serialisation)"),
    ("request",  "thread_count", "Thread-per-request models spawn new threads under traffic spikes"),
    ("request",  "queue_depth",  "Queue builds up when arrival rate exceeds processing capacity"),
    ("request",  "fd_count",     "Each HTTP connection consumes a file descriptor"),
    ("error",    "gc_pause",     "Error handling paths often allocate extra objects, triggering GC"),
    ("latency",  "cpu_usage",    "High CPU can cause slow response processing and inflate latency"),
    ("latency",  "gc_pause",     "Long GC pauses add directly to response latency (stop-the-world)"),
    ("latency",  "queue_depth",  "Deep request queues increase wait time before processing begins"),
    ("cost",     "net_tx",       "Expensive high-token responses transfer more data out"),
]

# ============================================================
# HELPERS
# ============================================================

def safe_float(v, default=0.0) -> float:
    try:
        f = float(v)
        return default if (np.isnan(f) or np.isinf(f)) else f
    except (TypeError, ValueError):
        return default

def _fingerprint(atype: str, metric: str) -> str:
    return hashlib.md5(f"{atype}:{metric}".encode()).hexdigest()[:12]

def _is_duplicate(fp: str) -> bool:
    now = time.time()
    if now - _alert_dedup.get(fp, 0) < DEDUP_WINDOW_SECONDS:
        return True
    _alert_dedup[fp] = now
    return False

# ============================================================
# PROMETHEUS QUERIES
# ============================================================

def query_prometheus(query):
    try:
        r = requests.get(f"{PROMETHEUS_URL}/api/v1/query", params={"query": query}, timeout=10)
        data = r.json()
        if data["status"] == "success" and data["data"]["result"]:
            return data["data"]["result"]
    except Exception as e:
        logger.error(f"Prometheus query failed: {e}")
    return []

def get_metric_value(query, default=None):
    result = query_prometheus(query)
    if result:
        try:
            return safe_float(result[0]["value"][1], default)
        except (IndexError, KeyError, TypeError):
            pass
    return default

def get_latency_safe():
    job = 'job="kubernetes-service-endpoints",namespace="aiops",service="llm-app-service"'
    count = get_metric_value(
        f"sum(rate(llm_request_duration_seconds_count{{{job}}}[5m]))"
    )
    if count is None or count <=0:
        return None
    total = get_metric_value(
        f"sum(rate(llm_request_duration_seconds_sum{{{job}}}[5m]))"
    )
    if total is None:
       return None
    return safe_float(total / count, default=None)


# ============================================================
# COLLECT ALL METRICS
# ============================================================

# ============================================================
# APPLICATION VERSION DETECTION
# ============================================================

def get_application_version():

    global CURRENT_APP_VERSION
    global LAST_VERSION_CHECK

    now = time.time()

    if (
        CURRENT_APP_VERSION != "unknown"
        and now - LAST_VERSION_CHECK < VERSION_CHECK_INTERVAL
    ):
        return CURRENT_APP_VERSION

    try:

        response = requests.get(
            f"{LLM_APP_URL}/version",
            timeout=5
        )

        response.raise_for_status()

        data = response.json()

        version = data.get("version")

        if not version:
            raise ValueError(
                "Version missing from application response"
            )

        # Persist the detected application version before updating
        # the in-memory version cache.
        release_baseline_service.validate_version(version)
        release_baseline_service.record_version(version)

        previous_version = CURRENT_APP_VERSION

        CURRENT_APP_VERSION = version
        LAST_VERSION_CHECK = now

        if previous_version != version:

            logger.info(
                f"Application version detected: "
                f"{previous_version} -> {version}"
            )

        return CURRENT_APP_VERSION

    except Exception as e:

        logger.error(
            f"Application version detection failed: {e}"
        )

        return CURRENT_APP_VERSION

def collect_metrics() -> dict:
    """Collect LLM and application metrics from Prometheus."""

    job = 'job="kubernetes-service-endpoints",namespace="aiops",service="llm-app-service"'
    window = "[5m]"

    # LLM metrics
    token_rate = get_metric_value(
        f"sum(rate(llm_total_tokens_sum{{{job}}}{window})) * 60"
    )
    request_rate = get_metric_value(
        f"sum(rate(llm_requests_total{{{job}}}{window})) * 60"
    )
    total_rate = get_metric_value(
        f"sum(rate(llm_requests_total{{{job}}}{window}))"
    )
    error_raw = get_metric_value(
        f'sum(rate(llm_requests_total{{{job},status="error"}}{window}))'
    )
    error_pct = (
        error_raw / total_rate * 100
        if error_raw is not None
        and total_rate  is not None
        and total_rate > 0
        else None
   )
    cost_rate = get_metric_value(
        f"sum(rate(llm_estimated_cost_dollars_total{{{job}}}{window})) * 60"
    )
    latency_avg = get_latency_safe()

    # Python application process metrics
    cpu_usage = get_metric_value(
        f"sum(rate(process_cpu_seconds_total{{{job}}}{window})) * 100"
    )
    mem_rss_mb = get_metric_value(
        f"sum(process_resident_memory_bytes{{{job}}}) / 1024 / 1024"
    )
    mem_pct = get_metric_value(
    f"100 * sum(process_resident_memory_bytes{{{job}}})"
    " / scalar(sum(machine_memory_bytes))"
    )
    thread_count = 0.0
    fd_count = get_metric_value(
        f"sum(process_open_fds{{{job}}})"
    )

    # Go-specific GC metrics are not expected from this Python application.
    gc_pause = 0.0

    # Container resource metrics
    container = 'namespace="aiops",pod=~"llm-app.*"'
    net_rx = get_metric_value(
        f"sum(rate(container_network_receive_bytes_total{{{container}}}{window}))"
    )
    net_tx = get_metric_value(
        f"sum(rate(container_network_transmit_bytes_total{{{container}}}{window}))"
    )
    disk_read = get_metric_value(
        f"sum(rate(container_fs_reads_bytes_total{{{container}}}{window}))"
    )
    disk_write = get_metric_value(
        f"sum(rate(container_fs_writes_bytes_total{{{container}}}{window}))"
    )
    queue_depth = get_metric_value(
        f"sum(llm_request_queue_depth{{{job}}})"
    )

    return dict(
        token_rate=token_rate,
        request_rate=request_rate,
        error_pct=error_pct,
        cost_rate=cost_rate,
        latency_avg=latency_avg,
        cpu_usage=cpu_usage,
        mem_rss_mb=mem_rss_mb,
        mem_pct=mem_pct,
        gc_pause=gc_pause,
        thread_count=thread_count,
        fd_count=fd_count,
        net_rx=net_rx,
        net_tx=net_tx,
        disk_read=disk_read,
        disk_write=disk_write,
        queue_depth=queue_depth,
    )


# ============================================================
# DETECTION
# ============================================================

def detect_statistical(data_points, metric_name, threshold=2.5):
    if len(data_points) < 10:
        return None
    values = np.asarray(data_points, dtype=float)
    current = values[-1]

    if not np.isfinite(current):
        return None
    hist = values[:-1]
    hist = hist[np.isfinite(hist)]

    if len(hist) < 9:
       return None
    mean = np.mean(hist)
    std = np.std(hist)

    std_floor = max(
        1e-12,
        abs(float(mean)) * 1e-6
    )

    if (
       not np.isfinite(mean)
       or not np.isfinite(std)
       or std <= std_floor
    ):
       return None
    z = (current - mean) / std
    if abs(z) <= threshold:
        return None
    direction = "above" if z > 0 else "below"
    return {
        "type": "statistical", "metric": metric_name,
        "severity": "critical" if abs(z) > 4 else "warning",
        "current_value": round(float(current), 4), "mean": round(float(mean), 4),
        "std": round(float(std), 4), "z_score": round(float(z), 2), "direction": direction,
        "message": (
            f"{metric_name} is {abs(z):.1f}σ {direction} normal "
            f"(current={current:.3f}, baseline={mean:.3f}±{std:.3f})"
         )
     }


def _train_baseline(df: pd.DataFrame, app_version: str):
    """
    Train the one shared Isolation Forest using the initial release
    baseline, then persist the model and its reference statistics.
    """
    global _baseline_model
    global _baseline_trained_at
    global _baseline_stats
    global _baseline_version

    try:
        if len(df) < 10:
            logger.warning("Insufficient samples to train shared model.")
            return False

        model = IsolationForest(
            contamination=0.02,
            random_state=42,
            n_estimators=200
        )

        model.fit(df)

        baseline_stats = {
            "mean": {
                col: float(df[col].mean())
                for col in df.columns
            },
            "std": {
                col: float(df[col].std())
                for col in df.columns
            }
        }

        trained_at = time.time()

        artifact = {
            "model": model,
            "features": list(df.columns),
            "baseline_stats": baseline_stats,
            "training_version": app_version,
            "trained_at": trained_at,
            "sample_count": len(df)
        }

        model_dir = os.path.dirname(SHARED_MODEL_PATH)
        os.makedirs(model_dir, exist_ok=True)

        temporary_path = SHARED_MODEL_PATH + ".tmp"

        joblib.dump(artifact, temporary_path)
        os.replace(temporary_path, SHARED_MODEL_PATH)

        # Update in-memory state only after successful persistence.
        _baseline_model = model
        _baseline_trained_at = trained_at
        _baseline_stats = baseline_stats
        _baseline_version = app_version

        logger.info(
            f"Shared Isolation Forest trained using "
            f"{len(df)} samples from {app_version}."
        )

        logger.info(
            f"Shared model saved to {SHARED_MODEL_PATH}"
        )

        return True

    except Exception:
        logger.exception("Failed to train or save shared Isolation Forest.")
        return False


def load_shared_model():
    """
    Load the existing shared Isolation Forest and its original
    baseline statistics when the detector starts.
    """
    global _baseline_model
    global _baseline_trained_at
    global _baseline_stats
    global _baseline_version

    if not os.path.exists(SHARED_MODEL_PATH):
        logger.info(
            "No saved shared Isolation Forest found. "
            "The initial release will establish the baseline."
        )
        return False

    try:
        artifact = joblib.load(SHARED_MODEL_PATH)

        expected_features = list(historical_data.keys())

        if artifact.get("features") != expected_features:
            raise ValueError(
                "Saved model feature schema does not match "
                "the current detector feature schema."
            )

        required_stats = artifact.get("baseline_stats", {})

        if (
            set(required_stats.get("mean", {})) != set(expected_features)
            or set(required_stats.get("std", {})) != set(expected_features)
        ):
            raise ValueError("Saved model baseline statistics are incomplete.")

        _baseline_model = artifact["model"]
        _baseline_stats = required_stats
        _baseline_version = artifact.get("training_version", "unknown")
        _baseline_trained_at = float(artifact.get("trained_at", 0))

        logger.info(
            f"Loaded shared Isolation Forest trained on "
            f"{_baseline_version}."
        )

        logger.info(
            f"Shared model contains "
            f"{artifact.get('sample_count', 'unknown')} training samples."
        )

        return True

    except Exception:
        logger.exception("Failed to load shared Isolation Forest.")
        return False


def detect_ml_anomalies(app_version: str):
    """
    Use one shared Isolation Forest to score observations from
    every application release.
    """

    if not app_version or app_version == "unknown":
        logger.warning(
            "Skipping ML detection because application version is unknown."
        )
        return []

    release_history = release_historical_data.get(app_version)

    if release_history is None:
        logger.warning(
            f"No historical data found for release {app_version}."
        )
        return []

    col_order = list(historical_data.keys())

    lengths = [len(release_history[k]) for k in col_order]

    if not lengths or min(lengths) == 0:
        return []

    sample_count = min(lengths)

    # Only the initial release needs enough samples to train the model.
    # Later releases can be scored as soon as observations arrive.
    if _baseline_model is None and sample_count < BASELINE_MIN_SAMPLES:
        logger.debug(
            f"Waiting for initial shared baseline: "
            f"{sample_count}/{BASELINE_MIN_SAMPLES} samples."
        )
        return []

    raw = np.column_stack([
        list(release_history[k])[-sample_count:]
        for k in col_order
    ])

    # Handle NaN and infinite values.
    # Skip ML detection if the latest observation is incomplete.
    if not np.isfinite(raw[-1]).all():
        logger.debug(
            "Skipping ML detection for %s: latest observation "
            "contains missing metrics.",
            app_version
        )
        return []

    # Keep only complete historical observations.
    complete_rows = np.isfinite(raw).all(axis=1)
    raw = raw[complete_rows]

    df = pd.DataFrame(raw, columns=col_order)

    # Require sufficient complete observations before initial training.
    if _baseline_model is None and len(df) < BASELINE_MIN_SAMPLES:
        logger.debug(
            "Waiting for complete ML baseline: %d/%d observations.",
            len(df),
            BASELINE_MIN_SAMPLES
        )
        return []
    # Train only once, using the first release's initial baseline.
    if _baseline_model is None:

        baseline_df = df.iloc[:-5]

        if len(baseline_df) < 10:
            return []

        trained = _train_baseline(
            baseline_df,
            app_version
        )

        if not trained:
            return []

    # Never retrain automatically on subsequent release observations.
    if _baseline_model is None:
        return []

    if _baseline_stats.get("mean") is None:
        logger.error("Shared baseline statistics are unavailable.")
        return []

    new_point = df.iloc[[-1]]

    logger.warning(
    "ISOLATION FOREST INPUT: %s",
    new_point.to_dict(orient="records")
    )
    score = float(
        _baseline_model.score_samples(new_point)[0]
    )
    logger.warning(
    "ISOLATION FOREST RAW SCORE: %.12f",
    score
    )
    is_anomaly = (
        _baseline_model.predict(new_point)[0] == -1
    )

    ISOLATION_FOREST_SCORE.set(score)

    if not is_anomaly:
        return []

    # Always explain anomalies using the original shared baseline.
    row = df.iloc[-1]

    means = _baseline_stats["mean"]
    stds = _baseline_stats["std"]

    abnormal = {}

    for col in col_order:

        baseline_mean = float(means[col])
        baseline_std = float(stds[col])

        # Ignore zero or near-zero baseline variation.
        std_floor = max(
            1e-12,
            abs(baseline_mean) * 1e-6
        )

        if (
            not np.isfinite(baseline_mean)
            or not np.isfinite(baseline_std)
            or baseline_std <= std_floor
        ):
            logger.debug(
                "Skipping Z-score for %s: "
                "baseline std %.3e is zero or near-zero "
                "(minimum required %.3e).",
                col,
                baseline_std,
                std_floor
            )
            continue

        z = (
            float(row[col]) - baseline_mean
        ) / baseline_std

        if not np.isfinite(z):
            continue

        if abs(z) > 1.5:
            abnormal[col] = {
                "current": round(float(row[col]), 4),
                "baseline": round(float(baseline_mean), 4),
                "z_score": round(float(z), 2),
                "direction": "above" if z > 0 else "below"
            }

    primary = (
        max(
            abnormal,
            key=lambda k: abs(abnormal[k]["z_score"])
        )
        if abnormal
        else "unknown"
    )

    correlations = _find_correlations(abnormal)

    logger.warning(
        f"Shared-model anomaly detected for {app_version}: "
        f"primary_metric={primary}, score={score:.4f}"
    )

    return [{
        "type": "ml_isolation_forest",
        "severity": "critical" if score < -0.3 else "warning",
        "anomaly_score": round(score, 4),
        "primary_metric": primary,
        "abnormal_metrics": abnormal,
        "correlations_found": correlations,
        "message": _ml_message(primary, abnormal, score)
    }]


def _find_correlations(abnormal: dict) -> list:
    """Check if abnormal LLM metrics have corresponding system metric anomalies."""
    found = []
    for rule_trigger, rule_system, explanation in CORRELATION_RULES:
        # Is the trigger metric abnormal?
        trigger_hit = any(rule_trigger in k for k in abnormal)
        # Is the system metric also abnormal?
        system_hit  = any(rule_system in k for k in abnormal)
        if trigger_hit and system_hit:
            trigger_key = next((k for k in abnormal if rule_trigger in k), "?")
            system_key  = next((k for k in abnormal if rule_system  in k), "?")
            found.append({
                "cause":       trigger_key,
                "effect":      system_key,
                "explanation": explanation,
                "cause_z":     abnormal[trigger_key]["z_score"],
                "effect_z":    abnormal[system_key]["z_score"],
            })
    return found


def _ml_message(primary, abnormal, score):
    if not abnormal:
        return f"ML anomaly (score={score:.3f}) — no dominant metric"
    parts = [
        f"{m}={i['current']:.3f} ({i['direction']} {i['baseline']:.3f}, z={i['z_score']:+.1f})"
        for m, i in sorted(abnormal.items(), key=lambda x: -abs(x[1]["z_score"]))
    ]
    return f"ML anomaly score={score:.3f}. Primary={primary}. Deviating: {' | '.join(parts)}"

# ============================================================
# ROOT CAUSE ANALYSIS
# ============================================================

def build_context(anomaly_info: dict) -> dict:
    top_users = query_prometheus('topk(5, sum by (user_id) (rate(llm_requests_per_user_total[2m])))')
    model_usage = query_prometheus('sum by (model) (rate(llm_requests_total[2m]))')
    error_breakdown = query_prometheus('topk(5, sum by (error_code) (rate(llm_requests_total{status="error"}[2m])))')

    users  = [{"user": r["metric"].get("user_id","?"), "rate": safe_float(r["value"][1])} for r in (top_users or [])]
    models = {r["metric"].get("model","?"): safe_float(r["value"][1]) for r in (model_usage or [])}
    errors = {r["metric"].get("error_code","?"): safe_float(r["value"][1]) for r in (error_breakdown or [])}

    snap = _last_metrics
    ctx = {
        "top_users":              users,
        "model_usage":            models,
        "error_breakdown":        errors,
        "current_token_rate":     snap.get("token_rate",   0.0),
        "current_request_rate":   snap.get("request_rate", 0.0),
        "current_error_rate":     snap.get("error_pct",    0.0),
        "current_avg_latency":    snap.get("latency_avg",  0.0),
        "current_cost_rate":      snap.get("cost_rate",    0.0),
        # system
        "current_cpu_pct":        snap.get("cpu_usage",    0.0),
        "current_mem_rss_mb":     snap.get("mem_rss_mb",   0.0),
        "current_mem_pct":        snap.get("mem_pct",      0.0),
        "current_gc_pause_s":     snap.get("gc_pause",     0.0),
        "current_thread_count":   snap.get("thread_count", 0),
        "current_fd_count":       snap.get("fd_count",     0),
        "current_net_tx_bps":     snap.get("net_tx",       0.0),
        "current_queue_depth":    snap.get("queue_depth",  0),
    }

    metric = (anomaly_info.get("metric","") or anomaly_info.get("primary_metric","")).lower()
    correlations = anomaly_info.get("correlations_found", [])

    historical_evidence = _build_historical_correlation_evidence(
        anomaly_info
    )

    rca, rec = _rca_for_metric(
        metric, anomaly_info, ctx, correlations
    )

    rca += _format_historical_correlation_evidence(
        historical_evidence
    )

    return {
        "timestamp":             datetime.utcnow().isoformat() + "Z",
        "anomaly":               anomaly_info,
        "context":               ctx,
        "root_cause_hypothesis": rca,
        "recommendation":        rec,
        "correlation_chain":     _format_correlation_chain(correlations),
        "historical_correlation": historical_evidence,
    }


def _format_correlation_chain(correlations: list) -> str:
    if not correlations:
        return ""
    lines = []
    for c in correlations:
        lines.append(
            f"  {c['cause']} (z={c['cause_z']:+.1f}) → {c['effect']} (z={c['effect_z']:+.1f}): "
            f"{c['explanation']}"
        )
    return "Observed simultaneous metric deviations:\n" + "\n".join(lines)



def _build_historical_correlation_evidence(anomaly_info: dict) -> dict:
    """
    Connect historical Spearman relationships with current metric deviations.
    Correlation indicates association, not causation.
    """
    result = {
        "version": LATEST_RELEASE_CORRELATIONS.get("version", "unknown"),
        "status": "insufficient_data",
        "sample_count": LATEST_RELEASE_CORRELATIONS.get("sample_count", 0),
        "relationships": []
    }

    version = result["version"]

    if version == "unknown":
        return result

    if LATEST_RELEASE_CORRELATIONS.get("status") != "success":
        return result

    release_correlations = LATEST_RELEASE_CORRELATIONS.get(
        "correlations", []
    )

    if not release_correlations:
        result["status"] = "no_strong_relationships"
        return result

    history = release_historical_data.get(version)

    if not history:
        result["status"] = "history_unavailable"
        return result

    feature_to_history = FEATURE_MAP

    # Convert statistical detector names to historical feature names.
    metric_map = {
        "token_rate_per_min": "token_rate",
        "request_rate_per_min": "request_rate",
        "error_rate_percent": "error_pct",
        "cost_rate_per_min": "cost_rate",
        "avg_latency_seconds": "latency_avg",
        "cpu_usage_percent": "cpu_usage",
        "memory_rss_mb": "mem_rss_mb",
        "memory_percent": "mem_pct",
        "gc_pause_seconds": "gc_pause",
        "net_tx_bps": "net_tx"
    }

    primary = (
        anomaly_info.get("metric")
        or anomaly_info.get("primary_metric")
        or ""
    ).lower()

    primary_features = set()

    if primary in metric_map:
        primary_features.add(metric_map[primary])

    elif primary in feature_to_history:
        primary_features.add(primary)

    elif primary in feature_to_history.values():
        primary_features.add(
            next(
                feature for feature, hist_key in feature_to_history.items()
                if hist_key == primary
            )
        )

    # For an Isolation Forest alert, include all abnormal features.
    abnormal_metrics = anomaly_info.get("abnormal_metrics", {})

    for hist_key in abnormal_metrics:
        for feature, mapped_history in feature_to_history.items():
            if hist_key == mapped_history:
                primary_features.add(feature)

    if not primary_features:
        result["status"] = "primary_metric_unidentified"
        return result

    relevant_pairs = []

    for pair in release_correlations:
        feature_a = pair["metric_a"]
        feature_b = pair["metric_b"]

        if feature_a in primary_features:
            related_feature = feature_b
        elif feature_b in primary_features:
            related_feature = feature_a
        else:
            continue

        hist_key = feature_to_history.get(related_feature)

        if not hist_key or hist_key not in history:
            continue

        values = list(history[hist_key])

        relationship = {
            "metric": related_feature,
            "correlation": pair["correlation"],
            "relationship": pair["relationship"],
            "current_status": "insufficient_history",
            "current_value": values[-1] if values else None,
            "baseline_mean": None,
            "z_score": None
        }

        if len(values) >= 11:
            previous_values = values[:-1]
            current_value = float(values[-1])

            mean = float(np.mean(previous_values))
            std = float(np.std(previous_values))

            relationship["baseline_mean"] = round(mean, 4)

            if std > 0:
                z_score = (current_value - mean) / std

                relationship["z_score"] = round(float(z_score), 2)

                if z_score >= 2.5:
                    relationship["current_status"] = "elevated"
                elif z_score <= -2.5:
                    relationship["current_status"] = "below_baseline"
                else:
                    relationship["current_status"] = "within_recent_range"
            else:
                relationship["current_status"] = (
                    "within_recent_range"
                    if current_value == mean
                    else "deviation_from_constant_history"
                )

        relationship["current_value"] = (
            round(float(relationship["current_value"]), 4)
            if relationship["current_value"] is not None
            else None
        )

        relevant_pairs.append(relationship)

    result["relationships"] = relevant_pairs
    result["status"] = "success" if relevant_pairs else "no_related_relationships"

    return result


def _format_historical_correlation_evidence(evidence: dict) -> str:
    relationships = evidence.get("relationships", [])

    if not relationships:
        return ""

    lines = [
        "\n\nHistorical correlation evidence "
        f"for release {evidence['version']}:"
    ]

    for item in relationships:
        lines.append(
            f"- {item['metric']}: Spearman correlation "
            f"{item['correlation']:+.3f}; "
            f"current status: {item['current_status']}; "
            f"current value: {item['current_value']}; "
            f"z-score: {item['z_score']}."
        )

    elevated = [
        item["metric"]
        for item in relationships
        if item["current_status"] == "elevated"
    ]

    if elevated:
        lines.append(
            "These currently elevated metrics may be contributing "
            "to the detected anomaly. Correlation does not establish causation."
        )
    else:
        lines.append(
            "No historically related metric is currently confirmed as elevated."
        )

    return "\n".join(lines)


def _rca_for_metric(metric: str, anomaly: dict, ctx: dict, correlations: list):
    users       = ctx["top_users"]
    models      = ctx["model_usage"]
    errors      = ctx["error_breakdown"]
    top_user    = users[0]["user"] if users else None
    top_rate    = users[0]["rate"] if users else 0.0
    error_pct   = ctx["current_error_rate"]
    cpu_pct     = ctx["current_cpu_pct"]
    mem_mb      = ctx["current_mem_rss_mb"]
    gc_pause    = ctx["current_gc_pause_s"]
    threads     = ctx["current_thread_count"]
    queue       = ctx["current_queue_depth"]

    corr_str = ""
    if correlations:
        corr_str = (
            "\n\nSystem-level confirmation: "
            + "; ".join(f"{c['cause']}→{c['effect']}" for c in correlations)
        )

    # ---------- CPU HIGH ----------
    if "cpu" in metric:
        pct = _pct_above(anomaly, "cpu_usage")
        rca = (
            f"App CPU usage is {_format_baseline_deviation(pct)} (currently {cpu_pct:.1f}%). "
            f"The most common causes in LLM serving: (1) tokenisation CPU for large batches, "
            f"(2) request rate spike forcing concurrent processing, "
            f"(3) JSON serialisation of huge response payloads."
        )
        # enrich with correlated LLM signal
        if any("token" in c["cause"] for c in correlations):
            rca += " Token rate also shows a correlated increase, consistent with additional CPU demand."
        if any("request" in c["cause"] for c in correlations):
            rca += f" Correlated request_rate spike points to cause #2."
        rec = (
            "1. Profile CPU — identify whether tokeniser, HTTP handler, or serialiser dominates.\n"
            "2. Enable response streaming to distribute CPU load over time.\n"
            "3. Add horizontal pod autoscaling (HPA) with CPU target 70%.\n"
            "4. If token spike is the driver, enforce per-user max_tokens.\n"
            f"5. Current request rate: {ctx['current_request_rate']:.1f}/min — "
            f"{'scale NOW' if ctx['current_request_rate'] > 1000 else 'monitor closely'}."
        )

    # ---------- MEMORY HIGH ----------
    elif "mem" in metric:
        pct = _pct_above(anomaly, "mem_rss_mb")
        rca = (
            f"App RSS memory is {_format_baseline_deviation(pct)} ({mem_mb:.0f} MB currently). "
            f"Memory pressure in LLM apps is typically caused by: "
            f"(1) buffering large completions before sending, "
            f"(2) prompt/completion caching growing unbounded, "
            f"(3) a memory leak accumulating over time (gradual upward drift)."
        )
        if any("token" in c["cause"] for c in correlations):
            rca += " The correlated token spike suggests large buffered completions are filling the heap."
        rec = (
            "1. Check if memory is growing monotonically (leak) or spiked with traffic.\n"
            "2. Audit in-memory caches — cap with LRU and a max-size.\n"
            "3. Switch to streaming responses to avoid buffering full completions.\n"
            f"4. If memory % is {ctx['current_mem_pct']:.1f}% of node — consider OOM risk.\n"
            "5. Set container memory limit + request correctly so k8s scheduler places pod on right node."
        )

    # ---------- GC PAUSE HIGH ----------
    elif "gc" in metric:
        pct = _pct_above(anomaly, "gc_pause")
        rca = (
            f"GC pause time is {_format_baseline_deviation(pct)} ({gc_pause*1000:.1f}ms). "
            f"Long GC pauses directly add to p99 latency because the JVM/runtime "
            f"stops all threads. Common triggers: rapid object allocation in error "
            f"paths, unbounded cache growth, or large prompt strings being copied repeatedly."
        )
        if any("latency" in c["effect"] for c in correlations):
            rca += " GC pause and latency show a simultaneous deviation, which may indicate a relationship."
        rec = (
            "1. Add GC tuning flags (e.g. G1GC, lower GC target pause).\n"
            "2. Profile allocation hotspots — likely in request/response serialisation.\n"
            "3. Pre-allocate buffers for known response size classes.\n"
            "4. If error_rate is elevated, error-path allocations may be triggering GC.\n"
            "5. Monitor heap occupancy — if consistently >80%, add memory or reduce object retention."
        )

    # ---------- THREAD COUNT HIGH ----------
    elif "thread" in metric:
        pct = _pct_above(anomaly, "thread_count")
        rca = (
            f"Thread count is {_format_baseline_deviation(pct)} ({threads:.0f} threads). "
            f"Thread explosion usually means: (1) thread-per-request model under a traffic spike, "
            f"(2) a thread leak where request threads are not returned to the pool on timeout, "
            f"(3) a stuck downstream call (e.g. LLM API timeout) holding threads open."
        )
        if any("request" in c["cause"] for c in correlations):
            rca += " Request rate also shows a simultaneous increase, consistent with traffic-driven load."
        rec = (
            "1. Switch to async/non-blocking I/O — threads should wait on events, not be blocked.\n"
            "2. Set a hard thread pool cap and a request queue with back-pressure.\n"
            "3. Add client-side timeouts to the LLM API call (e.g. 30s) so threads are released.\n"
            "4. Alert if thread count exceeds 80% of pool limit."
        )

    # ---------- QUEUE DEPTH HIGH ----------
    elif "queue" in metric:
        pct = _pct_above(anomaly, "queue_depth")
        rca = (
            f"Request queue depth is {_format_baseline_deviation(pct)} ({queue:.0f} items). "
            f"Queue buildup means arrival rate > processing capacity. "
            f"Downstream effect: users experience high latency even when no error is returned."
        )
        rec = (
            "1. Scale up worker replicas immediately.\n"
            "2. Return 503 (service busy) instead of queuing indefinitely — fail fast.\n"
            "3. Implement priority queuing to protect premium users.\n"
            "4. Add queue-depth based HPA trigger in addition to CPU.\n"
            f"5. Current latency: {ctx['current_avg_latency']:.2f}s — "
            f"{'CRITICAL: already degraded' if ctx['current_avg_latency'] > 5 else 'not yet user-visible'}."
        )

    # ---------- FILE DESCRIPTORS HIGH ----------
    elif "fd" in metric:
        pct = _pct_above(anomaly, "fd_count")
        rca = (
            f"Open file descriptors are {_format_baseline_deviation(pct)}. "
            f"Each HTTP keep-alive connection, log file, and socket holds an FD. "
            f"Under a request spike the app opens many connections to the LLM API. "
            f"If FDs approach the OS limit (ulimit -n), new connections fail with EMFILE."
        )
        rec = (
            "1. Check `ulimit -n` and raise if needed (production: 65536+).\n"
            "2. Audit connection pool settings — ensure idle connections are closed.\n"
            "3. Use HTTP/2 multiplexing to the LLM API to reduce per-request sockets.\n"
            "4. Add prometheus alert at 80% of FD limit."
        )

    # ---------- NETWORK TX HIGH ----------

    elif "net_tx" in metric:
        pct = _pct_above(anomaly, "net_tx")
        rca = (
            f"Network egress is {_format_baseline_deviation(pct)} "
            f"({ctx['current_net_tx_bps']/1024:.1f} KB/s). "
            f"Network transmission can vary with response size, request volume, "
            f"streaming behaviour, and client activity."
        )

        if any("token" in c["cause"] for c in correlations):
            rca += (
                " Token rate has a correlated relationship with network egress; "
                "this indicates association, not proof of causation."
            )

        rec = (
            "1. Enable gzip/brotli compression on API responses.\n"
            "2. Enforce max_tokens to cap completion length.\n"
            "3. If streaming, ensure chunks flush promptly to avoid burst TX at end.\n"
            "4. Check for clients that poll repeatedly instead of using streaming."
        )
    # ---------- TOKEN SPIKE ----------
    elif "token" in metric:
        z   = anomaly.get("z_score") or anomaly.get("abnormal_metrics",{}).get("token_rates",{}).get("z_score",0)
        pct = _pct_above(anomaly, "token_rates")
        system_effects = [f"{c['cause']} -> {c['effect']}" for c in correlations]

        rca = (
            f"Token rate is {_format_baseline_deviation(pct)} (z={z:+.1f}). "
        )
        if top_user and top_rate > 0:
            share = top_rate / ctx["current_request_rate"] * 100 if ctx["current_request_rate"] > 0 else 0
            rca += (
                f"User '{top_user}' generates {share:.0f}% of current traffic. "
                f"Likely causes: very long prompts, many few-shot examples, or a retry loop."
            )
        else:
            rca += "No single dominant user — broad traffic or batch job increase."

        if system_effects:
            rca += (
                "\nObserved correlated relationships: "
                + "; ".join(system_effects)
                + ". These relationships indicate association, not confirmed causation."
            )
        else:
            rca += "\nNo correlated system-level effects were identified."
        rec = (
            f"1. Apply per-user token budget (e.g. 100K tokens/min).\n"
            f"2. Set max_tokens on every request.\n"
            f"3. Cache frequent prompts — avoid re-sending identical large prompts.\n"
            f"4. Review system prompts for bloat.\n"
        )
        if top_user:
            rec += f"5. Investigate requests from '{top_user}' first."

    # ---------- COST SPIKE ----------
    elif "cost" in metric:
        pct = _pct_above(anomaly, "cost_rates")
        expensive = {m: r for m, r in models.items() if any(kw in m.lower() for kw in ["gpt-4","opus","ultra"])}
        rca = f"Cost rate is {_format_baseline_deviation(pct)}. "
        if expensive:
            rca += f"Expensive models active: {list(expensive.keys())}. These cost 20-100x standard models."
        else:
            rca += "No expensive model switch detected — driver is higher volume on existing models."
        rec = (
            "1. Add model-selection guardrail — whitelist models per route.\n"
            "2. Cost circuit-breaker: fall back to cheaper model when $/min > threshold.\n"
            "3. Set hard budget alerts in LLM provider dashboard.\n"
            "4. Log cost per request to identify expensive call sites."
        )

    # ---------- ERROR RATE ----------
    elif "error" in metric:
        pct = _pct_above(anomaly, "error_rates")
        top_errors = ", ".join(f"{code}({r:.2f}/s)" for code,r in list(errors.items())[:3]) or "unknown"
        rca = f"Error rate is {_format_baseline_deviation(pct)} ({error_pct:.1f}% currently). Top errors: {top_errors}. "
        if error_pct > 50:
            rca += "Rates above 50% almost certainly indicate an API provider outage or hard rate-limit (429)."
        elif error_pct > 10:
            rca += "Partial degradation — likely rate limiting or malformed requests from specific clients."
        else:
            rca += "Mild increase — possibly a small number of bad requests."
        if gc_pause > 0.1:
            rca += f" GC pauses of {gc_pause*1000:.0f}ms may be contributing to timeouts."
        rec = (
            "1. Check provider status page if >50%.\n"
            "2. Filter by error code — 429=rate-limit, 503=outage, 400/422=bad request.\n"
            "3. Implement exponential back-off for 429s.\n"
            "4. Add request validation to reject malformed inputs before hitting the LLM.\n"
            "5. Set circuit breaker to stop sending when error rate exceeds threshold."
        )

    # ---------- LATENCY ----------
    elif "latency" in metric:
        pct     = _pct_above(anomaly, "latency_avgs")
        cur_lat = anomaly.get("current_value", ctx["current_avg_latency"])
        causes  = []
        if gc_pause > 0.05:  causes.append(f"GC pauses ({gc_pause*1000:.0f}ms)")
        if queue > 10:       causes.append(f"queue depth ({queue:.0f} items)")
        if cpu_pct > 80:     causes.append(f"high CPU ({cpu_pct:.1f}%)")
        if ctx["current_request_rate"] > 0:
            causes.append("request traffic is present; check whether it is elevated against baseline before attributing latency to load")

        cause_str = ", ".join(causes) if causes else "provider-side slowness or large prompt/completion"
        rca = (
            f"Average latency is {_format_baseline_deviation(pct)} ({cur_lat:.2f}s). "
            f"Correlated system signals identify these contributors: {cause_str}."
        )
        rec = (
            "1. Add client-side timeout (30s) to fail fast and release threads.\n"
            "2. Enable response streaming to improve perceived latency.\n"
            "3. Cache frequent identical prompts — avoid round-trip for repeated queries.\n"
            f"4. {'Reduce GC pressure — see GC recommendations above.' if gc_pause > 0.05 else 'GC is not a factor currently.'}\n"
            f"5. {'Drain queue — scale workers.' if queue > 10 else 'Queue is healthy.'}"
        )

    # ---------- ML MULTI-METRIC (no dominant known metric) ----------
    else:
        ab_keys = list(anomaly.get("abnormal_metrics", {}).keys())
        # Separate LLM vs system metrics in the abnormal set
        llm_ab  = [k for k in ab_keys if k in ("token_rates","request_rates","error_rates","cost_rates","latency_avgs")]
        sys_ab  = [k for k in ab_keys if k not in llm_ab]
        rca = (
            f"Isolation Forest detected a correlated multi-metric anomaly "
            f"(score={anomaly.get('anomaly_score','?')}). "
            f"LLM metrics deviating: {llm_ab or 'none'}. "
            f"System metrics deviating: {sys_ab or 'none'}. "
        )
        if correlations:
            rca += (
                "The following metric relationships were observed through simultaneous deviations: "
                + "; ".join(f"{c['cause']}→{c['effect']}" for c in correlations) + "."
            )
        else:
            rca += "No single relationship is dominant — investigate all deviating metrics together."
        rec = (
            "1. Open the full metrics dashboard — look for simultaneous movement.\n"
            "2. Check for deployments, config changes, or infra events in last 15 min.\n"
            "3. Review provider changelog / status.\n"
            "4. Correlate with application logs for the same time window.\n"
            "5. Use /status endpoint to compare current vs baseline values."
        )

    return rca + corr_str, rec
def _format_baseline_deviation(pct: float) -> str:
    if pct > 0:
        return f"{pct:.0f}% above baseline"
    elif pct < 0:
        return f"{abs(pct):.0f}% below baseline"
    return "at baseline"



def _pct_above(anomaly: dict, ml_key: str) -> float:
    if "current_value" in anomaly and "mean" in anomaly and anomaly["mean"] != 0:
        return (anomaly["current_value"] - anomaly["mean"]) / anomaly["mean"] * 100
    ab = anomaly.get("abnormal_metrics", {})
    if ml_key in ab and ab[ml_key]["baseline"] != 0:
        return (ab[ml_key]["current"] - ab[ml_key]["baseline"]) / ab[ml_key]["baseline"] * 100
    return 0.0

# ============================================================
# MAIN DETECTION CYCLE
# ============================================================

def detection_cycle():
    global _last_metrics, LATEST_RELEASE_CORRELATIONS
    DETECTOR_RUNS.inc()

    # Detect current LLM application version
    app_version = get_application_version()

    logger.info(
        f"Running detection cycle for application version: {app_version}"
    )

    # Get independent history for this release
    release_history = get_release_history(app_version)


    m = collect_metrics()

    # Update gauges and preserve the last valid dashboard values.
    metric_gauges = {
        "token_rate": TOKEN_RATE_G,
        "request_rate": REQUEST_RATE_G,
        "error_pct": ERROR_RATE_G,
        "cost_rate": COST_RATE_G,
        "cpu_usage": CPU_USAGE_G,
        "mem_rss_mb": MEM_RSS_G,
        "mem_pct": MEM_PCT_G,
        "gc_pause": GC_PAUSE_G,
        "thread_count": THREAD_COUNT_G,
        "fd_count": FD_COUNT_G,
        "net_rx": NET_RX_G,
        "net_tx": NET_TX_G,
        "disk_read": DISK_READ_G,
        "disk_write": DISK_WRITE_G,
        "queue_depth": QUEUE_DEPTH_G,
    }

    for key, value in m.items():
        if value is not None and np.isfinite(value):
            if key in metric_gauges:
                metric_gauges[key].set(value)
            _last_metrics[key] = value

    # Append time-aligned observations.
    for key, hist_key in [
        ("token_rate", "token_rates"),
        ("request_rate", "request_rates"),
        ("error_pct", "error_rates"),
        ("cost_rate", "cost_rates"),
        ("latency_avg", "latency_avgs"),
        ("cpu_usage", "cpu_usage"),
        ("mem_rss_mb", "mem_rss_mb"),
        ("mem_pct", "mem_pct"),
        ("gc_pause", "gc_pause"),
        ("thread_count", "thread_count"),
        ("fd_count", "fd_count"),
        ("net_rx", "net_rx"),
        ("net_tx", "net_tx"),
        ("disk_read", "disk_read"),
        ("disk_write", "disk_write"),
        ("queue_depth", "queue_depth"),
    ]:
        value = m[key]
        observation = (
            float(value)
            if value is not None and np.isfinite(value)
            else np.nan
        )
        historical_data[hist_key].append(observation)
        release_history[hist_key].append(observation)

    # ============================================================
    # HISTORICAL CORRELATION ANALYSIS
    # ============================================================

    try:
        observations = release_baseline_service.build_correlation_observations(
            release_history
        )

        correlation_result = (
            release_baseline_service.analyze_correlations(observations)
        )

        LATEST_RELEASE_CORRELATIONS = {
            "version": app_version,
            "status": correlation_result["status"],
            "sample_count": correlation_result.get("sample_count", 0),
            "correlations": correlation_result["correlations"],
            "updated_at": time.time()
        }

        if correlation_result["status"] == "success":
            logger.info(
                "Historical correlation analysis completed for %s: "
                "%d observations, %d strong relationships",
                app_version,
                len(observations),
                len(correlation_result["correlations"])
            )
        else:
            logger.debug(
                "Historical correlation analysis waiting for sufficient data: "
                "%d/20 observations",
                len(observations)
            )

    except Exception as e:
        LATEST_RELEASE_CORRELATIONS = {
            "version": app_version,
            "status": "error",
            "sample_count": 0,
            "correlations": [],
            "updated_at": time.time()
        }

        logger.error(
            "Historical correlation analysis failed for %s: %s",
            app_version,
            e,
            exc_info=True
        )

    # ============================================================
    # RELEASE-SPECIFIC BASELINE MANAGEMENT
    # ============================================================

    if app_version != "unknown":

        try:
            baseline_result = (
                release_baseline_service.create_or_load_baseline(
                    app_version,
                    release_history
                )
            )

            baseline_status = baseline_result["status"]

            if baseline_status == "created":
                logger.info(
                    f"Release baseline CREATED for {app_version}: "
                    f"{baseline_result['sample_count']} observations"
                )

            elif baseline_status == "existing":
                logger.debug(
                    f"Using existing baseline for {app_version}: "
                    f"{baseline_result['sample_count']} observations"
                )

            elif baseline_status == "collecting":
                logger.info(
                    f"Collecting baseline for {app_version}: "
                    f"{baseline_result['sample_count']}/"
                    f"{baseline_result['required_samples']} observations"
                )

        except Exception as e:
            logger.error(
                f"Release baseline processing failed for "
                f"{app_version}: {e}",
                exc_info=True
            )

        # Compare releases once both baselines are available.
        try:
            comparison_result = (
                release_baseline_service.compare_pending_release()
            )

            comparison_status = comparison_result["status"]

            if comparison_status == "completed":
                comparison = comparison_result["comparison"]

                logger.info(
                    "Release comparison COMPLETED: %s -> %s",
                    comparison["previous_version"],
                    comparison["current_version"]
                )

                for metric_change in comparison["metrics"]:
                    logger.info(
                        "Release metric change: %s | old=%.4f | "
                        "new=%.4f | change=%+.4f",
                        metric_change["metric"],
                        metric_change["old_baseline"],
                        metric_change["new_baseline"],
                        metric_change["absolute_change"]
                    )

            elif comparison_status == "waiting_for_baselines":
                logger.debug(
                    "Release comparison waiting for baselines: %s -> %s",
                    comparison_result["previous_version"],
                    comparison_result["current_version"]
                )

            elif comparison_status == "invalid_transition":
                logger.warning(
                    "Release comparison has an invalid transition state."
                )

        except Exception as e:
            logger.error(
                "Release comparison failed: %s",
                e,
                exc_info=True
            )

    # Statistical checks for ALL metrics
    stat_checks = [
        ("token_rates",   "token_rate_per_min"),
        ("request_rates", "request_rate_per_min"),
        ("error_rates",   "error_rate_percent"),
        ("cost_rates",    "cost_rate_per_min"),
        ("latency_avgs",  "avg_latency_seconds"),
        ("cpu_usage",     "cpu_usage_percent"),
        ("mem_rss_mb",    "memory_rss_mb"),
        ("mem_pct",       "memory_percent"),
        ("gc_pause",      "gc_pause_seconds"),
        ("thread_count",  "thread_count"),
        ("fd_count",      "fd_count"),
        ("net_tx",        "net_tx_bps"),
        ("queue_depth",   "queue_depth"),
    ]

    for hist_key, metric_name in stat_checks:
        anomaly = detect_statistical(release_history[hist_key], metric_name)
        if not anomaly:
            ANOMALY_SCORE.labels(metric_name=metric_name).set(0)
            continue
        fp = _fingerprint("statistical", metric_name)
        if _is_duplicate(fp):
            continue
        ANOMALIES_DETECTED.labels(anomaly_type="statistical", severity=anomaly["severity"]).inc()
        ANOMALY_SCORE.labels(metric_name=metric_name).set(abs(anomaly["z_score"]))
        alert = build_context(anomaly)
        recent_alerts.append(alert)
        logger.warning(f"⚠️  [{anomaly['severity'].upper()}] {anomaly['message']}")
        logger.info(f"   RCA: {alert['root_cause_hypothesis'][:140]}...")

    for anomaly in detect_ml_anomalies(app_version):
        fp = _fingerprint("ml", anomaly.get("primary_metric","unknown"))
        if _is_duplicate(fp):
            continue
        ANOMALIES_DETECTED.labels(anomaly_type="isolation_forest", severity=anomaly["severity"]).inc()
        alert = build_context(anomaly)
        recent_alerts.append(alert)
        logger.warning(f"🤖 [ML/{anomaly['severity'].upper()}] {anomaly['message']}")
        if alert.get("correlation_chain"):
            logger.info(f"   CORRELATION: {alert['correlation_chain'][:140]}")


def detection_loop():
    logger.info(f"Starting detection: interval={CHECK_INTERVAL}s, dedup={DEDUP_WINDOW_SECONDS}s")
    logger.info(f"Prometheus: {PROMETHEUS_URL}")
    logger.info("Collecting initial baseline (30s)...")
    time.sleep(30)
    while True:
        try:
            detection_cycle()
        except Exception as e:
            logger.error(f"Cycle failed: {e}", exc_info=True)
        time.sleep(CHECK_INTERVAL)

# ============================================================
# API ENDPOINTS
# ============================================================

@app.route("/")
def index():
    return jsonify({"service": "AIOps Anomaly Detector v2",
                    "metrics_tracked": len(historical_data),
                    "total_alerts": len(recent_alerts),
                    "endpoints": ["/alerts","/alerts/latest","/status","/metrics","/health"]})

@app.route("/health")
def health():
    return jsonify({"status":"healthy","prometheus_url":PROMETHEUS_URL,
                    "data_points":len(historical_data["token_rates"]),
                    "total_alerts":len(recent_alerts)})

@app.route("/status")
def status():
    return jsonify({"current_metrics":_last_metrics,
                    "historical_lengths":{k:len(v) for k,v in historical_data.items()}})

@app.route("/correlations")
def get_correlations():
    return jsonify(LATEST_RELEASE_CORRELATIONS)

@app.route("/alerts")
def get_alerts():
    return jsonify({"total":len(recent_alerts),"alerts": list(reversed(recent_alerts))})

@app.route("/alerts/summary")
def get_alerts_summary():
    alerts = list(reversed(recent_alerts))

    critical = sum(
        1 for alert in alerts
        if alert.get("anomaly", {}).get("severity") == "critical"
    )

    warnings = sum(
        1 for alert in alerts
        if alert.get("anomaly", {}).get("severity") == "warning"
    )

    return jsonify({
        "total": len(alerts),
        "critical": critical,
        "warnings": warnings,
        "items": alerts
    })

@app.route("/alerts/latest")
def get_latest_alerts():
    latest = list(recent_alerts)[-10:]
    return jsonify({"total":len(latest),"alerts":latest})

@app.route("/metrics")
def metrics():
    return generate_latest(), 200, {"Content-Type": CONTENT_TYPE_LATEST}

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    load_shared_model()
    threading.Thread(target=detection_loop, daemon=True).start()
    app.run(
        host="0.0.0.0",
        port=int(os.getenv("PORT","8002")),
        debug=False
    )
