import sqlite3
import json

from datetime import datetime, timezone


class MetricStore:

    def __init__(self, database_path):

        self.database_path = database_path

        self.initialize()

    def connect(self):

        return sqlite3.connect(
            self.database_path
        )

    def initialize(self):

        conn = self.connect()

        conn.execute("""
            CREATE TABLE IF NOT EXISTS metric_observations (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                timestamp TEXT NOT NULL,

                application TEXT NOT NULL,

                version TEXT NOT NULL,

                metrics TEXT NOT NULL,

                feature_schema TEXT NOT NULL

            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_metric_timestamp
            ON metric_observations(timestamp)
        """)

        conn.commit()

        conn.close()

    def save(
        self,
        application,
        version,
        metrics,
        feature_schema
    ):

        conn = self.connect()

        timestamp = datetime.now(
            timezone.utc
        ).isoformat()

        conn.execute("""

            INSERT INTO metric_observations (

                timestamp,
                application,
                version,
                metrics,
                feature_schema

            )

            VALUES (?, ?, ?, ?, ?)

        """, (

            timestamp,
            application,
            version,
            json.dumps(metrics),
            json.dumps(feature_schema)

        ))

        conn.commit()

        conn.close()

    def get_observations(self, version):

        conn = self.connect()

        rows = conn.execute("""

            SELECT timestamp, metrics
            FROM metric_observations
            WHERE version = ?
            ORDER BY timestamp ASC

        """, (version,)).fetchall()

        conn.close()

        return [
            {
                "timestamp": timestamp,
                **json.loads(metrics)
            }
            for timestamp, metrics in rows
        ]
