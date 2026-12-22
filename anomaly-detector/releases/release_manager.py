import sqlite3
from datetime import datetime, timezone


DB_PATH = "data/deployment_events.db"


def initialize_database():

    conn = sqlite3.connect(DB_PATH)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS releases (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            application TEXT NOT NULL,

            previous_version TEXT,

            new_version TEXT NOT NULL,

            deployment_time TEXT NOT NULL,

            environment TEXT,

            status TEXT

        )
    """)

    conn.commit()
    conn.close()


def record_release(
    application,
    previous_version,
    new_version,
    environment="test",
    status="completed"
):

    conn = sqlite3.connect(DB_PATH)

    timestamp = datetime.now(
        timezone.utc
    ).isoformat()

    conn.execute("""

        INSERT INTO releases (

            application,
            previous_version,
            new_version,
            deployment_time,
            environment,
            status

        )

        VALUES (?, ?, ?, ?, ?, ?)

    """, (

        application,
        previous_version,
        new_version,
        timestamp,
        environment,
        status

    ))

    conn.commit()
    conn.close()
