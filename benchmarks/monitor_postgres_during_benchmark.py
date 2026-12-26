import time
from dotenv import dotenv_values
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

values = dotenv_values(".env")
url = make_url(values["BAMO_SECURITY_APP_DATABASE_URL"]).set(
    drivername="postgresql+psycopg",
    database="bamo_perf_test",
)

engine = create_engine(url, hide_parameters=True)

query = text("""
    SELECT
        count(*) AS total_sessions,
        count(*) FILTER (WHERE state = 'active') AS active,
        count(*) FILTER (WHERE state = 'idle') AS idle,
        count(*) FILTER (WHERE wait_event_type = 'Lock') AS lock_waits,
        count(*) FILTER (
            WHERE state = 'active' AND wait_event IS NOT NULL
        ) AS active_waits,
        count(*) FILTER (
            WHERE cardinality(pg_blocking_pids(pid)) > 0
        ) AS blocked
    FROM pg_stat_activity
    WHERE datname = current_database()
      AND pid <> pg_backend_pid()
""")

try:
    with engine.connect() as conn:
        start = time.monotonic()
        next_report = start
        samples = 0
        maximum = {
            "total_sessions": 0,
            "active": 0,
            "idle": 0,
            "lock_waits": 0,
            "active_waits": 0,
            "blocked": 0,
        }

        print("Database:", url.database, flush=True)

        while time.monotonic() - start < 90:
            row = conn.execute(query).mappings().one()
            samples += 1

            for key in maximum:
                maximum[key] = max(maximum[key], row[key])

            now = time.monotonic()
            if now >= next_report:
                print(
                    f"{now - start:5.1f}s | "
                    f"sessions={row['total_sessions']} "
                    f"active={row['active']} "
                    f"idle={row['idle']} "
                    f"lock_waits={row['lock_waits']} "
                    f"active_waits={row['active_waits']} "
                    f"blocked={row['blocked']}",
                    flush=True,
                )
                next_report = now + 2

            time.sleep(0.2)

        print("\nMONITOR SUMMARY", flush=True)
        print("Samples:", samples, flush=True)
        for key, value in maximum.items():
            print(f"Maximum {key}: {value}", flush=True)

finally:
    engine.dispose()
