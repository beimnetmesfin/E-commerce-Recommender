import time
from dotenv import dotenv_values
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

values = dotenv_values(".env")
url = make_url(values["BAMO_SECURITY_APP_DATABASE_URL"]).set(
    drivername="postgresql+psycopg",
    database="bamo_perf_test",
)

engine = create_engine(url, pool_pre_ping=True, hide_parameters=True)

query = text("""
    SELECT
        count(*) AS total,
        count(*) FILTER (WHERE state = 'active') AS active,
        count(*) FILTER (WHERE state = 'idle') AS idle,
        count(*) FILTER (WHERE wait_event_type = 'Lock') AS lock_waits,
        count(*) FILTER (WHERE wait_event_type IS NOT NULL) AS waiting
    FROM pg_stat_activity
    WHERE datname = current_database()
      AND usename = current_user
      AND pid <> pg_backend_pid()
""")

samples = []

try:
    with engine.connect() as connection:
        print("Monitoring bamo_perf_test as bamo_app")
        print("Sampling interval: 200 ms")

        start = time.monotonic()
        while time.monotonic() - start < 40:
            row = connection.execute(query).mappings().one()
            samples.append(dict(row))
            time.sleep(0.2)

        print("\nSamples:", len(samples))
        for key in ("total", "active", "idle", "lock_waits", "waiting"):
            values_for_key = [sample[key] for sample in samples]
            print(
                f"{key}: min={min(values_for_key)}, "
                f"max={max(values_for_key)}, "
                f"average={sum(values_for_key) / len(values_for_key):.2f}"
            )
finally:
    engine.dispose()
