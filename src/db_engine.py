import os
from sqlalchemy import create_engine

def get_db_engine():
    """Configures and returns the SQLAlchemy engine."""
    # --- DB Configuration ---
    pg_url = (
        "postgresql+psycopg2://{user}:{pwd}@{host}:{port}/{db}".format(
            user=os.getenv("PGUSER", "postgres"),
            pwd=os.getenv("PGPASSWORD", "71.07.06"),
            host=os.getenv("PGHOST", "localhost"),
            port=os.getenv("PGPORT", "5432"),
            db=os.getenv("PGDATABASE", "nl_bfl_dev")
        )
    )
    return create_engine(pg_url, pool_pre_ping=True)