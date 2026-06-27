"""Engine and session factory built from DATABASE_URL.

Sync engine: Phase 1 is batch ingestion and the API does not query the DB until
Phase 2. Reads the URL from the environment so the same code serves local dev,
CI, and Fly.
"""

import os

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

DEFAULT_URL = "postgresql+psycopg://quorum:quorum@localhost:5432/quorum"


def database_url() -> str:
    return os.environ.get("DATABASE_URL", DEFAULT_URL)


def make_engine(url: str | None = None) -> Engine:
    return create_engine(url or database_url(), future=True)


def make_sessionmaker(engine: Engine | None = None) -> sessionmaker[Session]:
    return sessionmaker(bind=engine or make_engine(), future=True, expire_on_commit=False)
