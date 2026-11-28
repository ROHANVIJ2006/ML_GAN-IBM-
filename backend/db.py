from __future__ import annotations

from collections.abc import Generator
from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from .config import get_db_url

_ENGINE_CACHE: dict[str, object] = {}


class Base(DeclarativeBase):
    pass


def get_engine():
    url = get_db_url()
    cached = _ENGINE_CACHE.get(url)
    if cached is not None:
        return cached
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    engine = create_engine(url, connect_args=connect_args, future=True)
    if url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()
    _ENGINE_CACHE[url] = engine
    return engine


def get_session_factory() -> sessionmaker[Session]:
    engine = get_engine()
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db() -> None:
    from . import models  # noqa: F401
    engine = get_engine()
    Base.metadata.create_all(bind=engine)
    if str(engine.url).startswith("sqlite"):
        with engine.begin() as conn:
            cols = [row[1] for row in conn.exec_driver_sql("PRAGMA table_info(experiments)").fetchall()]
            if cols and "experiment_type" not in cols:
                conn.exec_driver_sql(
                    "ALTER TABLE experiments ADD COLUMN experiment_type VARCHAR(32) NOT NULL DEFAULT 'classification'"
                )


def get_db() -> Generator[Session, None, None]:
    init_db()
    SessionLocal = get_session_factory()
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
