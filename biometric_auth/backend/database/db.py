# backend/database/db.py

from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from dotenv import load_dotenv
import os

load_dotenv()

DB_USER     = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_HOST     = os.getenv("DB_HOST")
DB_PORT     = os.getenv("DB_PORT")
DB_NAME     = os.getenv("DB_NAME")

DATABASE_URL = f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

# ── Supabase connection pool settings ────────────────────────────────────────
# Supabase's pgbouncer pooler drops idle connections aggressively (often well
# under 60s). pool_pre_ping retests on checkout but can still race the pooler
# in transaction mode. We use:
#   pool_recycle=25   — replace any connection idle ≥ 25s before Supabase can
#   keepalives_idle=10 — TCP heartbeats start firing after 10s of idleness
# Combined, these reduce the window in which a stale connection can survive.
engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    pool_recycle=25,
    pool_size=5,
    max_overflow=10,
    connect_args={
        "keepalives":          1,
        "keepalives_idle":     10,
        "keepalives_interval": 5,
        "keepalives_count":    5,
        "connect_timeout":     10,
    }
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

# Dependency — inject this into your FastAPI routes
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()