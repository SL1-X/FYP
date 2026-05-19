from sqlalchemy import create_engine
from sqlalchemy import inspect, text
from app.config import Config
from sqlalchemy.pool import QueuePool
from sqlalchemy.orm import sessionmaker
from contextlib import contextmanager
from sqlalchemy.exc import SQLAlchemyError
from app.models import *
from app.models.base import Base

from app.utils.logger import get_logger

logger = get_logger(__name__)


def get_database_url():
    return (
        # f"mysql+pymysql://{Config.DB_USER}:{Config.DB_PASSWORD}"
        f"mysql+pymysql://{Config.DB_USER}"
        f"@{Config.DB_HOST}:{Config.DB_PORT}/{Config.DB_NAME}?charset={Config.DB_CHARSET}"
    )

# 
engine = create_engine(
    get_database_url(),  # URL
    poolclass=QueuePool,  # 
    pool_size=10,  # 
    max_overflow=20,  #   20
    pool_pre_ping=True,  #  
    pool_recycle=3600,  # 3600Using 
    echo=False,  # SQL
)

# ,session
Session = sessionmaker(bind=engine, autocommit=False, autoflush=False)


@contextmanager
def db_session():
    # 
    session = Session()
    try:
        # sessionUsing 
        yield session
    except Exception as e:
        logger.error(f"Database session error: {e}")
        raise
    finally:
        session.close()


@contextmanager
def db_transaction():
    # 
    session = Session()
    try:
        # sessionUsing 
        yield session
        # 
        session.commit()
    except SQLAlchemyError as e:
        session.rollback()
        logger.error(f"Database transaction error: {e}")
        raise
    except Exception as e:
        session.rollback()
        logger.error(f"Database session error: {e}")
        raise
    finally:
        session.close()


def init_db():
    try:
        # Using 
        Base.metadata.create_all(engine)
        _ensure_settings_agentic_columns()
    except Exception as e:
        logger.error(f"Failed to initialize database: {e}")
        raise


def _ensure_settings_agentic_columns():
    try:
        inspector = inspect(engine)
        tables = set(inspector.get_table_names())
        if "settings" not in tables:
            return
        columns = {col["name"] for col in inspector.get_columns("settings")}
        alter_sql = []
        if "agentic_conf_threshold" not in columns:
            alter_sql.append(
                "ALTER TABLE settings ADD COLUMN agentic_conf_threshold FLOAT NULL DEFAULT 70.0"
            )
        if "agentic_max_iters" not in columns:
            alter_sql.append(
                "ALTER TABLE settings ADD COLUMN agentic_max_iters INT NULL DEFAULT 2"
            )
        if "language" not in columns:
            alter_sql.append(
                "ALTER TABLE settings ADD COLUMN language VARCHAR(16) NULL DEFAULT 'en'"
            )
        if not alter_sql:
            return
        with engine.begin() as conn:
            for sql in alter_sql:
                conn.execute(text(sql))
        logger.info("Missing settings columns were auto-added")
    except Exception as e:
        logger.warning(f"Failed to auto-add settings columns:  {e}")
