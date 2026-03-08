"""
Storage Module
==============

Database models, async engine setup, and session management.
Uses SQLAlchemy 2.0 async with SQLite (dev) or PostgreSQL (production).

Architecture:
    Models define the data schema for the entire platform.
    AsyncSession is provided via dependency injection in FastAPI routes.

Models:
    - Endpoint: Discovered API endpoints
    - EndpointBehavior: Behavioral patterns for each endpoint
    - RiskScore: Risk assessment results
    - Alert: Security alerts and notifications
    - TelemetryRecord: Raw telemetry data points
"""

import uuid
from datetime import datetime
from enum import Enum as PyEnum
from typing import AsyncGenerator, Optional

import structlog
from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
    event,
)
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, relationship

from config import get_settings

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Database Engine & Session
# ---------------------------------------------------------------------------

settings = get_settings()

# Build engine kwargs based on database type
_engine_kwargs = {
    "echo": settings.DEBUG,
}

if settings.database.USE_SQLITE:
    # SQLite doesn't support pool_size / max_overflow in the same way
    _engine_kwargs["connect_args"] = {"check_same_thread": False}
else:
    _engine_kwargs["pool_size"] = 20
    _engine_kwargs["max_overflow"] = 10
    _engine_kwargs["pool_pre_ping"] = True

engine = create_async_engine(
    settings.database.async_database_url,
    **_engine_kwargs,
)

# Enable WAL mode and foreign keys for SQLite
if settings.database.USE_SQLITE:
    @event.listens_for(engine.sync_engine, "connect")
    def _set_sqlite_pragma(dbapi_conn, connection_record):
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA journal_mode=WAL;")
        cursor.execute("PRAGMA foreign_keys=ON;")
        cursor.close()

async_session_factory = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """
    Provide an async database session via dependency injection.

    Yields:
        AsyncSession: Scoped database session that auto-commits or rolls back.
    """
    async with async_session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


async def init_database() -> None:
    """Create all database tables on startup."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("database_initialized", tables=list(Base.metadata.tables.keys()))


async def shutdown_database() -> None:
    """Dispose of the database engine on shutdown."""
    await engine.dispose()
    logger.info("database_shutdown")


# ---------------------------------------------------------------------------
# Base Model
# ---------------------------------------------------------------------------

class Base(DeclarativeBase):
    """Declarative base for all SQLAlchemy models."""
    pass


# ---------------------------------------------------------------------------
# Enums (stored as String for SQLite compatibility)
# ---------------------------------------------------------------------------

class HttpMethod(str, PyEnum):
    """HTTP methods for API endpoints."""
    GET = "GET"
    POST = "POST"
    PUT = "PUT"
    PATCH = "PATCH"
    DELETE = "DELETE"
    OPTIONS = "OPTIONS"
    HEAD = "HEAD"


class RiskLevel(str, PyEnum):
    """Risk severity levels."""
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    INFO = "INFO"


class AlertStatus(str, PyEnum):
    """Alert lifecycle status."""
    OPEN = "OPEN"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    INVESTIGATING = "INVESTIGATING"
    RESOLVED = "RESOLVED"
    DISMISSED = "DISMISSED"


class EndpointStatus(str, PyEnum):
    """Endpoint health status."""
    ACTIVE = "ACTIVE"
    DEGRADED = "DEGRADED"
    ZOMBIE = "ZOMBIE"
    DEPRECATED = "DEPRECATED"
    UNKNOWN = "UNKNOWN"


class DiscoverySource(str, PyEnum):
    """How an endpoint was discovered."""
    TRAFFIC_LOG = "TRAFFIC_LOG"
    OPENAPI_SPEC = "OPENAPI_SPEC"
    CODE_SCAN = "CODE_SCAN"
    MANUAL = "MANUAL"
    GATEWAY_CONFIG = "GATEWAY_CONFIG"


# ---------------------------------------------------------------------------
# Models (using String IDs for cross-DB compatibility)
# ---------------------------------------------------------------------------

class Endpoint(Base):
    """
    Discovered API endpoint.

    Represents a single API endpoint in the ecosystem, including its
    metadata, discovery source, and current operational status.
    """
    __tablename__ = "endpoints"

    id: str = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    path: str = Column(String(500), nullable=False, index=True)
    method: str = Column(String(10), nullable=False, default="GET")
    host: str = Column(String(255), nullable=False, index=True)
    port: int = Column(Integer, nullable=True)
    protocol: str = Column(String(10), default="HTTPS")
    service_name: Optional[str] = Column(String(255), nullable=True, index=True)

    # Discovery metadata
    discovery_source: str = Column(String(20), default="TRAFFIC_LOG")
    discovered_at: datetime = Column(DateTime, server_default=func.now())
    last_seen_at: datetime = Column(DateTime, server_default=func.now())

    # Operational status
    status: str = Column(String(20), default="ACTIVE")
    is_authenticated: bool = Column(Boolean, default=False)
    is_deprecated: bool = Column(Boolean, default=False)
    response_schema: Optional[dict] = Column(JSON, nullable=True)
    request_schema: Optional[dict] = Column(JSON, nullable=True)
    tags: Optional[list] = Column(JSON, nullable=True)
    description: Optional[str] = Column(Text, nullable=True)

    # Metrics
    avg_response_time_ms: float = Column(Float, default=0.0)
    request_count_24h: int = Column(Integer, default=0)
    error_rate: float = Column(Float, default=0.0)

    # Timestamps
    created_at: datetime = Column(DateTime, server_default=func.now())
    updated_at: datetime = Column(DateTime, server_default=func.now(), onupdate=func.now())

    # Relationships
    behaviors = relationship("EndpointBehavior", back_populates="endpoint", cascade="all, delete-orphan")
    risk_scores = relationship("RiskScore", back_populates="endpoint", cascade="all, delete-orphan")
    alerts = relationship("Alert", back_populates="endpoint", cascade="all, delete-orphan")

    __table_args__ = (
        Index("ix_endpoint_host_path_method", "host", "path", "method", unique=True),
    )

    def __repr__(self) -> str:
        return f"<Endpoint {self.method} {self.host}{self.path}>"


class EndpointBehavior(Base):
    """
    Behavioral profile for an endpoint.

    Captures traffic patterns, typical request/response characteristics,
    and baseline metrics used for anomaly detection.
    """
    __tablename__ = "endpoint_behaviors"

    id: str = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    endpoint_id: str = Column(String(36), ForeignKey("endpoints.id", ondelete="CASCADE"), nullable=False)

    # Traffic patterns
    avg_requests_per_minute: float = Column(Float, default=0.0)
    peak_requests_per_minute: float = Column(Float, default=0.0)
    typical_payload_size_bytes: int = Column(Integer, default=0)
    typical_response_time_ms: float = Column(Float, default=0.0)

    # Behavioral baselines
    common_status_codes: Optional[dict] = Column(JSON, nullable=True)
    common_headers: Optional[dict] = Column(JSON, nullable=True)
    common_user_agents: Optional[list] = Column(JSON, nullable=True)
    request_time_distribution: Optional[dict] = Column(JSON, nullable=True)

    # Dependencies
    upstream_endpoints: Optional[list] = Column(JSON, nullable=True)
    downstream_endpoints: Optional[list] = Column(JSON, nullable=True)

    # Model metadata
    model_version: str = Column(String(50), default="v1.0")
    last_trained_at: datetime = Column(DateTime, server_default=func.now())
    sample_count: int = Column(Integer, default=0)

    created_at: datetime = Column(DateTime, server_default=func.now())
    updated_at: datetime = Column(DateTime, server_default=func.now(), onupdate=func.now())

    # Relationship
    endpoint = relationship("Endpoint", back_populates="behaviors")

    def __repr__(self) -> str:
        return f"<EndpointBehavior endpoint={self.endpoint_id}>"


class RiskScore(Base):
    """
    Risk assessment for an API endpoint.

    Stores composite risk scores computed by the Risk Engine,
    including individual factor breakdowns.
    """
    __tablename__ = "risk_scores"

    id: str = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    endpoint_id: str = Column(String(36), ForeignKey("endpoints.id", ondelete="CASCADE"), nullable=False)

    # Composite score
    overall_score: float = Column(Float, nullable=False, index=True)
    risk_level: str = Column(String(20), nullable=False, index=True)

    # Factor breakdown
    traffic_anomaly_score: float = Column(Float, default=0.0)
    authentication_score: float = Column(Float, default=0.0)
    exposure_score: float = Column(Float, default=0.0)
    data_sensitivity_score: float = Column(Float, default=0.0)
    error_rate_score: float = Column(Float, default=0.0)
    zombie_score: float = Column(Float, default=0.0)

    # Context
    factors: Optional[dict] = Column(JSON, nullable=True)
    recommendations: Optional[list] = Column(JSON, nullable=True)

    # Timestamps
    assessed_at: datetime = Column(DateTime, server_default=func.now())
    valid_until: Optional[datetime] = Column(DateTime, nullable=True)

    created_at: datetime = Column(DateTime, server_default=func.now())

    # Relationship
    endpoint = relationship("Endpoint", back_populates="risk_scores")

    def __repr__(self) -> str:
        return f"<RiskScore endpoint={self.endpoint_id} score={self.overall_score:.2f} level={self.risk_level}>"


class Alert(Base):
    """
    Security alert raised by the platform.

    Alerts are generated by the Risk Engine or Anomaly Detector
    and can be routed to Slack, email, or the dashboard.
    """
    __tablename__ = "alerts"

    id: str = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    endpoint_id: Optional[str] = Column(
        String(36), ForeignKey("endpoints.id", ondelete="SET NULL"), nullable=True
    )

    # Alert details
    title: str = Column(String(500), nullable=False)
    description: str = Column(Text, nullable=False)
    severity: str = Column(String(20), nullable=False, index=True)
    status: str = Column(String(20), default="OPEN", index=True)
    category: str = Column(String(100), nullable=False)

    # Context
    evidence: Optional[dict] = Column(JSON, nullable=True)
    affected_services: Optional[list] = Column(JSON, nullable=True)
    remediation_steps: Optional[list] = Column(JSON, nullable=True)

    # Tracking
    acknowledged_by: Optional[str] = Column(String(255), nullable=True)
    resolved_at: Optional[datetime] = Column(DateTime, nullable=True)

    # Notification
    slack_notified: bool = Column(Boolean, default=False)
    slack_message_ts: Optional[str] = Column(String(50), nullable=True)

    created_at: datetime = Column(DateTime, server_default=func.now())
    updated_at: datetime = Column(DateTime, server_default=func.now(), onupdate=func.now())

    # Relationship
    endpoint = relationship("Endpoint", back_populates="alerts")

    def __repr__(self) -> str:
        return f"<Alert title='{self.title}' severity={self.severity} status={self.status}>"


class TelemetryRecord(Base):
    """
    Raw telemetry data point from API traffic.

    Ingested from logs, API gateways, or traffic monitoring systems.
    Processed by the telemetry pipeline into actionable insights.
    """
    __tablename__ = "telemetry_records"

    id: str = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))

    # Request data
    method: str = Column(String(10), nullable=False)
    path: str = Column(String(500), nullable=False, index=True)
    host: str = Column(String(255), nullable=False, index=True)
    query_params: Optional[dict] = Column(JSON, nullable=True)
    request_headers: Optional[dict] = Column(JSON, nullable=True)
    request_body_size: int = Column(Integer, default=0)

    # Response data
    status_code: int = Column(Integer, nullable=False, index=True)
    response_time_ms: float = Column(Float, nullable=False)
    response_body_size: int = Column(Integer, default=0)

    # Client info
    source_ip: Optional[str] = Column(String(45), nullable=True)
    user_agent: Optional[str] = Column(String(500), nullable=True)
    client_id: Optional[str] = Column(String(255), nullable=True)

    # Metadata
    timestamp: datetime = Column(DateTime, server_default=func.now(), index=True)
    trace_id: Optional[str] = Column(String(64), nullable=True, index=True)
    gateway: Optional[str] = Column(String(100), nullable=True)

    # Processing
    is_processed: bool = Column(Boolean, default=False, index=True)
    is_anomalous: bool = Column(Boolean, default=False)

    __table_args__ = (
        Index("ix_telemetry_timestamp_host", "timestamp", "host"),
    )

    def __repr__(self) -> str:
        return f"<TelemetryRecord {self.method} {self.host}{self.path} → {self.status_code}>"
