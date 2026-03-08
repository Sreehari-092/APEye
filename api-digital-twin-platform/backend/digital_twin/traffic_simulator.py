"""
Traffic Simulator Module
========================

Simulates API traffic patterns for testing, capacity planning,
and predictive analysis of the digital twin.

Architecture:
    Configuration → TrafficSimulator → generates synthetic telemetry → stores in DB
"""

import random
import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional

import structlog
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from data.storage import Endpoint, EndpointBehavior, TelemetryRecord

logger = structlog.get_logger(__name__)


class TrafficPattern:
    """
    Defines a traffic pattern for simulation.

    Attributes:
        name: Pattern name (e.g., 'normal', 'spike', 'ddos').
        rpm_multiplier: Multiplier for requests per minute.
        latency_multiplier: Multiplier for response latency.
        error_rate_override: Override error rate (None = use baseline).
        duration_minutes: How long the pattern lasts.
    """

    def __init__(
        self,
        name: str,
        rpm_multiplier: float = 1.0,
        latency_multiplier: float = 1.0,
        error_rate_override: Optional[float] = None,
        duration_minutes: int = 60,
    ):
        self.name = name
        self.rpm_multiplier = rpm_multiplier
        self.latency_multiplier = latency_multiplier
        self.error_rate_override = error_rate_override
        self.duration_minutes = duration_minutes


# Predefined traffic patterns
NORMAL_TRAFFIC = TrafficPattern("normal", rpm_multiplier=1.0, latency_multiplier=1.0)
SPIKE_TRAFFIC = TrafficPattern("spike", rpm_multiplier=5.0, latency_multiplier=1.5, duration_minutes=15)
DEGRADED_TRAFFIC = TrafficPattern("degraded", rpm_multiplier=0.8, latency_multiplier=3.0, error_rate_override=0.15)
DDOS_PATTERN = TrafficPattern("ddos", rpm_multiplier=50.0, latency_multiplier=10.0, error_rate_override=0.6, duration_minutes=5)
ZOMBIE_PATTERN = TrafficPattern("zombie", rpm_multiplier=0.01, latency_multiplier=1.0, duration_minutes=1440)


class TrafficSimulator:
    """
    Generates synthetic API traffic based on endpoint behavioral baselines.

    Used for:
        - Testing anomaly detection systems
        - Capacity planning simulations
        - Demonstrating platform capabilities
        - Training ML models
    """

    # Common user agents for simulation
    USER_AGENTS = [
        "Mozilla/5.0 (compatible; ServiceA/1.0)",
        "axios/1.6.0",
        "python-httpx/0.27.0",
        "curl/8.4.0",
        "PostmanRuntime/7.36.0",
        "Go-http-client/2.0",
        "Java/17.0.1",
    ]

    # IP address pools
    INTERNAL_IPS = [f"10.0.{i}.{j}" for i in range(1, 5) for j in range(1, 20)]
    EXTERNAL_IPS = [f"203.0.113.{i}" for i in range(1, 50)]

    def __init__(self, db_session: AsyncSession):
        """
        Initialize the traffic simulator.

        Args:
            db_session: Async database session.
        """
        self.db = db_session

    async def simulate_traffic(
        self,
        endpoint_id: Optional[str] = None,
        pattern: TrafficPattern = NORMAL_TRAFFIC,
        record_count: int = 100,
    ) -> list[TelemetryRecord]:
        """
        Generate synthetic traffic for one or all endpoints.

        Args:
            endpoint_id: Specific endpoint to simulate. None = all endpoints.
            pattern: Traffic pattern to apply.
            record_count: Number of records to generate per endpoint.

        Returns:
            List of generated TelemetryRecord instances.
        """
        if endpoint_id:
            endpoints = [await self._get_endpoint(endpoint_id)]
            endpoints = [ep for ep in endpoints if ep is not None]
        else:
            query = select(Endpoint)
            result = await self.db.execute(query)
            endpoints = list(result.scalars().all())

        if not endpoints:
            logger.warning("no_endpoints_for_simulation")
            return []

        all_records = []
        for endpoint in endpoints:
            behavior = await self._get_behavior(endpoint.id)
            records = self._generate_records(endpoint, behavior, pattern, record_count)
            all_records.extend(records)

        # Persist records
        for record in all_records:
            self.db.add(record)
        await self.db.flush()

        logger.info(
            "traffic_simulated",
            pattern=pattern.name,
            endpoints=len(endpoints),
            total_records=len(all_records),
        )
        return all_records

    def _generate_records(
        self,
        endpoint: Endpoint,
        behavior: Optional[EndpointBehavior],
        pattern: TrafficPattern,
        count: int,
    ) -> list[TelemetryRecord]:
        """
        Generate synthetic telemetry records for an endpoint.

        Args:
            endpoint: Target endpoint.
            behavior: Behavioral baseline (may be None for new endpoints).
            pattern: Traffic pattern to apply.
            count: Number of records to generate.

        Returns:
            List of TelemetryRecord instances (not yet persisted).
        """
        records = []
        base_latency = behavior.typical_response_time_ms if behavior else 100.0
        base_error_rate = 0.02  # Default 2% baseline

        if behavior and behavior.common_status_codes:
            base_error_rate = sum(
                pct for code, pct in behavior.common_status_codes.items()
                if int(code) >= 400
            )

        effective_error_rate = (
            pattern.error_rate_override
            if pattern.error_rate_override is not None
            else base_error_rate
        )

        now = datetime.now(timezone.utc)

        for i in range(count):
            # Distribute timestamps across the pattern duration
            time_offset = timedelta(
                minutes=random.uniform(0, pattern.duration_minutes)
            )
            timestamp = now - time_offset

            # Generate latency with jitter
            latency = base_latency * pattern.latency_multiplier
            latency *= random.gauss(1.0, 0.2)  # 20% standard deviation
            latency = max(1.0, latency)

            # Determine status code
            status_code = self._pick_status_code(effective_error_rate)

            # Generate record
            record = TelemetryRecord(
                id=str(uuid.uuid4()),
                method=endpoint.method,
                path=endpoint.path,
                host=endpoint.host,
                status_code=status_code,
                response_time_ms=round(latency, 2),
                request_body_size=random.randint(0, 2048),
                response_body_size=random.randint(100, 10000),
                source_ip=random.choice(self.INTERNAL_IPS + self.EXTERNAL_IPS),
                user_agent=random.choice(self.USER_AGENTS),
                client_id=f"service-{random.randint(1, 10)}",
                timestamp=timestamp,
                trace_id=str(uuid.uuid4())[:16],
                is_processed=False,
                is_anomalous=False,
            )
            records.append(record)

        return records

    @staticmethod
    def _pick_status_code(error_rate: float) -> int:
        """
        Pick a realistic HTTP status code based on error rate.

        Args:
            error_rate: Probability of returning an error status.

        Returns:
            HTTP status code integer.
        """
        if random.random() < error_rate:
            # Error responses
            return random.choices(
                [400, 401, 403, 404, 429, 500, 502, 503],
                weights=[15, 10, 5, 30, 10, 15, 5, 10],
            )[0]
        else:
            # Success responses
            return random.choices(
                [200, 201, 204],
                weights=[80, 15, 5],
            )[0]

    async def _get_endpoint(self, endpoint_id: str) -> Optional[Endpoint]:
        """Fetch an endpoint by ID."""
        result = await self.db.execute(select(Endpoint).where(Endpoint.id == endpoint_id))
        return result.scalar_one_or_none()

    async def _get_behavior(self, endpoint_id: str) -> Optional[EndpointBehavior]:
        """Fetch the latest behavior profile for an endpoint."""
        result = await self.db.execute(
            select(EndpointBehavior)
            .where(EndpointBehavior.endpoint_id == endpoint_id)
            .order_by(EndpointBehavior.last_trained_at.desc())
            .limit(1)
        )
        return result.scalar_one_or_none()

    @staticmethod
    def get_available_patterns() -> list[dict]:
        """
        List all predefined traffic patterns.

        Returns:
            List of pattern descriptions.
        """
        patterns = [NORMAL_TRAFFIC, SPIKE_TRAFFIC, DEGRADED_TRAFFIC, DDOS_PATTERN, ZOMBIE_PATTERN]
        return [
            {
                "name": p.name,
                "rpm_multiplier": p.rpm_multiplier,
                "latency_multiplier": p.latency_multiplier,
                "error_rate_override": p.error_rate_override,
                "duration_minutes": p.duration_minutes,
            }
            for p in patterns
        ]
