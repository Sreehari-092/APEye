"""
Behavior Model Module
=====================

Models and analyzes behavioral patterns of API endpoints.
Detects deviations from established baselines to flag anomalies.

Architecture:
    EndpointBehavior (DB) → BehaviorModel → deviation scores → anomaly flags
"""

import math
from dataclasses import dataclass, field
from typing import Optional

import structlog
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from config import get_settings
from data.storage import Endpoint, EndpointBehavior, TelemetryRecord

logger = structlog.get_logger(__name__)
settings = get_settings()


@dataclass
class BehaviorDeviation:
    """
    Represents a deviation from established behavioral baseline.

    Attributes:
        endpoint_id: ID of the affected endpoint.
        metric: Which metric deviated (e.g., 'latency', 'error_rate', 'rpm').
        baseline_value: Expected baseline value.
        observed_value: Actually observed value.
        deviation_score: Normalized deviation (0.0 - 1.0).
        description: Human-readable explanation.
    """
    endpoint_id: str
    metric: str
    baseline_value: float
    observed_value: float
    deviation_score: float
    description: str


class BehaviorModel:
    """
    Analyzes and models API endpoint behavior.

    Compares current traffic patterns against established baselines
    to detect anomalous behavior using statistical deviation analysis.
    """

    # Deviation thresholds (multipliers over baseline)
    LATENCY_DEVIATION_THRESHOLD = 2.0    # 2x baseline latency
    RPM_DEVIATION_THRESHOLD = 3.0        # 3x baseline RPM
    ERROR_RATE_DEVIATION_THRESHOLD = 2.5  # 2.5x baseline error rate

    def __init__(self, db_session: AsyncSession):
        """
        Initialize the behavior model.

        Args:
            db_session: Async database session.
        """
        self.db = db_session

    async def analyze_endpoint(self, endpoint_id: str) -> list[BehaviorDeviation]:
        """
        Analyze an endpoint's current behavior against its baseline.

        Args:
            endpoint_id: UUID of the endpoint to analyze.

        Returns:
            List of detected behavioral deviations.
        """
        # Fetch endpoint and its behavior profile
        endpoint = await self._get_endpoint(endpoint_id)
        if not endpoint:
            logger.warning("endpoint_not_found", endpoint_id=endpoint_id)
            return []

        behavior = await self._get_behavior(endpoint_id)
        if not behavior or behavior.sample_count < 10:
            logger.debug("insufficient_behavior_data", endpoint_id=endpoint_id)
            return []

        deviations = []

        # Check latency deviation
        latency_dev = self._check_latency_deviation(endpoint, behavior)
        if latency_dev:
            deviations.append(latency_dev)

        # Check error rate deviation
        error_dev = self._check_error_rate_deviation(endpoint, behavior)
        if error_dev:
            deviations.append(error_dev)

        # Check traffic volume deviation
        rpm_dev = self._check_rpm_deviation(endpoint, behavior)
        if rpm_dev:
            deviations.append(rpm_dev)

        # Check status code distribution shift
        status_dev = self._check_status_distribution_shift(endpoint, behavior)
        if status_dev:
            deviations.append(status_dev)

        if deviations:
            logger.info(
                "behavior_deviations_detected",
                endpoint_id=endpoint_id,
                path=endpoint.path,
                deviations=len(deviations),
            )

        return deviations

    async def analyze_all_endpoints(self) -> dict[str, list[BehaviorDeviation]]:
        """
        Analyze behavior of all endpoints with sufficient data.

        Returns:
            Dictionary mapping endpoint IDs to their deviations.
        """
        query = select(Endpoint.id)
        result = await self.db.execute(query)
        endpoint_ids = [row[0] for row in result.all()]

        all_deviations = {}
        for endpoint_id in endpoint_ids:
            deviations = await self.analyze_endpoint(endpoint_id)
            if deviations:
                all_deviations[endpoint_id] = deviations

        logger.info(
            "full_behavior_analysis_complete",
            total_endpoints=len(endpoint_ids),
            endpoints_with_deviations=len(all_deviations),
        )
        return all_deviations

    def _check_latency_deviation(
        self, endpoint: Endpoint, behavior: EndpointBehavior
    ) -> Optional[BehaviorDeviation]:
        """Check if current latency deviates significantly from baseline."""
        baseline = behavior.typical_response_time_ms
        current = endpoint.avg_response_time_ms

        if baseline <= 0:
            return None

        ratio = current / baseline
        if ratio > self.LATENCY_DEVIATION_THRESHOLD:
            return BehaviorDeviation(
                endpoint_id=endpoint.id,
                metric="latency",
                baseline_value=baseline,
                observed_value=current,
                deviation_score=min(self._normalize_deviation(ratio, self.LATENCY_DEVIATION_THRESHOLD), 1.0),
                description=(
                    f"Latency increased {ratio:.1f}x from baseline "
                    f"({baseline:.0f}ms → {current:.0f}ms)"
                ),
            )
        return None

    def _check_error_rate_deviation(
        self, endpoint: Endpoint, behavior: EndpointBehavior
    ) -> Optional[BehaviorDeviation]:
        """Check if error rate deviates from baseline status code distribution."""
        baseline_errors = 0.0
        if behavior.common_status_codes:
            baseline_errors = sum(
                pct for code, pct in behavior.common_status_codes.items()
                if int(code) >= 400
            )

        current = endpoint.error_rate

        if baseline_errors <= 0 and current > 0.05:
            return BehaviorDeviation(
                endpoint_id=endpoint.id,
                metric="error_rate",
                baseline_value=baseline_errors,
                observed_value=current,
                deviation_score=min(current * 2, 1.0),
                description=f"Error rate is {current:.1%} with no historical errors",
            )

        if baseline_errors > 0:
            ratio = current / baseline_errors
            if ratio > self.ERROR_RATE_DEVIATION_THRESHOLD:
                return BehaviorDeviation(
                    endpoint_id=endpoint.id,
                    metric="error_rate",
                    baseline_value=baseline_errors,
                    observed_value=current,
                    deviation_score=min(
                        self._normalize_deviation(ratio, self.ERROR_RATE_DEVIATION_THRESHOLD), 1.0
                    ),
                    description=(
                        f"Error rate increased {ratio:.1f}x from baseline "
                        f"({baseline_errors:.1%} → {current:.1%})"
                    ),
                )
        return None

    def _check_rpm_deviation(
        self, endpoint: Endpoint, behavior: EndpointBehavior
    ) -> Optional[BehaviorDeviation]:
        """Check if request volume deviates from baseline."""
        baseline_rpm = behavior.avg_requests_per_minute
        peak_rpm = behavior.peak_requests_per_minute

        # Estimate current RPM from 24h count (rough approximation)
        current_rpm = endpoint.request_count_24h / 1440.0  # minutes in a day

        if baseline_rpm <= 0:
            return None

        ratio = current_rpm / baseline_rpm
        if ratio > self.RPM_DEVIATION_THRESHOLD and current_rpm > peak_rpm:
            return BehaviorDeviation(
                endpoint_id=endpoint.id,
                metric="request_volume",
                baseline_value=baseline_rpm,
                observed_value=current_rpm,
                deviation_score=min(
                    self._normalize_deviation(ratio, self.RPM_DEVIATION_THRESHOLD), 1.0
                ),
                description=(
                    f"Request volume {ratio:.1f}x above baseline "
                    f"({baseline_rpm:.1f} RPM → {current_rpm:.1f} RPM), exceeding peak"
                ),
            )
        return None

    def _check_status_distribution_shift(
        self, endpoint: Endpoint, behavior: EndpointBehavior
    ) -> Optional[BehaviorDeviation]:
        """Check if the status code distribution has shifted significantly."""
        if not behavior.common_status_codes:
            return None

        baseline_success_rate = sum(
            pct for code, pct in behavior.common_status_codes.items()
            if int(code) < 400
        )
        current_success_rate = 1.0 - endpoint.error_rate

        shift = abs(baseline_success_rate - current_success_rate)
        if shift > 0.15:  # More than 15% shift
            return BehaviorDeviation(
                endpoint_id=endpoint.id,
                metric="status_distribution",
                baseline_value=baseline_success_rate,
                observed_value=current_success_rate,
                deviation_score=min(shift * 2, 1.0),
                description=(
                    f"Success rate shifted from {baseline_success_rate:.1%} "
                    f"to {current_success_rate:.1%} ({shift:.1%} change)"
                ),
            )
        return None

    @staticmethod
    def _normalize_deviation(ratio: float, threshold: float) -> float:
        """
        Normalize a deviation ratio to a 0.0-1.0 score.

        Uses logarithmic scaling for smooth normalization.

        Args:
            ratio: Current deviation ratio.
            threshold: Baseline threshold.

        Returns:
            Normalized score between 0.0 and 1.0.
        """
        if ratio <= 1.0:
            return 0.0
        return min(math.log(ratio) / math.log(threshold * 3), 1.0)

    async def _get_endpoint(self, endpoint_id: str) -> Optional[Endpoint]:
        """Fetch endpoint by ID."""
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
