"""
Risk Scorer Module
==================

Computes composite risk scores for API endpoints based on multiple factors:
    - Traffic anomaly indicators
    - Authentication posture
    - Endpoint exposure level
    - Data sensitivity markers
    - Error rate patterns
    - Zombie API indicators

Architecture:
    Endpoint + Behavior + Anomalies + Zombie Status → RiskScorer → RiskScore

The risk scoring formula is a weighted combination of individual factors,
each normalized to 0.0 - 1.0, producing an overall score and risk level.
"""

import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional

import structlog
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from config import get_settings
from data.storage import (
    Endpoint,
    EndpointBehavior,
    EndpointStatus,
    RiskLevel,
    RiskScore,
    TelemetryRecord,
)

logger = structlog.get_logger(__name__)
settings = get_settings()


# Weight configuration for risk factors
RISK_WEIGHTS = {
    "traffic_anomaly": 0.20,
    "authentication": 0.20,
    "exposure": 0.15,
    "data_sensitivity": 0.15,
    "error_rate": 0.15,
    "zombie": 0.15,
}


class RiskScorer:
    """
    Computes composite risk scores for API endpoints.

    Each endpoint is evaluated across multiple risk dimensions,
    each producing a 0.0-1.0 sub-score. These are combined using
    configurable weights to produce an overall risk score.
    """

    def __init__(self, db_session: AsyncSession):
        """
        Initialize the risk scorer.

        Args:
            db_session: Async database session.
        """
        self.db = db_session

    async def score_endpoint(self, endpoint_id: str) -> Optional[RiskScore]:
        """
        Compute and persist a risk score for a single endpoint.

        Args:
            endpoint_id: UUID of the endpoint to score.

        Returns:
            Created RiskScore instance, or None if endpoint not found.
        """
        endpoint = await self._get_endpoint(endpoint_id)
        if not endpoint:
            logger.warning("endpoint_not_found_for_scoring", endpoint_id=endpoint_id)
            return None

        behavior = await self._get_behavior(endpoint_id)

        # Compute individual factor scores
        traffic_score = await self._score_traffic_anomaly(endpoint, behavior)
        auth_score = self._score_authentication(endpoint)
        exposure_score = self._score_exposure(endpoint)
        sensitivity_score = self._score_data_sensitivity(endpoint)
        error_score = self._score_error_rate(endpoint)
        zombie_score = self._score_zombie_indicator(endpoint)

        # Compute weighted overall score
        overall = (
            traffic_score * RISK_WEIGHTS["traffic_anomaly"] +
            auth_score * RISK_WEIGHTS["authentication"] +
            exposure_score * RISK_WEIGHTS["exposure"] +
            sensitivity_score * RISK_WEIGHTS["data_sensitivity"] +
            error_score * RISK_WEIGHTS["error_rate"] +
            zombie_score * RISK_WEIGHTS["zombie"]
        )
        overall = round(min(max(overall, 0.0), 1.0), 4)

        # Determine risk level
        risk_level = self._determine_risk_level(overall)

        # Generate recommendations
        recommendations = self._generate_recommendations(
            endpoint, traffic_score, auth_score, exposure_score,
            sensitivity_score, error_score, zombie_score
        )

        # Persist the risk score
        risk_score = RiskScore(
            id=str(uuid.uuid4()),
            endpoint_id=endpoint_id,
            overall_score=overall,
            risk_level=risk_level,
            traffic_anomaly_score=round(traffic_score, 4),
            authentication_score=round(auth_score, 4),
            exposure_score=round(exposure_score, 4),
            data_sensitivity_score=round(sensitivity_score, 4),
            error_rate_score=round(error_score, 4),
            zombie_score=round(zombie_score, 4),
            factors={
                "traffic_anomaly": {"score": traffic_score, "weight": RISK_WEIGHTS["traffic_anomaly"]},
                "authentication": {"score": auth_score, "weight": RISK_WEIGHTS["authentication"]},
                "exposure": {"score": exposure_score, "weight": RISK_WEIGHTS["exposure"]},
                "data_sensitivity": {"score": sensitivity_score, "weight": RISK_WEIGHTS["data_sensitivity"]},
                "error_rate": {"score": error_score, "weight": RISK_WEIGHTS["error_rate"]},
                "zombie": {"score": zombie_score, "weight": RISK_WEIGHTS["zombie"]},
            },
            recommendations=recommendations,
            valid_until=datetime.now(timezone.utc) + timedelta(hours=6),
        )

        self.db.add(risk_score)
        await self.db.flush()

        logger.info(
            "endpoint_risk_scored",
            endpoint_id=endpoint_id,
            path=endpoint.path,
            overall_score=overall,
            risk_level=risk_level.value,
        )
        return risk_score

    async def score_all_endpoints(self) -> list[RiskScore]:
        """
        Compute risk scores for all endpoints.

        Returns:
            List of all computed RiskScore instances.
        """
        query = select(Endpoint.id)
        result = await self.db.execute(query)
        endpoint_ids = [row[0] for row in result.all()]

        scores = []
        for eid in endpoint_ids:
            score = await self.score_endpoint(eid)
            if score:
                scores.append(score)

        logger.info("all_endpoints_scored", total=len(scores))
        return scores

    async def _score_traffic_anomaly(
        self, endpoint: Endpoint, behavior: Optional[EndpointBehavior]
    ) -> float:
        """
        Score traffic anomaly risk.

        Considers request volume deviation, latency spikes,
        and unusual traffic patterns.

        Returns:
            Risk score from 0.0 to 1.0.
        """
        if not behavior or behavior.sample_count < 5:
            return 0.3  # Unknown behavior is moderately risky

        score = 0.0

        # Latency deviation
        if behavior.typical_response_time_ms > 0 and endpoint.avg_response_time_ms > 0:
            latency_ratio = endpoint.avg_response_time_ms / behavior.typical_response_time_ms
            if latency_ratio > 2.0:
                score = max(score, min((latency_ratio - 1.0) / 4.0, 1.0))

        # Volume deviation
        if behavior.avg_requests_per_minute > 0:
            current_rpm = endpoint.request_count_24h / 1440.0
            if current_rpm > 0:
                rpm_ratio = current_rpm / behavior.avg_requests_per_minute
                if rpm_ratio > 3.0:
                    score = max(score, min((rpm_ratio - 1.0) / 10.0, 1.0))

        return score

    @staticmethod
    def _score_authentication(endpoint: Endpoint) -> float:
        """
        Score authentication risk.

        Unauthenticated endpoints are higher risk, especially
        for write operations (POST, PUT, DELETE).

        Returns:
            Risk score from 0.0 to 1.0.
        """
        if endpoint.is_authenticated:
            return 0.0

        # Write operations without auth are very risky
        write_methods = {"POST", "PUT", "PATCH", "DELETE"}
        if endpoint.method in write_methods:
            return 0.9

        # Read operations without auth are moderately risky
        return 0.5

    @staticmethod
    def _score_exposure(endpoint: Endpoint) -> float:
        """
        Score endpoint exposure level.

        Considers path patterns that indicate sensitive functionality.

        Returns:
            Risk score from 0.0 to 1.0.
        """
        path_lower = endpoint.path.lower()
        score = 0.2  # Baseline exposure for any public endpoint

        # High-risk path patterns
        high_risk_patterns = [
            "/admin", "/internal", "/debug", "/config",
            "/healthcheck", "/metrics", "/env", "/secret",
            "/token", "/auth", "/login", "/password", "/reset",
        ]
        for pattern in high_risk_patterns:
            if pattern in path_lower:
                score = max(score, 0.8)
                break

        # Medium-risk patterns
        medium_risk_patterns = [
            "/api/v1", "/user", "/account", "/payment",
            "/billing", "/order", "/profile",
        ]
        for pattern in medium_risk_patterns:
            if pattern in path_lower:
                score = max(score, 0.5)
                break

        return score

    @staticmethod
    def _score_data_sensitivity(endpoint: Endpoint) -> float:
        """
        Score based on likely data sensitivity.

        Infers sensitivity from path patterns and tags.

        Returns:
            Risk score from 0.0 to 1.0.
        """
        path_lower = endpoint.path.lower()

        # Sensitive data indicators
        sensitive_patterns = {
            "pii": ["/user", "/profile", "/account", "/personal"],
            "financial": ["/payment", "/billing", "/transaction", "/invoice"],
            "auth": ["/auth", "/token", "/session", "/credential"],
            "health": ["/health", "/medical", "/patient"],
        }

        max_score = 0.1
        for category, patterns in sensitive_patterns.items():
            for pattern in patterns:
                if pattern in path_lower:
                    if category in ("financial", "auth", "health"):
                        max_score = max(max_score, 0.9)
                    else:
                        max_score = max(max_score, 0.6)

        return max_score

    @staticmethod
    def _score_error_rate(endpoint: Endpoint) -> float:
        """
        Score risk based on error rate.

        High error rates indicate potential issues or exploitation attempts.

        Returns:
            Risk score from 0.0 to 1.0.
        """
        if endpoint.error_rate <= 0.01:
            return 0.0
        elif endpoint.error_rate <= 0.05:
            return 0.2
        elif endpoint.error_rate <= 0.1:
            return 0.4
        elif endpoint.error_rate <= 0.3:
            return 0.6
        elif endpoint.error_rate <= 0.5:
            return 0.8
        else:
            return 1.0

    @staticmethod
    def _score_zombie_indicator(endpoint: Endpoint) -> float:
        """
        Score zombie API indicator.

        Zombie or deprecated endpoints carry inherent risk.

        Returns:
            Risk score from 0.0 to 1.0.
        """
        if endpoint.status == EndpointStatus.ZOMBIE:
            return 1.0
        elif endpoint.status == EndpointStatus.DEPRECATED:
            return 0.7
        elif endpoint.status == EndpointStatus.DEGRADED:
            return 0.4
        elif endpoint.status == EndpointStatus.UNKNOWN:
            return 0.3
        return 0.0

    @staticmethod
    def _determine_risk_level(overall_score: float) -> RiskLevel:
        """
        Map overall score to a risk level.

        Args:
            overall_score: Composite risk score (0.0 - 1.0).

        Returns:
            Appropriate RiskLevel enum value.
        """
        if overall_score >= 0.8:
            return RiskLevel.CRITICAL
        elif overall_score >= settings.RISK_HIGH_THRESHOLD:
            return RiskLevel.HIGH
        elif overall_score >= settings.RISK_MEDIUM_THRESHOLD:
            return RiskLevel.MEDIUM
        elif overall_score >= 0.2:
            return RiskLevel.LOW
        else:
            return RiskLevel.INFO

    @staticmethod
    def _generate_recommendations(
        endpoint: Endpoint,
        traffic_score: float,
        auth_score: float,
        exposure_score: float,
        sensitivity_score: float,
        error_score: float,
        zombie_score: float,
    ) -> list[str]:
        """Generate actionable recommendations based on risk factors."""
        recommendations = []

        if auth_score > 0.5:
            recommendations.append(
                f"Add authentication to {endpoint.method} {endpoint.path}"
            )
        if exposure_score > 0.7:
            recommendations.append(
                "Restrict access to sensitive administrative endpoint"
            )
        if error_score > 0.5:
            recommendations.append(
                f"Investigate high error rate ({endpoint.error_rate:.1%}) — may indicate exploitation attempts"
            )
        if zombie_score > 0.5:
            recommendations.append(
                "Decommission or update this unused/deprecated endpoint"
            )
        if traffic_score > 0.5:
            recommendations.append(
                "Investigate unusual traffic patterns — potential abuse"
            )
        if sensitivity_score > 0.7:
            recommendations.append(
                "Ensure proper data encryption and access controls for sensitive data"
            )

        if not recommendations:
            recommendations.append("No immediate action required — continue monitoring")

        return recommendations

    async def _get_endpoint(self, endpoint_id: str) -> Optional[Endpoint]:
        """Fetch endpoint by ID."""
        result = await self.db.execute(select(Endpoint).where(Endpoint.id == endpoint_id))
        return result.scalar_one_or_none()

    async def _get_behavior(self, endpoint_id: str) -> Optional[EndpointBehavior]:
        """Fetch latest behavior profile."""
        result = await self.db.execute(
            select(EndpointBehavior)
            .where(EndpointBehavior.endpoint_id == endpoint_id)
            .order_by(EndpointBehavior.last_trained_at.desc())
            .limit(1)
        )
        return result.scalar_one_or_none()

    async def get_risk_summary(self) -> dict:
        """
        Get a summary of all risk scores across the ecosystem.

        Returns:
            Dictionary with risk distribution and statistics.
        """
        distribution = {}
        for level in RiskLevel:
            count = (await self.db.execute(
                select(func.count()).select_from(RiskScore).where(RiskScore.risk_level == level.value)
            )).scalar() or 0
            distribution[level.value] = count

        avg_score = (await self.db.execute(
            select(func.avg(RiskScore.overall_score)).select_from(RiskScore)
        )).scalar() or 0

        return {
            "distribution": distribution,
            "average_score": round(float(avg_score), 4),
            "total_assessed": sum(distribution.values()),
        }
