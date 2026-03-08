"""
Zombie API Detector Module
===========================

Identifies "zombie APIs" — endpoints that are still deployed and accessible
but are no longer actively used, maintained, or documented.

Zombie APIs represent a significant security risk because they:
    - May have outdated authentication
    - Are not monitored for vulnerabilities
    - May expose sensitive data without oversight
    - Can be exploited as hidden attack vectors

Architecture:
    Endpoints + Telemetry + Behaviors → ZombieApiDetector → zombie classifications
"""

import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional

import structlog
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from config import get_settings
from data.storage import (
    Alert,
    AlertStatus,
    Endpoint,
    EndpointBehavior,
    EndpointStatus,
    RiskLevel,
    TelemetryRecord,
)

logger = structlog.get_logger(__name__)
settings = get_settings()


class ZombieClassification:
    """
    Classification result for a potential zombie API.

    Attributes:
        endpoint_id: Endpoint UUID.
        is_zombie: Whether the endpoint is classified as zombie.
        zombie_score: Confidence score (0.0 - 1.0).
        days_inactive: Number of days since last traffic.
        last_seen: Last seen timestamp.
        reasons: List of reasons for zombie classification.
        recommendations: Suggested actions.
    """

    def __init__(
        self,
        endpoint_id: str,
        is_zombie: bool,
        zombie_score: float,
        days_inactive: int,
        last_seen: Optional[datetime],
        reasons: list[str],
        recommendations: list[str],
    ):
        self.endpoint_id = endpoint_id
        self.is_zombie = is_zombie
        self.zombie_score = zombie_score
        self.days_inactive = days_inactive
        self.last_seen = last_seen
        self.reasons = reasons
        self.recommendations = recommendations

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            "endpoint_id": self.endpoint_id,
            "is_zombie": self.is_zombie,
            "zombie_score": round(self.zombie_score, 3),
            "days_inactive": self.days_inactive,
            "last_seen": self.last_seen.isoformat() if self.last_seen else None,
            "reasons": self.reasons,
            "recommendations": self.recommendations,
        }


class ZombieApiDetector:
    """
    Analyzes API endpoints to identify zombie APIs.

    Detection criteria:
        1. Inactivity period (no traffic for N days)
        2. Declining traffic trend
        3. Missing documentation/ownership
        4. Deprecated markers
        5. Authentication gaps
    """

    def __init__(self, db_session: AsyncSession):
        """
        Initialize the zombie detector.

        Args:
            db_session: Async database session.
        """
        self.db = db_session
        self.zombie_threshold_days = settings.ZOMBIE_API_DAYS

    async def scan_for_zombies(self) -> list[ZombieClassification]:
        """
        Scan all endpoints for potential zombie APIs.

        Returns:
            List of ZombieClassification results for detected zombies.
        """
        query = select(Endpoint)
        result = await self.db.execute(query)
        endpoints = result.scalars().all()

        classifications = []
        for endpoint in endpoints:
            classification = await self._classify_endpoint(endpoint)
            if classification.is_zombie:
                classifications.append(classification)
                await self._mark_as_zombie(endpoint)
                await self._create_zombie_alert(endpoint, classification)

        logger.info(
            "zombie_scan_complete",
            total_endpoints=len(endpoints),
            zombies_found=len(classifications),
        )
        return classifications

    async def _classify_endpoint(self, endpoint: Endpoint) -> ZombieClassification:
        """
        Classify whether an endpoint is a zombie API.

        Args:
            endpoint: The Endpoint to evaluate.

        Returns:
            ZombieClassification result.
        """
        reasons = []
        recommendations = []
        scores = []
        now = datetime.now(timezone.utc)

        # 1. Inactivity check
        days_inactive = 0
        if endpoint.last_seen_at:
            last_seen = endpoint.last_seen_at
            if last_seen.tzinfo is None:
                last_seen = last_seen.replace(tzinfo=timezone.utc)
            days_inactive = (now - last_seen).days
        else:
            days_inactive = 999  # Never seen

        if days_inactive >= self.zombie_threshold_days:
            inactivity_score = min(days_inactive / (self.zombie_threshold_days * 2), 1.0)
            scores.append(inactivity_score)
            reasons.append(f"No traffic for {days_inactive} days (threshold: {self.zombie_threshold_days})")
            recommendations.append("Review if this endpoint is still needed")

        # 2. Declining traffic check
        traffic_decline_score = await self._check_traffic_decline(endpoint)
        if traffic_decline_score > 0.5:
            scores.append(traffic_decline_score)
            reasons.append(f"Traffic declining (trend score: {traffic_decline_score:.2f})")
            recommendations.append("Investigate root cause of traffic decline")

        # 3. No authentication check
        if not endpoint.is_authenticated:
            scores.append(0.3)
            reasons.append("Endpoint has no authentication")
            recommendations.append("Add authentication or deprecate if unused")

        # 4. Deprecated marker check
        if endpoint.is_deprecated:
            scores.append(0.7)
            reasons.append("Endpoint is marked as deprecated")
            recommendations.append("Schedule removal of deprecated endpoint")

        # 5. High error rate (broken endpoint)
        if endpoint.error_rate > 0.5:
            scores.append(0.5)
            reasons.append(f"High error rate: {endpoint.error_rate:.1%}")
            recommendations.append("Fix errors or decommission endpoint")

        # 6. No behavior model (never analyzed)
        behavior = await self._get_behavior(endpoint.id)
        if not behavior or (behavior.sample_count or 0) < 5:
            scores.append(0.2)
            reasons.append("Insufficient behavioral data")

        # Calculate composite zombie score
        zombie_score = max(scores) if scores else 0.0
        is_zombie = zombie_score >= 0.6

        if not recommendations:
            recommendations.append("Continue monitoring")

        return ZombieClassification(
            endpoint_id=endpoint.id,
            is_zombie=is_zombie,
            zombie_score=zombie_score,
            days_inactive=days_inactive,
            last_seen=endpoint.last_seen_at,
            reasons=reasons,
            recommendations=recommendations,
        )

    async def _check_traffic_decline(self, endpoint: Endpoint) -> float:
        """
        Check if endpoint traffic is in a declining trend.

        Compares traffic volume in the last 7 days vs the previous 7 days.

        Args:
            endpoint: The endpoint to check.

        Returns:
            Decline score from 0.0 to 1.0.
        """
        now = datetime.now(timezone.utc)
        week_ago = now - timedelta(days=7)
        two_weeks_ago = now - timedelta(days=14)

        # Recent week traffic
        recent_count = (await self.db.execute(
            select(func.count()).select_from(TelemetryRecord).where(
                TelemetryRecord.host == endpoint.host,
                TelemetryRecord.path == endpoint.path,
                TelemetryRecord.timestamp >= week_ago,
            )
        )).scalar() or 0

        # Previous week traffic
        prev_count = (await self.db.execute(
            select(func.count()).select_from(TelemetryRecord).where(
                TelemetryRecord.host == endpoint.host,
                TelemetryRecord.path == endpoint.path,
                TelemetryRecord.timestamp >= two_weeks_ago,
                TelemetryRecord.timestamp < week_ago,
            )
        )).scalar() or 0

        if prev_count == 0:
            return 0.0 if recent_count > 0 else 0.5

        decline_ratio = 1.0 - (recent_count / prev_count)
        return max(0.0, min(decline_ratio, 1.0))

    async def _mark_as_zombie(self, endpoint: Endpoint) -> None:
        """Update endpoint status to ZOMBIE."""
        await self.db.execute(
            update(Endpoint)
            .where(Endpoint.id == endpoint.id)
            .values(status=EndpointStatus.ZOMBIE, updated_at=datetime.now(timezone.utc))
        )

    async def _create_zombie_alert(
        self, endpoint: Endpoint, classification: ZombieClassification
    ) -> None:
        """Create an alert for a newly detected zombie API."""
        alert = Alert(
            id=str(uuid.uuid4()),
            endpoint_id=endpoint.id,
            title=f"Zombie API Detected: {endpoint.method} {endpoint.path}",
            description=(
                f"Endpoint {endpoint.method} {endpoint.host}{endpoint.path} "
                f"has been classified as a zombie API. "
                f"Inactive for {classification.days_inactive} days."
            ),
            severity=RiskLevel.HIGH if classification.zombie_score >= 0.8 else RiskLevel.MEDIUM,
            status=AlertStatus.OPEN,
            category="zombie_api",
            evidence=classification.to_dict(),
            remediation_steps=classification.recommendations,
        )
        self.db.add(alert)
        await self.db.flush()

        logger.warning(
            "zombie_api_alert",
            endpoint_id=endpoint.id,
            path=endpoint.path,
            days_inactive=classification.days_inactive,
            score=classification.zombie_score,
        )

    async def _get_behavior(self, endpoint_id: str) -> Optional[EndpointBehavior]:
        """Fetch the latest behavior profile."""
        result = await self.db.execute(
            select(EndpointBehavior)
            .where(EndpointBehavior.endpoint_id == endpoint_id)
            .order_by(EndpointBehavior.last_trained_at.desc())
            .limit(1)
        )
        return result.scalar_one_or_none()
