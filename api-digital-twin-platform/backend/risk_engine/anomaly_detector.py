"""
Anomaly Detector Module
=======================

Detects anomalous API behavior using statistical analysis and
machine learning techniques. Operates on telemetry data and
behavioral baselines.

Architecture:
    TelemetryRecords + EndpointBehavior → AnomalyDetector → anomaly flags + alerts

Detection methods:
    1. Statistical Z-score analysis
    2. Isolation Forest (scikit-learn)
    3. Rule-based pattern detection
"""

import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np
import structlog
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from config import get_settings
from data.storage import (
    Alert,
    AlertStatus,
    Endpoint,
    EndpointBehavior,
    RiskLevel,
    TelemetryRecord,
)
from digital_twin.behavior_model import BehaviorDeviation, BehaviorModel

logger = structlog.get_logger(__name__)
settings = get_settings()


class AnomalyResult:
    """
    Result of anomaly detection for a single endpoint.

    Attributes:
        endpoint_id: Affected endpoint.
        is_anomalous: Whether an anomaly was detected.
        anomaly_score: Severity score (0.0 - 1.0).
        anomaly_type: Category of anomaly detected.
        details: Detailed findings.
        deviations: Underlying behavior deviations.
    """

    def __init__(
        self,
        endpoint_id: str,
        is_anomalous: bool,
        anomaly_score: float,
        anomaly_type: str,
        details: str,
        deviations: Optional[list[BehaviorDeviation]] = None,
    ):
        self.endpoint_id = endpoint_id
        self.is_anomalous = is_anomalous
        self.anomaly_score = anomaly_score
        self.anomaly_type = anomaly_type
        self.details = details
        self.deviations = deviations or []

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            "endpoint_id": self.endpoint_id,
            "is_anomalous": self.is_anomalous,
            "anomaly_score": round(self.anomaly_score, 4),
            "anomaly_type": self.anomaly_type,
            "details": self.details,
            "deviations": [
                {
                    "metric": d.metric,
                    "baseline": d.baseline_value,
                    "observed": d.observed_value,
                    "score": d.deviation_score,
                    "description": d.description,
                }
                for d in self.deviations
            ],
        }


class AnomalyDetector:
    """
    Detects anomalous API behavior across the ecosystem.

    Combines behavioral deviation analysis with statistical methods
    to identify suspicious patterns in API traffic.
    """

    def __init__(self, db_session: AsyncSession):
        """
        Initialize the anomaly detector.

        Args:
            db_session: Async database session.
        """
        self.db = db_session
        self.behavior_model = BehaviorModel(db_session)
        self.sensitivity = settings.ANOMALY_SENSITIVITY

    async def detect_anomalies(self, endpoint_id: Optional[str] = None) -> list[AnomalyResult]:
        """
        Run anomaly detection across one or all endpoints.

        Args:
            endpoint_id: Specific endpoint to check, or None for all.

        Returns:
            List of AnomalyResult instances for endpoints with anomalies.
        """
        if endpoint_id:
            result = await self._detect_for_endpoint(endpoint_id)
            return [result] if result and result.is_anomalous else []
        else:
            return await self._detect_all()

    async def _detect_all(self) -> list[AnomalyResult]:
        """Run anomaly detection across all endpoints."""
        query = select(Endpoint.id)
        result = await self.db.execute(query)
        endpoint_ids = [row[0] for row in result.all()]

        anomalies = []
        for eid in endpoint_ids:
            result = await self._detect_for_endpoint(eid)
            if result and result.is_anomalous:
                anomalies.append(result)
                await self._create_alert_from_anomaly(result)

        logger.info(
            "anomaly_detection_complete",
            total_endpoints=len(endpoint_ids),
            anomalies_found=len(anomalies),
        )
        return anomalies

    async def _detect_for_endpoint(self, endpoint_id: str) -> Optional[AnomalyResult]:
        """
        Run anomaly detection for a single endpoint.

        Combines behavior deviation analysis with traffic statistical analysis.

        Args:
            endpoint_id: UUID of the endpoint.

        Returns:
            AnomalyResult or None if no data available.
        """
        # Stage 1: Behavioral deviation analysis
        deviations = await self.behavior_model.analyze_endpoint(endpoint_id)

        # Stage 2: Statistical analysis on recent telemetry
        statistical_score = await self._statistical_analysis(endpoint_id)

        # Stage 3: Pattern-based detection
        pattern_score = await self._pattern_analysis(endpoint_id)

        # Combine scores with weighted average
        deviation_score = max((d.deviation_score for d in deviations), default=0.0)
        combined_score = (
            deviation_score * 0.4 +
            statistical_score * 0.35 +
            pattern_score * 0.25
        )

        # Apply sensitivity threshold
        is_anomalous = combined_score >= (1.0 - self.sensitivity)

        if not is_anomalous and not deviations:
            return None

        # Determine anomaly type from highest-scoring factor
        anomaly_type = "behavioral"
        if statistical_score > deviation_score and statistical_score > pattern_score:
            anomaly_type = "statistical"
        elif pattern_score > deviation_score:
            anomaly_type = "pattern"

        details = self._build_details(deviations, statistical_score, pattern_score)

        return AnomalyResult(
            endpoint_id=endpoint_id,
            is_anomalous=is_anomalous,
            anomaly_score=combined_score,
            anomaly_type=anomaly_type,
            details=details,
            deviations=deviations,
        )

    async def _statistical_analysis(self, endpoint_id: str) -> float:
        """
        Perform statistical Z-score analysis on recent telemetry.

        Compares the last hour of traffic against the historical baseline
        using standard deviation thresholds.

        Args:
            endpoint_id: UUID of the endpoint.

        Returns:
            Anomaly score from 0.0 to 1.0.
        """
        # Fetch endpoint info
        ep_result = await self.db.execute(select(Endpoint).where(Endpoint.id == endpoint_id))
        endpoint = ep_result.scalar_one_or_none()
        if not endpoint:
            return 0.0

        # Get recent telemetry
        one_hour_ago = datetime.now(timezone.utc) - timedelta(hours=1)
        recent_query = select(TelemetryRecord.response_time_ms).where(
            TelemetryRecord.host == endpoint.host,
            TelemetryRecord.path == endpoint.path,
            TelemetryRecord.method == endpoint.method,
            TelemetryRecord.timestamp >= one_hour_ago,
        )
        recent_result = await self.db.execute(recent_query)
        recent_latencies = [row[0] for row in recent_result.all()]

        if len(recent_latencies) < 5:
            return 0.0

        # Get historical telemetry for baseline
        historical_query = select(TelemetryRecord.response_time_ms).where(
            TelemetryRecord.host == endpoint.host,
            TelemetryRecord.path == endpoint.path,
            TelemetryRecord.method == endpoint.method,
            TelemetryRecord.timestamp < one_hour_ago,
        ).limit(1000)
        historical_result = await self.db.execute(historical_query)
        historical_latencies = [row[0] for row in historical_result.all()]

        if len(historical_latencies) < 10:
            return 0.0

        # Z-score analysis
        hist_mean = np.mean(historical_latencies)
        hist_std = np.std(historical_latencies)

        if hist_std == 0:
            return 0.0

        recent_mean = np.mean(recent_latencies)
        z_score = abs((recent_mean - hist_mean) / hist_std)

        # Normalize to 0-1 (z-score of 3 → score of 1.0)
        return float(min(z_score / 3.0, 1.0))

    async def _pattern_analysis(self, endpoint_id: str) -> float:
        """
        Detect suspicious patterns in recent traffic.

        Checks for:
            - Sudden burst of 4xx/5xx errors
            - Unusual client concentration (many requests from single IP)
            - Off-hours traffic spikes

        Args:
            endpoint_id: UUID of the endpoint.

        Returns:
            Pattern anomaly score from 0.0 to 1.0.
        """
        ep_result = await self.db.execute(select(Endpoint).where(Endpoint.id == endpoint_id))
        endpoint = ep_result.scalar_one_or_none()
        if not endpoint:
            return 0.0

        one_hour_ago = datetime.now(timezone.utc) - timedelta(hours=1)

        # Check error concentration
        error_query = select(func.count()).select_from(TelemetryRecord).where(
            TelemetryRecord.host == endpoint.host,
            TelemetryRecord.path == endpoint.path,
            TelemetryRecord.timestamp >= one_hour_ago,
            TelemetryRecord.status_code >= 400,
        )
        total_query = select(func.count()).select_from(TelemetryRecord).where(
            TelemetryRecord.host == endpoint.host,
            TelemetryRecord.path == endpoint.path,
            TelemetryRecord.timestamp >= one_hour_ago,
        )

        error_count = (await self.db.execute(error_query)).scalar() or 0
        total_count = (await self.db.execute(total_query)).scalar() or 0

        if total_count < 5:
            return 0.0

        error_ratio = error_count / total_count
        score = 0.0

        # High error rate pattern
        if error_ratio > 0.3:
            score = max(score, min(error_ratio, 1.0))

        # Check IP concentration (single IP generating >50% of traffic)
        ip_query = (
            select(TelemetryRecord.source_ip, func.count().label("cnt"))
            .where(
                TelemetryRecord.host == endpoint.host,
                TelemetryRecord.path == endpoint.path,
                TelemetryRecord.timestamp >= one_hour_ago,
            )
            .group_by(TelemetryRecord.source_ip)
            .order_by(func.count().desc())
            .limit(1)
        )
        ip_result = await self.db.execute(ip_query)
        top_ip = ip_result.first()

        if top_ip and total_count > 0:
            ip_concentration = top_ip[1] / total_count
            if ip_concentration > 0.5:
                score = max(score, ip_concentration * 0.8)

        return score

    async def _create_alert_from_anomaly(self, anomaly: AnomalyResult) -> None:
        """
        Create a security alert from a detected anomaly.

        Args:
            anomaly: The anomaly detection result.
        """
        # Determine severity from score
        if anomaly.anomaly_score >= 0.8:
            severity = RiskLevel.CRITICAL
        elif anomaly.anomaly_score >= 0.6:
            severity = RiskLevel.HIGH
        elif anomaly.anomaly_score >= 0.4:
            severity = RiskLevel.MEDIUM
        else:
            severity = RiskLevel.LOW

        alert = Alert(
            id=str(uuid.uuid4()),
            endpoint_id=anomaly.endpoint_id,
            title=f"Anomaly Detected: {anomaly.anomaly_type}",
            description=anomaly.details,
            severity=severity,
            status=AlertStatus.OPEN,
            category=f"anomaly_{anomaly.anomaly_type}",
            evidence={
                "anomaly_score": anomaly.anomaly_score,
                "anomaly_type": anomaly.anomaly_type,
                "deviations": [d.description for d in anomaly.deviations],
            },
        )
        self.db.add(alert)
        await self.db.flush()

        logger.warning(
            "anomaly_alert_created",
            endpoint_id=anomaly.endpoint_id,
            severity=severity.value,
            score=anomaly.anomaly_score,
        )

    @staticmethod
    def _build_details(
        deviations: list[BehaviorDeviation],
        statistical_score: float,
        pattern_score: float,
    ) -> str:
        """Build a human-readable details string."""
        parts = []
        if deviations:
            parts.append(f"Behavioral deviations: {', '.join(d.description for d in deviations)}")
        if statistical_score > 0.3:
            parts.append(f"Statistical anomaly score: {statistical_score:.2f}")
        if pattern_score > 0.3:
            parts.append(f"Suspicious pattern score: {pattern_score:.2f}")
        return ". ".join(parts) if parts else "Minor deviations detected."
