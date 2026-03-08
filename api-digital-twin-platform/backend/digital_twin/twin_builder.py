"""
Twin Builder Module
===================

Constructs and maintains the Digital Twin — a virtual model of the API ecosystem.
The twin contains endpoint definitions, dependency graphs, behavioral baselines,
and real-time state synchronized from telemetry data.

Architecture:
    Endpoints + Behaviors + Telemetry → TwinBuilder → DigitalTwinSnapshot
"""

from collections import defaultdict
from datetime import datetime, timezone
from typing import Optional

import structlog
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from data.storage import (
    Alert,
    AlertStatus,
    Endpoint,
    EndpointBehavior,
    EndpointStatus,
    RiskLevel,
    RiskScore,
    TelemetryRecord,
)

logger = structlog.get_logger(__name__)


class DigitalTwinSnapshot:
    """
    Immutable snapshot of the API ecosystem digital twin.

    Contains:
        - All endpoint definitions with current state
        - Behavioral baselines per endpoint
        - Dependency graph (which endpoints call which)
        - Health metrics and risk overview
        - Active alerts summary
    """

    def __init__(
        self,
        endpoints: list[dict],
        dependency_graph: dict,
        health_metrics: dict,
        risk_overview: dict,
        alerts_summary: dict,
        generated_at: str,
    ):
        self.endpoints = endpoints
        self.dependency_graph = dependency_graph
        self.health_metrics = health_metrics
        self.risk_overview = risk_overview
        self.alerts_summary = alerts_summary
        self.generated_at = generated_at

    def to_dict(self) -> dict:
        """Serialize the twin snapshot to a dictionary."""
        return {
            "endpoints": self.endpoints,
            "dependency_graph": self.dependency_graph,
            "health_metrics": self.health_metrics,
            "risk_overview": self.risk_overview,
            "alerts_summary": self.alerts_summary,
            "generated_at": self.generated_at,
            "version": "1.0",
        }


class TwinBuilder:
    """
    Builds and maintains the Digital Twin of the API ecosystem.

    The twin is a comprehensive virtual model that mirrors the current
    state of all discovered APIs, their behaviors, dependencies,
    health metrics, and security posture.
    """

    def __init__(self, db_session: AsyncSession):
        """
        Initialize the twin builder.

        Args:
            db_session: Async database session.
        """
        self.db = db_session

    async def build_snapshot(self) -> DigitalTwinSnapshot:
        """
        Build a complete Digital Twin snapshot of the current API ecosystem.

        Aggregates data from endpoints, behaviors, risk scores, and alerts
        into a unified view of the entire API landscape.

        Returns:
            DigitalTwinSnapshot with current system state.
        """
        logger.info("building_digital_twin_snapshot")

        # Gather all data in parallel-safe queries
        endpoints = await self._gather_endpoints()
        dependency_graph = await self._build_dependency_graph()
        health_metrics = await self._compute_health_metrics()
        risk_overview = await self._compute_risk_overview()
        alerts_summary = await self._gather_alerts_summary()

        snapshot = DigitalTwinSnapshot(
            endpoints=endpoints,
            dependency_graph=dependency_graph,
            health_metrics=health_metrics,
            risk_overview=risk_overview,
            alerts_summary=alerts_summary,
            generated_at=datetime.now(timezone.utc).isoformat(),
        )

        logger.info(
            "digital_twin_snapshot_built",
            total_endpoints=len(endpoints),
            services=health_metrics.get("total_services", 0),
        )
        return snapshot

    async def _gather_endpoints(self) -> list[dict]:
        """
        Gather all endpoints with their behaviors and latest risk scores.

        Returns:
            List of enriched endpoint dictionaries.
        """
        query = select(Endpoint).order_by(Endpoint.service_name, Endpoint.path)
        result = await self.db.execute(query)
        endpoints = result.scalars().all()

        enriched = []
        for ep in endpoints:
            # Get latest behavior
            behavior_query = (
                select(EndpointBehavior)
                .where(EndpointBehavior.endpoint_id == ep.id)
                .order_by(EndpointBehavior.last_trained_at.desc())
                .limit(1)
            )
            behavior_result = await self.db.execute(behavior_query)
            behavior = behavior_result.scalar_one_or_none()

            # Get latest risk score
            risk_query = (
                select(RiskScore)
                .where(RiskScore.endpoint_id == ep.id)
                .order_by(RiskScore.assessed_at.desc())
                .limit(1)
            )
            risk_result = await self.db.execute(risk_query)
            risk = risk_result.scalar_one_or_none()

            enriched.append({
                "id": ep.id,
                "path": ep.path,
                "method": ep.method,
                "host": ep.host,
                "service": ep.service_name,
                "status": ep.status,
                "protocol": ep.protocol,
                "is_authenticated": ep.is_authenticated,
                "discovery_source": ep.discovery_source,
                "metrics": {
                    "avg_response_time_ms": ep.avg_response_time_ms,
                    "request_count_24h": ep.request_count_24h,
                    "error_rate": ep.error_rate,
                },
                "behavior": {
                    "avg_rpm": behavior.avg_requests_per_minute if behavior else 0,
                    "peak_rpm": behavior.peak_requests_per_minute if behavior else 0,
                    "typical_latency_ms": behavior.typical_response_time_ms if behavior else 0,
                    "status_distribution": behavior.common_status_codes if behavior else {},
                    "sample_count": behavior.sample_count if behavior else 0,
                } if behavior else None,
                "risk": {
                    "overall_score": risk.overall_score if risk else None,
                    "risk_level": risk.risk_level if risk else None,
                    "assessed_at": risk.assessed_at.isoformat() if risk else None,
                } if risk else None,
                "last_seen_at": ep.last_seen_at.isoformat() if ep.last_seen_at else None,
                "discovered_at": ep.discovered_at.isoformat() if ep.discovered_at else None,
            })

        return enriched

    async def _build_dependency_graph(self) -> dict:
        """
        Build the endpoint dependency graph from behavior data.

        Returns:
            Dictionary with adjacency list and metadata.
        """
        query = select(EndpointBehavior).where(
            EndpointBehavior.downstream_endpoints.isnot(None)
        )
        result = await self.db.execute(query)
        behaviors = result.scalars().all()

        adjacency: dict[str, list[str]] = defaultdict(list)
        edges = []

        for behavior in behaviors:
            if behavior.downstream_endpoints:
                for target_id in behavior.downstream_endpoints:
                    adjacency[behavior.endpoint_id].append(target_id)
                    edges.append({
                        "source": behavior.endpoint_id,
                        "target": target_id,
                        "relationship": "calls",
                    })

        return {
            "adjacency_list": dict(adjacency),
            "edges": edges,
            "total_dependencies": len(edges),
        }

    async def _compute_health_metrics(self) -> dict:
        """
        Compute aggregate health metrics for the ecosystem.

        Returns:
            Dictionary with system-wide health statistics.
        """
        total = (await self.db.execute(select(func.count()).select_from(Endpoint))).scalar() or 0
        active = (await self.db.execute(
            select(func.count()).select_from(Endpoint).where(Endpoint.status == EndpointStatus.ACTIVE)
        )).scalar() or 0
        zombie = (await self.db.execute(
            select(func.count()).select_from(Endpoint).where(Endpoint.status == EndpointStatus.ZOMBIE)
        )).scalar() or 0
        degraded = (await self.db.execute(
            select(func.count()).select_from(Endpoint).where(Endpoint.status == EndpointStatus.DEGRADED)
        )).scalar() or 0

        # Service count
        services_query = select(func.count(func.distinct(Endpoint.service_name))).select_from(Endpoint)
        total_services = (await self.db.execute(services_query)).scalar() or 0

        # Average metrics
        avg_latency = (await self.db.execute(
            select(func.avg(Endpoint.avg_response_time_ms)).select_from(Endpoint)
        )).scalar() or 0
        avg_error_rate = (await self.db.execute(
            select(func.avg(Endpoint.error_rate)).select_from(Endpoint)
        )).scalar() or 0

        return {
            "total_endpoints": total,
            "active_endpoints": active,
            "zombie_endpoints": zombie,
            "degraded_endpoints": degraded,
            "total_services": total_services,
            "avg_latency_ms": round(float(avg_latency), 2),
            "avg_error_rate": round(float(avg_error_rate), 4),
            "health_score": round(active / max(total, 1) * 100, 1),
        }

    async def _compute_risk_overview(self) -> dict:
        """
        Compute risk distribution across all endpoints.

        Returns:
            Dictionary with risk level distribution and high-risk endpoints.
        """
        risk_dist = {}
        for level in RiskLevel:
            count_query = select(func.count()).select_from(RiskScore).where(
                RiskScore.risk_level == level.value
            )
            count = (await self.db.execute(count_query)).scalar() or 0
            risk_dist[level.value] = count

        # Top 5 highest risk endpoints
        top_risk_query = (
            select(RiskScore, Endpoint)
            .join(Endpoint, RiskScore.endpoint_id == Endpoint.id)
            .order_by(RiskScore.overall_score.desc())
            .limit(5)
        )
        top_risk_result = await self.db.execute(top_risk_query)
        top_risk = [
            {
                "endpoint_id": rs.id,
                "path": ep.path,
                "method": ep.method,
                "host": ep.host,
                "risk_score": rs.overall_score,
                "risk_level": rs.risk_level,
            }
            for rs, ep in top_risk_result.all()
        ]

        return {
            "distribution": risk_dist,
            "top_risk_endpoints": top_risk,
            "total_assessed": sum(risk_dist.values()),
        }

    async def _gather_alerts_summary(self) -> dict:
        """
        Gather summary of active alerts.

        Returns:
            Dictionary with alert counts by severity and status.
        """
        open_alerts = (await self.db.execute(
            select(func.count()).select_from(Alert).where(Alert.status == AlertStatus.OPEN)
        )).scalar() or 0

        critical_alerts = (await self.db.execute(
            select(func.count()).select_from(Alert).where(
                Alert.status == AlertStatus.OPEN,
                Alert.severity == RiskLevel.CRITICAL.value,
            )
        )).scalar() or 0

        return {
            "open_alerts": open_alerts,
            "critical_alerts": critical_alerts,
        }
