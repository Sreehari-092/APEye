"""
Endpoint Mapper Module
======================

Normalizes and maps discovered endpoints into a unified topology.
Handles path parameterization, grouping, and relationship mapping.

Architecture:
    Raw endpoints → EndpointMapper → normalized paths + dependency graph
"""

import re
from collections import defaultdict
from typing import Optional

import structlog
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from data.storage import Endpoint, EndpointBehavior

logger = structlog.get_logger(__name__)


class EndpointMapper:
    """
    Maps and normalizes API endpoints into a structured topology.

    Responsibilities:
        - Normalize dynamic path segments (e.g., /users/123 → /users/{id})
        - Group endpoints by service and domain
        - Detect endpoint relationships (upstream/downstream)
        - Generate topology graph data
    """

    # Patterns for detecting dynamic path segments
    UUID_PATTERN = re.compile(
        r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE
    )
    NUMERIC_ID_PATTERN = re.compile(r"^\d+$")
    HEX_ID_PATTERN = re.compile(r"^[0-9a-f]{8,}$", re.IGNORECASE)

    def __init__(self, db_session: AsyncSession):
        """
        Initialize the endpoint mapper.

        Args:
            db_session: Async database session.
        """
        self.db = db_session

    def normalize_path(self, path: str) -> str:
        """
        Normalize a URL path by replacing dynamic segments with parameter placeholders.

        Examples:
            /api/users/123/orders → /api/users/{id}/orders
            /api/users/abc-def-123/profile → /api/users/{uuid}/profile

        Args:
            path: Raw URL path.

        Returns:
            Normalized path with parameter placeholders.
        """
        segments = path.strip("/").split("/")
        normalized = []

        for segment in segments:
            if self.UUID_PATTERN.match(segment):
                normalized.append("{uuid}")
            elif self.NUMERIC_ID_PATTERN.match(segment):
                normalized.append("{id}")
            elif self.HEX_ID_PATTERN.match(segment) and len(segment) >= 8:
                normalized.append("{hex_id}")
            else:
                normalized.append(segment)

        return "/" + "/".join(normalized)

    async def build_topology(self) -> dict:
        """
        Build a complete API topology graph from all discovered endpoints.

        Returns:
            Dictionary with nodes (endpoints) and edges (relationships):
            {
                "nodes": [...],
                "edges": [...],
                "services": {...},
                "stats": {...}
            }
        """
        query = select(Endpoint).order_by(Endpoint.service_name, Endpoint.path)
        result = await self.db.execute(query)
        endpoints = result.scalars().all()

        nodes = []
        edges = []
        services: dict[str, list] = defaultdict(list)

        for ep in endpoints:
            normalized_path = self.normalize_path(ep.path)

            node = {
                "id": ep.id,
                "path": ep.path,
                "normalized_path": normalized_path,
                "method": ep.method,
                "host": ep.host,
                "service": ep.service_name or "unknown",
                "status": ep.status,
                "is_authenticated": ep.is_authenticated,
                "avg_response_time_ms": ep.avg_response_time_ms,
                "request_count_24h": ep.request_count_24h,
                "error_rate": ep.error_rate,
                "discovery_source": ep.discovery_source,
                "last_seen_at": ep.last_seen_at.isoformat() if ep.last_seen_at else None,
            }
            nodes.append(node)
            services[ep.service_name or "unknown"].append(ep.id)

        # Build edges from behavior dependencies
        edges = await self._build_dependency_edges(endpoints)

        stats = {
            "total_endpoints": len(nodes),
            "total_services": len(services),
            "active_endpoints": sum(1 for n in nodes if n["status"] == "ACTIVE"),
            "zombie_endpoints": sum(1 for n in nodes if n["status"] == "ZOMBIE"),
            "authenticated_endpoints": sum(1 for n in nodes if n["is_authenticated"]),
            "unauthenticated_endpoints": sum(1 for n in nodes if not n["is_authenticated"]),
        }

        logger.info("topology_built", **stats)

        return {
            "nodes": nodes,
            "edges": edges,
            "services": dict(services),
            "stats": stats,
        }

    async def _build_dependency_edges(self, endpoints: list[Endpoint]) -> list[dict]:
        """
        Build dependency edges from EndpointBehavior upstream/downstream data.

        Args:
            endpoints: List of Endpoint ORM instances.

        Returns:
            List of edge dictionaries with source and target endpoint IDs.
        """
        edges = []
        endpoint_ids = [ep.id for ep in endpoints]

        query = select(EndpointBehavior).where(
            EndpointBehavior.endpoint_id.in_(endpoint_ids)
        )
        result = await self.db.execute(query)
        behaviors = result.scalars().all()

        for behavior in behaviors:
            if behavior.downstream_endpoints:
                for downstream_id in behavior.downstream_endpoints:
                    edges.append({
                        "source": behavior.endpoint_id,
                        "target": downstream_id,
                        "type": "calls",
                    })

        return edges

    async def group_by_service(self) -> dict[str, list[dict]]:
        """
        Group all endpoints by their service name.

        Returns:
            Dictionary mapping service names to lists of endpoint summaries.
        """
        query = select(Endpoint).order_by(Endpoint.service_name, Endpoint.path)
        result = await self.db.execute(query)
        endpoints = result.scalars().all()

        grouped: dict[str, list[dict]] = defaultdict(list)
        for ep in endpoints:
            grouped[ep.service_name or "unknown"].append({
                "id": ep.id,
                "method": ep.method,
                "path": ep.path,
                "status": ep.status,
                "error_rate": ep.error_rate,
            })

        return dict(grouped)

    async def find_similar_endpoints(self, path: str, threshold: float = 0.7) -> list[dict]:
        """
        Find endpoints with similar normalized paths.

        Useful for detecting duplicate or overlapping endpoints.

        Args:
            path: Path to compare against.
            threshold: Similarity threshold (0.0 - 1.0).

        Returns:
            List of similar endpoint summaries.
        """
        normalized = self.normalize_path(path)
        query = select(Endpoint)
        result = await self.db.execute(query)
        endpoints = result.scalars().all()

        similar = []
        for ep in endpoints:
            ep_normalized = self.normalize_path(ep.path)
            similarity = self._path_similarity(normalized, ep_normalized)

            if similarity >= threshold:
                similar.append({
                    "id": ep.id,
                    "path": ep.path,
                    "normalized_path": ep_normalized,
                    "method": ep.method,
                    "similarity": round(similarity, 3),
                })

        return sorted(similar, key=lambda x: x["similarity"], reverse=True)

    @staticmethod
    def _path_similarity(path_a: str, path_b: str) -> float:
        """
        Calculate similarity between two normalized paths using segment matching.

        Args:
            path_a: First normalized path.
            path_b: Second normalized path.

        Returns:
            Similarity score between 0.0 and 1.0.
        """
        segments_a = path_a.strip("/").split("/")
        segments_b = path_b.strip("/").split("/")

        if not segments_a or not segments_b:
            return 0.0

        max_len = max(len(segments_a), len(segments_b))
        matches = sum(
            1 for a, b in zip(segments_a, segments_b)
            if a == b
        )

        return matches / max_len
