"""
API Scanner Module
==================

Core scanning engine that discovers API endpoints from multiple sources:
- OpenAPI/Swagger specifications
- API gateway configurations
- Source code analysis
- Network traffic analysis

Architecture:
    Scanner orchestrates discovery → delegates to specialized scanners → returns unified results
"""

import uuid
from datetime import datetime, timezone
from typing import Optional

import httpx
import structlog
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from data.storage import DiscoverySource, Endpoint, EndpointStatus, HttpMethod

logger = structlog.get_logger(__name__)


class ApiScanner:
    """
    Core API scanning engine.

    Orchestrates endpoint discovery across multiple sources and
    persists results to the database.
    """

    def __init__(self, db_session: AsyncSession):
        """
        Initialize the API scanner.

        Args:
            db_session: Async database session for persistence.
        """
        self.db = db_session
        self._http_client = httpx.AsyncClient(timeout=30.0, follow_redirects=True)

    async def scan_openapi_spec(self, spec_url: str, service_name: Optional[str] = None) -> list[Endpoint]:
        """
        Discover endpoints from an OpenAPI/Swagger specification URL.

        Args:
            spec_url: URL to the OpenAPI JSON/YAML specification.
            service_name: Optional service name to tag endpoints with.

        Returns:
            List of newly discovered Endpoint instances.
        """
        logger.info("scanning_openapi_spec", url=spec_url)
        discovered = []

        try:
            response = await self._http_client.get(spec_url)
            response.raise_for_status()
            spec = response.json()

            # Extract server base URL
            servers = spec.get("servers", [])
            base_url = servers[0]["url"] if servers else ""
            host = base_url.replace("https://", "").replace("http://", "").split("/")[0] if base_url else "unknown"

            # Parse paths
            paths = spec.get("paths", {})
            for path, methods in paths.items():
                for method, details in methods.items():
                    if method.upper() not in [m.value for m in HttpMethod]:
                        continue

                    endpoint = await self._register_endpoint(
                        host=host,
                        path=path,
                        method=method.upper(),
                        service_name=service_name or spec.get("info", {}).get("title", "unknown"),
                        description=details.get("summary", details.get("description")),
                        tags=details.get("tags"),
                        is_authenticated="security" in details or "security" in spec,
                        request_schema=details.get("requestBody", {}).get("content", {}).get(
                            "application/json", {}
                        ).get("schema"),
                        response_schema=self._extract_response_schema(details),
                        source=DiscoverySource.OPENAPI_SPEC,
                    )
                    if endpoint:
                        discovered.append(endpoint)

            logger.info("openapi_scan_complete", url=spec_url, endpoints_found=len(discovered))

        except httpx.HTTPError as e:
            logger.error("openapi_fetch_failed", url=spec_url, error=str(e))
        except Exception as e:
            logger.error("openapi_parse_failed", url=spec_url, error=str(e))

        return discovered

    async def scan_from_traffic_data(self, traffic_records: list[dict]) -> list[Endpoint]:
        """
        Discover endpoints from raw traffic/log data.

        Args:
            traffic_records: List of dicts with keys: method, path, host.

        Returns:
            List of newly discovered Endpoint instances.
        """
        logger.info("scanning_from_traffic", records=len(traffic_records))
        discovered = []

        seen_keys: set[tuple[str, str, str]] = set()

        for record in traffic_records:
            key = (record["host"], record["path"], record["method"])
            if key in seen_keys:
                continue
            seen_keys.add(key)

            endpoint = await self._register_endpoint(
                host=record["host"],
                path=record["path"],
                method=record["method"],
                service_name=record.get("service_name"),
                source=DiscoverySource.TRAFFIC_LOG,
            )
            if endpoint:
                discovered.append(endpoint)

        logger.info("traffic_scan_complete", unique_endpoints=len(seen_keys), new_endpoints=len(discovered))
        return discovered

    async def scan_gateway_config(self, config: dict) -> list[Endpoint]:
        """
        Discover endpoints from an API gateway configuration.

        Args:
            config: Gateway configuration dictionary with routes.

        Returns:
            List of newly discovered Endpoint instances.
        """
        logger.info("scanning_gateway_config")
        discovered = []

        routes = config.get("routes", config.get("paths", []))
        gateway_name = config.get("gateway", config.get("name", "unknown"))

        for route in routes:
            methods = route.get("methods", ["GET"])
            if isinstance(methods, str):
                methods = [methods]

            for method in methods:
                endpoint = await self._register_endpoint(
                    host=route.get("host", route.get("upstream", "unknown")),
                    path=route.get("path", route.get("uri", "/")),
                    method=method.upper(),
                    service_name=route.get("service", gateway_name),
                    tags=route.get("tags"),
                    is_authenticated=route.get("auth", False),
                    source=DiscoverySource.GATEWAY_CONFIG,
                )
                if endpoint:
                    discovered.append(endpoint)

        logger.info("gateway_scan_complete", endpoints_found=len(discovered))
        return discovered

    async def _register_endpoint(
        self,
        host: str,
        path: str,
        method: str,
        service_name: Optional[str] = None,
        description: Optional[str] = None,
        tags: Optional[list] = None,
        is_authenticated: bool = False,
        request_schema: Optional[dict] = None,
        response_schema: Optional[dict] = None,
        source: DiscoverySource = DiscoverySource.TRAFFIC_LOG,
    ) -> Optional[Endpoint]:
        """
        Register a discovered endpoint in the database.
        Returns None if the endpoint already exists.

        Args:
            host: Hostname of the endpoint.
            path: URL path.
            method: HTTP method.
            service_name: Name of the owning service.
            description: Human-readable description.
            tags: Categorization tags.
            is_authenticated: Whether auth is required.
            request_schema: JSON schema for request body.
            response_schema: JSON schema for response body.
            source: How this endpoint was discovered.

        Returns:
            Newly created Endpoint or None if already registered.
        """
        # Check for existing endpoint
        query = select(Endpoint).where(
            Endpoint.host == host,
            Endpoint.path == path,
            Endpoint.method == method,
        )
        result = await self.db.execute(query)
        existing = result.scalar_one_or_none()

        if existing:
            # Update last_seen_at
            existing.last_seen_at = datetime.now(timezone.utc)
            return None

        # Create new endpoint
        endpoint = Endpoint(
            id=str(uuid.uuid4()),
            host=host,
            path=path,
            method=method,
            service_name=service_name,
            description=description,
            tags=tags,
            is_authenticated=is_authenticated,
            request_schema=request_schema,
            response_schema=response_schema,
            discovery_source=source,
            status=EndpointStatus.ACTIVE,
        )
        self.db.add(endpoint)
        await self.db.flush()

        logger.info(
            "endpoint_discovered",
            host=host,
            path=path,
            method=method,
            source=source.value,
        )
        return endpoint

    @staticmethod
    def _extract_response_schema(operation: dict) -> Optional[dict]:
        """Extract the primary response schema from an OpenAPI operation."""
        responses = operation.get("responses", {})
        for status in ["200", "201", "default"]:
            if status in responses:
                content = responses[status].get("content", {})
                json_content = content.get("application/json", {})
                if "schema" in json_content:
                    return json_content["schema"]
        return None

    async def close(self) -> None:
        """Close the HTTP client."""
        await self._http_client.aclose()
