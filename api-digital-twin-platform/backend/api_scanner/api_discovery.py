"""
API Discovery Module
====================

FastAPI router exposing API discovery and scanning endpoints.
Provides REST interface for the API Scanner and Endpoint Mapper.

Routes:
    POST /api/v1/discovery/scan/openapi    - Scan an OpenAPI specification
    POST /api/v1/discovery/scan/traffic     - Discover from traffic data
    POST /api/v1/discovery/scan/gateway     - Discover from gateway config
    GET  /api/v1/discovery/endpoints        - List all discovered endpoints
    GET  /api/v1/discovery/endpoints/{id}   - Get endpoint details
    GET  /api/v1/discovery/topology         - Get API topology graph
    GET  /api/v1/discovery/services         - Get endpoints grouped by service
"""

from typing import Optional

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from api_scanner.endpoint_mapper import EndpointMapper
from api_scanner.scanner import ApiScanner
from data.storage import Endpoint, EndpointStatus, get_db_session

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/discovery", tags=["API Discovery"])


# ---------------------------------------------------------------------------
# Request/Response Schemas
# ---------------------------------------------------------------------------

class OpenAPIScanRequest(BaseModel):
    """Request to scan an OpenAPI spec URL."""
    spec_url: str = Field(..., description="URL to the OpenAPI/Swagger specification")
    service_name: Optional[str] = Field(None, description="Optional service name to tag endpoints")


class TrafficScanRequest(BaseModel):
    """Request to discover endpoints from traffic data."""
    records: list[dict] = Field(..., description="List of traffic records with method, path, host")


class GatewayScanRequest(BaseModel):
    """Request to discover endpoints from gateway configuration."""
    config: dict = Field(..., description="Gateway configuration with routes")


class EndpointResponse(BaseModel):
    """Response schema for endpoint details."""
    id: str
    path: str
    method: str
    host: str
    service_name: Optional[str]
    status: str
    is_authenticated: bool
    discovery_source: str
    avg_response_time_ms: float
    request_count_24h: int
    error_rate: float
    last_seen_at: Optional[str]
    description: Optional[str]
    tags: Optional[list]

    model_config = {"from_attributes": True}


class ScanResultResponse(BaseModel):
    """Response after completing a scan."""
    message: str
    endpoints_discovered: int
    endpoints: list[dict]


class TopologyResponse(BaseModel):
    """Response containing the API topology graph."""
    nodes: list[dict]
    edges: list[dict]
    services: dict
    stats: dict


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.post("/scan/openapi", response_model=ScanResultResponse)
async def scan_openapi_spec(
    request: OpenAPIScanRequest,
    db: AsyncSession = Depends(get_db_session),
):
    """
    Scan an OpenAPI/Swagger specification to discover API endpoints.

    Parses the spec and registers all discovered endpoints in the database.
    """
    scanner = ApiScanner(db)
    try:
        discovered = await scanner.scan_openapi_spec(
            spec_url=request.spec_url,
            service_name=request.service_name,
        )

        return ScanResultResponse(
            message=f"OpenAPI scan complete. Discovered {len(discovered)} new endpoints.",
            endpoints_discovered=len(discovered),
            endpoints=[
                {"id": ep.id, "method": ep.method, "path": ep.path, "host": ep.host}
                for ep in discovered
            ],
        )
    except Exception as e:
        logger.error("openapi_scan_route_failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"Scan failed: {str(e)}")
    finally:
        await scanner.close()


@router.post("/scan/traffic", response_model=ScanResultResponse)
async def scan_from_traffic(
    request: TrafficScanRequest,
    db: AsyncSession = Depends(get_db_session),
):
    """
    Discover endpoints from raw API traffic data.

    Processes traffic records and registers unique endpoints.
    """
    scanner = ApiScanner(db)
    try:
        discovered = await scanner.scan_from_traffic_data(request.records)

        return ScanResultResponse(
            message=f"Traffic scan complete. Discovered {len(discovered)} new endpoints.",
            endpoints_discovered=len(discovered),
            endpoints=[
                {"id": ep.id, "method": ep.method, "path": ep.path, "host": ep.host}
                for ep in discovered
            ],
        )
    finally:
        await scanner.close()


@router.post("/scan/gateway", response_model=ScanResultResponse)
async def scan_gateway_config(
    request: GatewayScanRequest,
    db: AsyncSession = Depends(get_db_session),
):
    """
    Discover endpoints from an API gateway configuration.
    """
    scanner = ApiScanner(db)
    try:
        discovered = await scanner.scan_gateway_config(request.config)

        return ScanResultResponse(
            message=f"Gateway scan complete. Discovered {len(discovered)} new endpoints.",
            endpoints_discovered=len(discovered),
            endpoints=[
                {"id": ep.id, "method": ep.method, "path": ep.path, "host": ep.host}
                for ep in discovered
            ],
        )
    finally:
        await scanner.close()


@router.get("/endpoints", response_model=list[EndpointResponse])
async def list_endpoints(
    service: Optional[str] = Query(None, description="Filter by service name"),
    status: Optional[str] = Query(None, description="Filter by status"),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: AsyncSession = Depends(get_db_session),
):
    """
    List all discovered API endpoints with optional filters.
    """
    query = select(Endpoint).order_by(Endpoint.host, Endpoint.path)

    if service:
        query = query.where(Endpoint.service_name == service)
    if status:
        query = query.where(Endpoint.status == status)

    query = query.limit(limit).offset(offset)
    result = await db.execute(query)
    endpoints = result.scalars().all()

    return [
        EndpointResponse(
            id=ep.id,
            path=ep.path,
            method=ep.method,
            host=ep.host,
            service_name=ep.service_name,
            status=ep.status,
            is_authenticated=ep.is_authenticated,
            discovery_source=ep.discovery_source,
            avg_response_time_ms=ep.avg_response_time_ms,
            request_count_24h=ep.request_count_24h,
            error_rate=ep.error_rate,
            last_seen_at=ep.last_seen_at.isoformat() if ep.last_seen_at else None,
            description=ep.description,
            tags=ep.tags,
        )
        for ep in endpoints
    ]


@router.get("/endpoints/{endpoint_id}", response_model=EndpointResponse)
async def get_endpoint(
    endpoint_id: str,
    db: AsyncSession = Depends(get_db_session),
):
    """
    Get detailed information about a specific endpoint.
    """
    query = select(Endpoint).where(Endpoint.id == endpoint_id)
    result = await db.execute(query)
    endpoint = result.scalar_one_or_none()

    if not endpoint:
        raise HTTPException(status_code=404, detail="Endpoint not found")

    return EndpointResponse(
        id=endpoint.id,
        path=endpoint.path,
        method=endpoint.method,
        host=endpoint.host,
        service_name=endpoint.service_name,
        status=endpoint.status,
        is_authenticated=endpoint.is_authenticated,
        discovery_source=endpoint.discovery_source,
        avg_response_time_ms=endpoint.avg_response_time_ms,
        request_count_24h=endpoint.request_count_24h,
        error_rate=endpoint.error_rate,
        last_seen_at=endpoint.last_seen_at.isoformat() if endpoint.last_seen_at else None,
        description=endpoint.description,
        tags=endpoint.tags,
    )


@router.get("/topology", response_model=TopologyResponse)
async def get_topology(db: AsyncSession = Depends(get_db_session)):
    """
    Get the full API topology graph with nodes, edges, and statistics.
    """
    mapper = EndpointMapper(db)
    topology = await mapper.build_topology()
    return TopologyResponse(**topology)


@router.get("/services")
async def get_services(db: AsyncSession = Depends(get_db_session)):
    """
    Get all endpoints grouped by service name.
    """
    mapper = EndpointMapper(db)
    return await mapper.group_by_service()


@router.get("/stats")
async def get_discovery_stats(db: AsyncSession = Depends(get_db_session)):
    """
    Get summary statistics for all discovered endpoints.
    """
    total = (await db.execute(select(func.count()).select_from(Endpoint))).scalar() or 0
    active = (
        await db.execute(
            select(func.count()).select_from(Endpoint).where(Endpoint.status == EndpointStatus.ACTIVE)
        )
    ).scalar() or 0
    zombie = (
        await db.execute(
            select(func.count()).select_from(Endpoint).where(Endpoint.status == EndpointStatus.ZOMBIE)
        )
    ).scalar() or 0

    return {
        "total_endpoints": total,
        "active_endpoints": active,
        "zombie_endpoints": zombie,
        "degraded_endpoints": total - active - zombie,
    }
