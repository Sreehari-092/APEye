"""
Telemetry Pipeline Module
=========================

Processes raw TelemetryRecords into structured insights:
- Aggregates traffic metrics per endpoint
- Updates endpoint behavior baselines
- Feeds data into the anomaly detector and risk scorer

Architecture:
    TelemetryRecord (raw) → TelemetryPipeline → EndpointBehavior updates + metrics

This runs as a background task on a configurable interval.
"""

import uuid
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Optional

import structlog
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from config import get_settings
from data.storage import Endpoint, EndpointBehavior, EndpointStatus, TelemetryRecord

logger = structlog.get_logger(__name__)
settings = get_settings()


class TelemetryPipeline:
    """
    Processes raw telemetry data into actionable metrics and behavioral baselines.

    Pipeline stages:
        1. Fetch unprocessed TelemetryRecords
        2. Aggregate by endpoint (host + path + method)
        3. Update Endpoint metrics (avg response time, request count, error rate)
        4. Update or create EndpointBehavior profiles
        5. Mark records as processed
    """

    def __init__(self, db_session: AsyncSession):
        """
        Initialize the telemetry pipeline.

        Args:
            db_session: Async database session.
        """
        self.db = db_session

    async def process_batch(self, batch_size: Optional[int] = None) -> int:
        """
        Process a batch of unprocessed telemetry records.

        Args:
            batch_size: Number of records to process. Defaults to config value.

        Returns:
            Number of records processed.
        """
        batch_size = batch_size or settings.TELEMETRY_BATCH_SIZE

        # 1. Fetch unprocessed records
        query = (
            select(TelemetryRecord)
            .where(TelemetryRecord.is_processed == False)
            .order_by(TelemetryRecord.timestamp.asc())
            .limit(batch_size)
        )
        result = await self.db.execute(query)
        records = result.scalars().all()

        if not records:
            logger.debug("telemetry_pipeline_no_records")
            return 0

        # 2. Aggregate by endpoint key
        aggregated = self._aggregate_records(records)

        # 3. Update endpoint metrics and behaviors
        processed_count = 0
        for endpoint_key, metrics in aggregated.items():
            try:
                await self._update_endpoint_metrics(endpoint_key, metrics)
                processed_count += metrics["count"]
            except Exception as e:
                logger.error("endpoint_metrics_update_failed", endpoint=endpoint_key, error=str(e))

        # 4. Mark records as processed
        record_ids = [r.id for r in records]
        await self.db.execute(
            update(TelemetryRecord)
            .where(TelemetryRecord.id.in_(record_ids))
            .values(is_processed=True)
        )
        await self.db.flush()

        logger.info(
            "telemetry_batch_processed",
            records=len(records),
            endpoints=len(aggregated),
        )
        return processed_count

    def _aggregate_records(self, records: list[TelemetryRecord]) -> dict:
        """
        Aggregate telemetry records by endpoint (host + path + method).

        Args:
            records: List of TelemetryRecord instances.

        Returns:
            Dictionary keyed by (host, path, method) with aggregated metrics.
        """
        aggregated: dict[tuple, dict] = defaultdict(lambda: {
            "count": 0,
            "total_response_time": 0.0,
            "status_codes": defaultdict(int),
            "total_request_size": 0,
            "total_response_size": 0,
            "user_agents": set(),
            "source_ips": set(),
            "timestamps": [],
            "error_count": 0,
        })

        for record in records:
            key = (record.host, record.path, record.method)
            agg = aggregated[key]

            agg["count"] += 1
            agg["total_response_time"] += record.response_time_ms
            agg["status_codes"][record.status_code] += 1
            agg["total_request_size"] += record.request_body_size
            agg["total_response_size"] += record.response_body_size
            agg["timestamps"].append(record.timestamp)

            if record.user_agent:
                agg["user_agents"].add(record.user_agent)
            if record.source_ip:
                agg["source_ips"].add(record.source_ip)
            if record.status_code >= 400:
                agg["error_count"] += 1

        return dict(aggregated)

    async def _update_endpoint_metrics(self, endpoint_key: tuple, metrics: dict) -> None:
        """
        Update or create Endpoint and EndpointBehavior records from aggregated metrics.

        Args:
            endpoint_key: Tuple of (host, path, method).
            metrics: Aggregated metrics dictionary.
        """
        host, path, method = endpoint_key
        count = metrics["count"]

        # Calculate derived metrics
        avg_response_time = metrics["total_response_time"] / count if count > 0 else 0.0
        error_rate = metrics["error_count"] / count if count > 0 else 0.0
        status_distribution = {
            str(code): round(cnt / count, 4)
            for code, cnt in metrics["status_codes"].items()
        }

        # Find or create endpoint
        query = select(Endpoint).where(
            Endpoint.host == host,
            Endpoint.path == path,
            Endpoint.method == method,
        )
        result = await self.db.execute(query)
        endpoint = result.scalar_one_or_none()

        now = datetime.now(timezone.utc)

        if endpoint:
            # Update existing endpoint metrics
            endpoint.avg_response_time_ms = round(avg_response_time, 2)
            endpoint.request_count_24h = (endpoint.request_count_24h or 0) + count
            endpoint.error_rate = round(error_rate, 4)
            endpoint.last_seen_at = now
            endpoint.updated_at = now
        else:
            # Create new endpoint (discovered via traffic)
            endpoint = Endpoint(
                id=str(uuid.uuid4()),
                host=host,
                path=path,
                method=method,
                status=EndpointStatus.ACTIVE,
                avg_response_time_ms=round(avg_response_time, 2),
                request_count_24h=count,
                error_rate=round(error_rate, 4),
                last_seen_at=now,
            )
            self.db.add(endpoint)
            await self.db.flush()

            logger.info("endpoint_auto_discovered", host=host, path=path, method=method)

        # Update behavior profile
        await self._update_behavior_profile(endpoint, metrics, status_distribution)

    async def _update_behavior_profile(
        self,
        endpoint: Endpoint,
        metrics: dict,
        status_distribution: dict,
    ) -> None:
        """
        Update the behavioral profile for an endpoint.

        Args:
            endpoint: The Endpoint ORM instance.
            metrics: Aggregated metrics for this batch.
            status_distribution: Distribution of HTTP status codes.
        """
        query = select(EndpointBehavior).where(EndpointBehavior.endpoint_id == endpoint.id)
        result = await self.db.execute(query)
        behavior = result.scalar_one_or_none()

        count = metrics["count"]
        avg_response_time = metrics["total_response_time"] / count if count > 0 else 0.0

        # Calculate requests per minute from timestamps
        timestamps = sorted(metrics["timestamps"])
        rpm = 0.0
        if len(timestamps) > 1:
            time_span = (timestamps[-1] - timestamps[0]).total_seconds()
            rpm = (count / time_span * 60) if time_span > 0 else 0.0

        if behavior:
            # Exponential moving average for smooth updates
            alpha = 0.3
            behavior.avg_requests_per_minute = round(
                alpha * rpm + (1 - alpha) * behavior.avg_requests_per_minute, 2
            )
            behavior.peak_requests_per_minute = max(behavior.peak_requests_per_minute, rpm)
            behavior.typical_response_time_ms = round(
                alpha * avg_response_time + (1 - alpha) * behavior.typical_response_time_ms, 2
            )
            behavior.common_status_codes = status_distribution
            behavior.common_user_agents = list(metrics["user_agents"])[:20]
            behavior.sample_count = (behavior.sample_count or 0) + count
            behavior.last_trained_at = datetime.now(timezone.utc)
        else:
            behavior = EndpointBehavior(
                id=str(uuid.uuid4()),
                endpoint_id=endpoint.id,
                avg_requests_per_minute=round(rpm, 2),
                peak_requests_per_minute=round(rpm, 2),
                typical_response_time_ms=round(avg_response_time, 2),
                typical_payload_size_bytes=metrics["total_request_size"] // max(count, 1),
                common_status_codes=status_distribution,
                common_user_agents=list(metrics["user_agents"])[:20],
                sample_count=count,
            )
            self.db.add(behavior)

    async def get_pipeline_stats(self) -> dict:
        """
        Get current pipeline processing statistics.

        Returns:
            Dictionary with pipeline health metrics.
        """
        unprocessed_query = select(func.count()).select_from(TelemetryRecord).where(
            TelemetryRecord.is_processed == False
        )
        total_query = select(func.count()).select_from(TelemetryRecord)

        unprocessed = (await self.db.execute(unprocessed_query)).scalar() or 0
        total = (await self.db.execute(total_query)).scalar() or 0

        return {
            "total_records": total,
            "unprocessed_records": unprocessed,
            "processed_records": total - unprocessed,
            "processing_rate": round((total - unprocessed) / max(total, 1) * 100, 2),
        }
