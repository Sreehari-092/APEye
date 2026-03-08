"""
Logs Ingestion Module
=====================

Handles ingestion of API traffic logs from multiple sources:
- Raw log files (JSON, Apache/Nginx format)
- API gateway exports
- Real-time streaming endpoints

Architecture:
    LogsIngestionService → parses raw logs → normalizes to TelemetryRecord → stores in DB

Input:  Raw log data (JSON, text)
Output: Normalized TelemetryRecord entries in PostgreSQL
"""

import re
import uuid
from datetime import datetime
from typing import Optional

import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from data.storage import TelemetryRecord

logger = structlog.get_logger(__name__)


class LogParser:
    """
    Parses raw API log entries from various formats into normalized records.

    Supported formats:
        - JSON structured logs
        - Apache/Nginx combined log format
        - Custom gateway formats
    """

    # Apache/Nginx combined log pattern
    COMBINED_LOG_PATTERN = re.compile(
        r'(?P<ip>\S+)\s+\S+\s+\S+\s+'
        r'\[(?P<timestamp>[^\]]+)\]\s+'
        r'"(?P<method>\S+)\s+(?P<path>\S+)\s+\S+"\s+'
        r'(?P<status>\d+)\s+(?P<size>\d+)\s+'
        r'"(?P<referer>[^"]*)"\s+'
        r'"(?P<user_agent>[^"]*)"'
    )

    @staticmethod
    def parse_json_log(log_entry: dict) -> dict:
        """
        Parse a JSON-formatted API log entry.

        Args:
            log_entry: Dictionary containing log fields.

        Returns:
            Normalized dictionary ready for TelemetryRecord creation.
        """
        return {
            "method": log_entry.get("method", "GET").upper(),
            "path": log_entry.get("path", log_entry.get("url", "/")),
            "host": log_entry.get("host", log_entry.get("hostname", "unknown")),
            "query_params": log_entry.get("query_params"),
            "request_headers": log_entry.get("headers"),
            "request_body_size": log_entry.get("request_size", 0),
            "status_code": int(log_entry.get("status_code", log_entry.get("status", 200))),
            "response_time_ms": float(log_entry.get("response_time_ms", log_entry.get("latency_ms", 0))),
            "response_body_size": int(log_entry.get("response_size", log_entry.get("bytes_sent", 0))),
            "source_ip": log_entry.get("client_ip", log_entry.get("remote_addr")),
            "user_agent": log_entry.get("user_agent"),
            "client_id": log_entry.get("client_id", log_entry.get("api_key")),
            "timestamp": log_entry.get("timestamp", datetime.utcnow().isoformat()),
            "trace_id": log_entry.get("trace_id", log_entry.get("request_id")),
            "gateway": log_entry.get("gateway"),
        }

    @classmethod
    def parse_combined_log(cls, log_line: str, host: str = "unknown") -> Optional[dict]:
        """
        Parse an Apache/Nginx combined log format line.

        Args:
            log_line: Raw log line string.
            host: Hostname to assign (not in combined format).

        Returns:
            Normalized dictionary or None if parsing fails.
        """
        match = cls.COMBINED_LOG_PATTERN.match(log_line)
        if not match:
            logger.warning("log_parse_failed", line=log_line[:100])
            return None

        groups = match.groupdict()
        return {
            "method": groups["method"],
            "path": groups["path"],
            "host": host,
            "status_code": int(groups["status"]),
            "response_body_size": int(groups["size"]),
            "response_time_ms": 0.0,  # Not available in combined format
            "source_ip": groups["ip"],
            "user_agent": groups["user_agent"],
            "request_body_size": 0,
            "timestamp": groups["timestamp"],
            "trace_id": None,
            "gateway": None,
            "query_params": None,
            "request_headers": None,
            "client_id": None,
        }


class LogsIngestionService:
    """
    Service for ingesting and storing API traffic logs.

    Processes raw log data from various sources, normalizes them,
    and persists as TelemetryRecord entries for downstream processing.
    """

    def __init__(self, db_session: AsyncSession):
        """
        Initialize the ingestion service.

        Args:
            db_session: Async database session for persistence.
        """
        self.db = db_session
        self.parser = LogParser()
        self._ingestion_count = 0

    async def ingest_json_logs(self, logs: list[dict]) -> int:
        """
        Ingest a batch of JSON-formatted log entries.

        Args:
            logs: List of JSON log dictionaries.

        Returns:
            Number of records successfully ingested.
        """
        ingested = 0
        for log_entry in logs:
            try:
                parsed = self.parser.parse_json_log(log_entry)
                record = self._create_telemetry_record(parsed)
                self.db.add(record)
                ingested += 1
            except Exception as e:
                logger.error("json_log_ingestion_failed", error=str(e), entry=str(log_entry)[:200])

        if ingested > 0:
            await self.db.flush()
            self._ingestion_count += ingested
            logger.info("json_logs_ingested", count=ingested, total=self._ingestion_count)

        return ingested

    async def ingest_combined_logs(self, log_lines: list[str], host: str = "unknown") -> int:
        """
        Ingest a batch of Apache/Nginx combined format log lines.

        Args:
            log_lines: List of raw log line strings.
            host: Default hostname for these logs.

        Returns:
            Number of records successfully ingested.
        """
        ingested = 0
        for line in log_lines:
            line = line.strip()
            if not line:
                continue

            parsed = self.parser.parse_combined_log(line, host=host)
            if parsed:
                try:
                    record = self._create_telemetry_record(parsed)
                    self.db.add(record)
                    ingested += 1
                except Exception as e:
                    logger.error("combined_log_ingestion_failed", error=str(e))

        if ingested > 0:
            await self.db.flush()
            self._ingestion_count += ingested
            logger.info("combined_logs_ingested", count=ingested, host=host)

        return ingested

    async def ingest_single_request(self, request_data: dict) -> TelemetryRecord:
        """
        Ingest a single API request in real time.

        Args:
            request_data: Dictionary with request/response data.

        Returns:
            Created TelemetryRecord instance.
        """
        parsed = self.parser.parse_json_log(request_data)
        record = self._create_telemetry_record(parsed)
        self.db.add(record)
        await self.db.flush()

        logger.debug("single_request_ingested", path=parsed["path"], method=parsed["method"])
        return record

    @staticmethod
    def _create_telemetry_record(parsed: dict) -> TelemetryRecord:
        """
        Create a TelemetryRecord from parsed log data.

        Args:
            parsed: Normalized log dictionary.

        Returns:
            TelemetryRecord ORM instance.
        """
        return TelemetryRecord(
            id=str(uuid.uuid4()),
            method=parsed["method"],
            path=parsed["path"],
            host=parsed["host"],
            query_params=parsed.get("query_params"),
            request_headers=parsed.get("request_headers"),
            request_body_size=parsed.get("request_body_size", 0),
            status_code=parsed["status_code"],
            response_time_ms=parsed.get("response_time_ms", 0.0),
            response_body_size=parsed.get("response_body_size", 0),
            source_ip=parsed.get("source_ip"),
            user_agent=parsed.get("user_agent"),
            client_id=parsed.get("client_id"),
            trace_id=parsed.get("trace_id"),
            gateway=parsed.get("gateway"),
            is_processed=False,
            is_anomalous=False,
        )
