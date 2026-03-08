"""
Alert System Module
===================

Central alert management system that coordinates alert lifecycle,
routing, and notification across channels (database, Slack, etc.).

Architecture:
    Risk Engine / Anomaly Detector → AlertSystem → DB + Slack + Dashboard

Provides:
    - Alert creation and management
    - Alert routing to notification channels
    - Alert lifecycle management (OPEN → ACKNOWLEDGED → RESOLVED)
    - FastAPI router for alert REST endpoints
"""

import uuid
from datetime import datetime, timezone
from typing import Optional

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from data.storage import Alert, AlertStatus, RiskLevel, get_db_session
from integrations.slack_tool import SlackTool

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/alerts", tags=["Alerts"])


# ---------------------------------------------------------------------------
# Request/Response Schemas
# ---------------------------------------------------------------------------

class CreateAlertRequest(BaseModel):
    """Request to create a new alert."""
    title: str = Field(..., max_length=500)
    description: str
    severity: str = Field(..., description="CRITICAL, HIGH, MEDIUM, LOW, INFO")
    category: str = Field(default="manual")
    endpoint_id: Optional[str] = None
    notify_slack: bool = Field(default=True)


class UpdateAlertRequest(BaseModel):
    """Request to update alert status."""
    status: str = Field(..., description="OPEN, ACKNOWLEDGED, INVESTIGATING, RESOLVED, DISMISSED")
    acknowledged_by: Optional[str] = None


class AlertResponse(BaseModel):
    """Response schema for alert details."""
    id: str
    title: str
    description: str
    severity: str
    status: str
    category: str
    endpoint_id: Optional[str]
    evidence: Optional[dict]
    remediation_steps: Optional[list]
    created_at: str
    updated_at: str

    model_config = {"from_attributes": True}


# ---------------------------------------------------------------------------
# Alert System Service
# ---------------------------------------------------------------------------

class AlertSystem:
    """
    Central alert management service.

    Coordinates alert creation, routing, lifecycle management,
    and cross-channel notification delivery.
    """

    def __init__(self, db_session: AsyncSession):
        """
        Initialize the alert system.

        Args:
            db_session: Async database session.
        """
        self.db = db_session
        self.slack = SlackTool()

    async def create_alert(
        self,
        title: str,
        description: str,
        severity: RiskLevel,
        category: str,
        endpoint_id: Optional[str] = None,
        evidence: Optional[dict] = None,
        remediation_steps: Optional[list] = None,
        notify_slack: bool = True,
    ) -> Alert:
        """
        Create a new alert and optionally notify Slack.

        Args:
            title: Alert title.
            description: Detailed description.
            severity: Risk severity level.
            category: Alert category (anomaly, zombie, auth_failure, etc.).
            endpoint_id: Related endpoint UUID.
            evidence: Supporting evidence data.
            remediation_steps: Suggested remediation steps.
            notify_slack: Whether to send Slack notification.

        Returns:
            Created Alert instance.
        """
        alert = Alert(
            id=str(uuid.uuid4()),
            title=title,
            description=description,
            severity=severity,
            status=AlertStatus.OPEN,
            category=category,
            endpoint_id=endpoint_id,
            evidence=evidence,
            remediation_steps=remediation_steps,
        )
        self.db.add(alert)
        await self.db.flush()

        logger.warning(
            "alert_created",
            alert_id=alert.id,
            title=title,
            severity=severity.value,
            category=category,
        )

        # Send Slack notification for HIGH and CRITICAL alerts
        if notify_slack and severity in (RiskLevel.CRITICAL, RiskLevel.HIGH):
            try:
                slack_ts = await self.slack.send_alert(
                    title=title,
                    description=description,
                    severity=severity.value,
                    endpoint_path=endpoint_id,
                    details=evidence,
                )
                if slack_ts:
                    alert.slack_notified = True
                    alert.slack_message_ts = slack_ts
            except Exception as e:
                logger.error("slack_notification_failed", alert_id=alert.id, error=str(e))

        return alert

    async def update_alert_status(
        self,
        alert_id: str,
        new_status: AlertStatus,
        acknowledged_by: Optional[str] = None,
    ) -> Optional[Alert]:
        """
        Update the status of an alert.

        Args:
            alert_id: UUID of the alert.
            new_status: New status to set.
            acknowledged_by: Username acknowledging the alert.

        Returns:
            Updated Alert instance, or None if not found.
        """
        result = await self.db.execute(select(Alert).where(Alert.id == alert_id))
        alert = result.scalar_one_or_none()

        if not alert:
            return None

        alert.status = new_status
        alert.updated_at = datetime.now(timezone.utc)

        if acknowledged_by:
            alert.acknowledged_by = acknowledged_by

        if new_status == AlertStatus.RESOLVED:
            alert.resolved_at = datetime.now(timezone.utc)

        logger.info(
            "alert_status_updated",
            alert_id=alert_id,
            new_status=new_status.value,
        )
        return alert

    async def get_alert_statistics(self) -> dict:
        """
        Get alert statistics across the system.

        Returns:
            Dictionary with alert counts by status and severity.
        """
        by_status = {}
        for status in AlertStatus:
            count = (await self.db.execute(
                select(func.count()).select_from(Alert).where(Alert.status == status.value)
            )).scalar() or 0
            by_status[status.value] = count

        by_severity = {}
        for level in RiskLevel:
            count = (await self.db.execute(
                select(func.count()).select_from(Alert).where(
                    Alert.severity == level.value,
                    Alert.status == AlertStatus.OPEN.value,
                )
            )).scalar() or 0
            by_severity[level.value] = count

        return {
            "by_status": by_status,
            "by_severity": by_severity,
            "total_open": by_status.get("OPEN", 0),
            "total_resolved": by_status.get("RESOLVED", 0),
        }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.get("", response_model=list[AlertResponse])
async def list_alerts(
    status: Optional[str] = Query(None, description="Filter by status"),
    severity: Optional[str] = Query(None, description="Filter by severity"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: AsyncSession = Depends(get_db_session),
):
    """List security alerts with optional filters."""
    query = select(Alert).order_by(Alert.created_at.desc())

    if status:
        query = query.where(Alert.status == status)
    if severity:
        query = query.where(Alert.severity == severity)

    query = query.limit(limit).offset(offset)
    result = await db.execute(query)
    alerts = result.scalars().all()

    return [
        AlertResponse(
            id=a.id,
            title=a.title,
            description=a.description,
            severity=a.severity,
            status=a.status,
            category=a.category,
            endpoint_id=a.endpoint_id,
            evidence=a.evidence,
            remediation_steps=a.remediation_steps,
            created_at=a.created_at.isoformat() if a.created_at else "",
            updated_at=a.updated_at.isoformat() if a.updated_at else "",
        )
        for a in alerts
    ]


@router.post("", response_model=AlertResponse)
async def create_alert(
    request: CreateAlertRequest,
    db: AsyncSession = Depends(get_db_session),
):
    """Create a new security alert manually."""
    system = AlertSystem(db)
    alert = await system.create_alert(
        title=request.title,
        description=request.description,
        severity=RiskLevel(request.severity),
        category=request.category,
        endpoint_id=request.endpoint_id,
        notify_slack=request.notify_slack,
    )

    return AlertResponse(
        id=alert.id,
        title=alert.title,
        description=alert.description,
        severity=alert.severity,
        status=alert.status,
        category=alert.category,
        endpoint_id=alert.endpoint_id,
        evidence=alert.evidence,
        remediation_steps=alert.remediation_steps,
        created_at=alert.created_at.isoformat() if alert.created_at else "",
        updated_at=alert.updated_at.isoformat() if alert.updated_at else "",
    )


@router.patch("/{alert_id}", response_model=AlertResponse)
async def update_alert(
    alert_id: str,
    request: UpdateAlertRequest,
    db: AsyncSession = Depends(get_db_session),
):
    """Update an alert's status."""
    system = AlertSystem(db)
    alert = await system.update_alert_status(
        alert_id=alert_id,
        new_status=AlertStatus(request.status),
        acknowledged_by=request.acknowledged_by,
    )

    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")

    return AlertResponse(
        id=alert.id,
        title=alert.title,
        description=alert.description,
        severity=alert.severity,
        status=alert.status,
        category=alert.category,
        endpoint_id=alert.endpoint_id,
        evidence=alert.evidence,
        remediation_steps=alert.remediation_steps,
        created_at=alert.created_at.isoformat() if alert.created_at else "",
        updated_at=alert.updated_at.isoformat() if alert.updated_at else "",
    )


@router.get("/stats")
async def get_alert_stats(db: AsyncSession = Depends(get_db_session)):
    """Get alert statistics."""
    system = AlertSystem(db)
    return await system.get_alert_statistics()
