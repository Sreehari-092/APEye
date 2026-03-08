"""
Slack Tool Module
=================

Slack integration for alert notifications and team communication.
Sends structured messages for security alerts, risk updates,
and anomaly notifications to designated Slack channels.

Architecture:
    Alert/Event → SlackTool → formatted Slack message → Slack API
"""

from typing import Optional

import structlog
from config import get_settings

logger = structlog.get_logger(__name__)
settings = get_settings()


# Severity-to-color mapping for Slack attachments
SEVERITY_COLORS = {
    "CRITICAL": "#FF0000",
    "HIGH": "#FF6600",
    "MEDIUM": "#FFCC00",
    "LOW": "#00CC00",
    "INFO": "#0066FF",
}

SEVERITY_EMOJI = {
    "CRITICAL": "🚨",
    "HIGH": "🔴",
    "MEDIUM": "🟡",
    "LOW": "🟢",
    "INFO": "ℹ️",
}


class SlackTool:
    """
    Slack notification service for the API Digital Twin Platform.

    Sends formatted alert messages, risk summaries, and status updates
    to configured Slack channels.
    """

    def __init__(
        self,
        token: Optional[str] = None,
        channel: Optional[str] = None,
    ):
        """
        Initialize the Slack tool.

        Args:
            token: Slack bot OAuth token. Defaults to config value.
            channel: Default channel for messages. Defaults to config value.
        """
        self.token = token or settings.integrations.SLACK_BOT_TOKEN
        self.channel = channel or settings.integrations.SLACK_CHANNEL
        self._client = None

    def _get_client(self):
        """Lazy-initialize the Slack WebClient."""
        if self._client is None:
            if not self.token:
                raise ValueError("Slack bot token not configured. Set SLACK_BOT_TOKEN in environment.")
            from slack_sdk import WebClient
            self._client = WebClient(token=self.token)
        return self._client

    async def send_alert(
        self,
        title: str,
        description: str,
        severity: str,
        endpoint_path: Optional[str] = None,
        details: Optional[dict] = None,
        channel: Optional[str] = None,
    ) -> Optional[str]:
        """
        Send a security alert notification to Slack.

        Args:
            title: Alert title.
            description: Alert description.
            severity: Severity level (CRITICAL, HIGH, MEDIUM, LOW, INFO).
            endpoint_path: Affected API endpoint path.
            details: Additional details dictionary.
            channel: Override target channel.

        Returns:
            Slack message timestamp (ts) for threading, or None on failure.
        """
        emoji = SEVERITY_EMOJI.get(severity, "⚠️")
        color = SEVERITY_COLORS.get(severity, "#808080")
        target_channel = channel or self.channel

        blocks = [
            {
                "type": "header",
                "text": {
                    "type": "plain_text",
                    "text": f"{emoji} {title}",
                },
            },
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": description,
                },
            },
            {
                "type": "section",
                "fields": [
                    {"type": "mrkdwn", "text": f"*Severity:*\n{severity}"},
                    {"type": "mrkdwn", "text": f"*Endpoint:*\n`{endpoint_path or 'N/A'}`"},
                ],
            },
        ]

        if details:
            detail_text = "\n".join(f"• *{k}:* {v}" for k, v in details.items())
            blocks.append({
                "type": "section",
                "text": {"type": "mrkdwn", "text": detail_text},
            })

        blocks.append({"type": "divider"})

        try:
            client = self._get_client()
            response = client.chat_postMessage(
                channel=target_channel,
                blocks=blocks,
                text=f"{emoji} {title}: {description}",  # Fallback text
            )

            logger.info(
                "slack_alert_sent",
                channel=target_channel,
                severity=severity,
                title=title,
            )
            return response.get("ts")

        except Exception as e:
            logger.error("slack_alert_failed", error=str(e), title=title)
            return None

    async def send_risk_summary(
        self,
        summary: dict,
        channel: Optional[str] = None,
    ) -> Optional[str]:
        """
        Send a risk summary report to Slack.

        Args:
            summary: Risk summary dictionary from RiskScorer.
            channel: Override target channel.

        Returns:
            Slack message timestamp or None.
        """
        target_channel = channel or self.channel
        distribution = summary.get("distribution", {})

        text_lines = [
            "📊 *API Risk Intelligence Report*",
            "",
            f"• Total endpoints assessed: *{summary.get('total_assessed', 0)}*",
            f"• Average risk score: *{summary.get('average_score', 0):.2f}*",
            "",
            "*Risk Distribution:*",
        ]
        for level, count in distribution.items():
            emoji = SEVERITY_EMOJI.get(level, "•")
            text_lines.append(f"  {emoji} {level}: *{count}*")

        blocks = [
            {
                "type": "section",
                "text": {"type": "mrkdwn", "text": "\n".join(text_lines)},
            },
            {"type": "divider"},
        ]

        try:
            client = self._get_client()
            response = client.chat_postMessage(
                channel=target_channel,
                blocks=blocks,
                text="API Risk Intelligence Report",
            )
            logger.info("slack_risk_summary_sent", channel=target_channel)
            return response.get("ts")
        except Exception as e:
            logger.error("slack_risk_summary_failed", error=str(e))
            return None

    async def send_zombie_report(
        self,
        zombies: list[dict],
        channel: Optional[str] = None,
    ) -> Optional[str]:
        """
        Send a zombie API detection report to Slack.

        Args:
            zombies: List of zombie classification dictionaries.
            channel: Override target channel.

        Returns:
            Slack message timestamp or None.
        """
        target_channel = channel or self.channel

        text_lines = [
            f"🧟 *Zombie API Report — {len(zombies)} detected*",
            "",
        ]
        for zombie in zombies[:10]:  # Limit to 10 in notification
            text_lines.append(
                f"• `{zombie.get('endpoint_id', 'unknown')[:8]}` — "
                f"inactive {zombie.get('days_inactive', '?')} days "
                f"(score: {zombie.get('zombie_score', 0):.2f})"
            )

        if len(zombies) > 10:
            text_lines.append(f"\n_...and {len(zombies) - 10} more_")

        blocks = [
            {
                "type": "section",
                "text": {"type": "mrkdwn", "text": "\n".join(text_lines)},
            },
            {"type": "divider"},
        ]

        try:
            client = self._get_client()
            response = client.chat_postMessage(
                channel=target_channel,
                blocks=blocks,
                text=f"Zombie API Report — {len(zombies)} detected",
            )
            logger.info("slack_zombie_report_sent", count=len(zombies))
            return response.get("ts")
        except Exception as e:
            logger.error("slack_zombie_report_failed", error=str(e))
            return None
