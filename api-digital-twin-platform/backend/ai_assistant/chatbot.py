"""
Chatbot Module
===============

GitHub-connected AI chatbot for the API Digital Twin Platform.
Answers user questions by fetching REAL data from GitHub and
using an LLM to format the response naturally.

Architecture:
    User Message
        → Intent Classifier (regex + keyword matching)
        → GitHub Data Fetcher (real API calls)
        → LLM Response Generator (Gemini Flash / Ollama / Template fallback)
        → Grounded Answer

Design Principles:
    1. NEVER hallucinate — every answer backed by GitHub API data
    2. If no data available, say so explicitly
    3. LLM only formats/summarizes — never invents facts
    4. Works without LLM (template fallback mode)

Supported LLM Backends:
    - Google Gemini 2.0 Flash (FREE: 15 RPM, 1M tokens/day)
    - Ollama local models (Mistral 7B, Llama 3 8B)
    - Template fallback (no LLM needed)
"""

import json
import re
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

import httpx
import structlog

from config import get_settings
from ai_assistant.github_context import GitHubContext

logger = structlog.get_logger(__name__)
settings = get_settings()


# ---------------------------------------------------------------------------
# Intent Classification
# ---------------------------------------------------------------------------

class ChatIntent(str, Enum):
    """Supported chat intents mapped to GitHub data sources."""
    LAST_COMMIT = "last_commit"
    RECENT_COMMITS = "recent_commits"
    COMMIT_DETAIL = "commit_detail"
    WHO_COMMITTED = "who_committed"
    CONTRIBUTORS = "contributors"
    COLLABORATORS = "collaborators"
    MODIFIED_FILES = "modified_files"
    MODIFIED_APIS = "modified_apis"
    PULL_REQUESTS = "pull_requests"
    ISSUES = "issues"
    BRANCHES = "branches"
    REPO_INFO = "repo_info"
    PROJECT_OVERVIEW = "project_overview"
    UNKNOWN = "unknown"


# Intent patterns: (regex, intent, description)
INTENT_PATTERNS = [
    # Commits
    (r"(last|latest|most recent|newest)\s*(commit|push|change)", ChatIntent.LAST_COMMIT, "Last commit info"),
    (r"(recent|latest)\s*(commits|changes|pushes)", ChatIntent.RECENT_COMMITS, "Recent commits"),
    (r"(commit|sha)\s+([a-f0-9]{6,40})", ChatIntent.COMMIT_DETAIL, "Specific commit detail"),
    (r"who\s+(made|authored|pushed|committed|wrote)", ChatIntent.WHO_COMMITTED, "Who committed"),
    (r"(who|what).*(commit|push|change)", ChatIntent.WHO_COMMITTED, "Commit authorship"),

    # Team
    (r"(who|members|team|people|contributors|collaborators)\s*(are|in|on|of|included)", ChatIntent.CONTRIBUTORS, "Team members"),
    (r"(contributors|contribut)", ChatIntent.CONTRIBUTORS, "Contributors"),
    (r"(collaborators|collab)", ChatIntent.COLLABORATORS, "Collaborators"),
    (r"(members|team|people|who)\s*(work|involved)", ChatIntent.CONTRIBUTORS, "Team members"),

    # Files & APIs
    (r"(which|what)\s*(api|endpoint|route|file).*modified", ChatIntent.MODIFIED_APIS, "Modified APIs"),
    (r"(modified|changed|updated|edited)\s*(api|endpoint|route|file)", ChatIntent.MODIFIED_APIS, "Modified APIs"),
    (r"(files?|code)\s*(changed|modified|updated|touched)", ChatIntent.MODIFIED_FILES, "Modified files"),
    (r"what\s*(was|were|got)\s*(changed|modified|updated)", ChatIntent.MODIFIED_FILES, "Changed files"),

    # PRs & Issues
    (r"(pull request|pr|merge request)", ChatIntent.PULL_REQUESTS, "Pull requests"),
    (r"(issue|bug|ticket|task)s?", ChatIntent.ISSUES, "Issues"),

    # Repository
    (r"(branch|branches)", ChatIntent.BRANCHES, "Branches"),
    (r"(repo|repository)\s*(info|detail|about|overview)", ChatIntent.REPO_INFO, "Repository info"),
    (r"(project|overview|about|what is|describe|tell me about)", ChatIntent.PROJECT_OVERVIEW, "Project overview"),
]


def classify_intent(message: str) -> tuple[ChatIntent, Optional[str]]:
    """
    Classify the user's message into a chat intent.

    Args:
        message: User's natural language question.

    Returns:
        Tuple of (intent, optional extracted parameter like SHA).
    """
    msg_lower = message.lower().strip()

    for pattern, intent, _ in INTENT_PATTERNS:
        match = re.search(pattern, msg_lower)
        if match:
            # Extract SHA for commit detail queries
            if intent == ChatIntent.COMMIT_DETAIL:
                sha_match = re.search(r"([a-f0-9]{6,40})", msg_lower)
                return intent, sha_match.group(1) if sha_match else None
            return intent, None

    return ChatIntent.UNKNOWN, None


# ---------------------------------------------------------------------------
# LLM Backend
# ---------------------------------------------------------------------------

async def _call_gemini(system_prompt: str, user_prompt: str) -> Optional[str]:
    """
    Call Google Gemini Flash API for response generation.

    Uses the FREE tier: 15 RPM, 1M tokens/day.

    Args:
        system_prompt: System instructions for the LLM.
        user_prompt: User message + data context.

    Returns:
        LLM response text, or None on failure.
    """
    api_key = settings.ai.GOOGLE_API_KEY
    if not api_key:
        return None

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key}"

    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": f"{system_prompt}\n\n{user_prompt}"}],
            }
        ],
        "generationConfig": {
            "temperature": 0.3,
            "maxOutputTokens": 1024,
            "topP": 0.8,
        },
    }

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(url, json=payload)
            if resp.status_code == 200:
                data = resp.json()
                candidates = data.get("candidates", [])
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    if parts:
                        return parts[0].get("text", "")
            else:
                logger.warning("gemini_api_error", status=resp.status_code, body=resp.text[:300])
                return None
    except Exception as e:
        logger.error("gemini_request_failed", error=str(e))
        return None


async def _call_ollama(system_prompt: str, user_prompt: str, model: str = "mistral") -> Optional[str]:
    """
    Call Ollama local LLM for response generation.

    Requires Ollama running locally (ollama serve).

    Args:
        system_prompt: System instructions.
        user_prompt: User message + data.
        model: Ollama model name (mistral, llama3, etc.).

    Returns:
        LLM response text, or None on failure.
    """
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": model,
                    "prompt": f"{system_prompt}\n\n{user_prompt}",
                    "stream": False,
                    "options": {"temperature": 0.3},
                },
            )
            if resp.status_code == 200:
                return resp.json().get("response", "")
            return None
    except Exception:
        return None


def _template_response(intent: ChatIntent, data: dict | list) -> str:
    """
    Generate a structured response without an LLM (template fallback).

    Used when no LLM API key is configured.

    Args:
        intent: Classified intent.
        data: GitHub data to format.

    Returns:
        Formatted response string.
    """
    if isinstance(data, dict) and "error" in data:
        return f"⚠️ {data['error']}"

    if intent == ChatIntent.LAST_COMMIT:
        if isinstance(data, dict):
            files_list = "\n".join(f"  • `{f['filename']}` ({f['status']}, +{f['additions']}/-{f['deletions']})"
                                   for f in data.get("files_changed", [])[:10])
            return (
                f"📝 **Last Commit**\n\n"
                f"**Author:** {data.get('author_name')} (@{data.get('author_login')})\n"
                f"**Date:** {data.get('date')}\n"
                f"**Message:** {data.get('message')}\n"
                f"**Changes:** {data.get('stats', {}).get('total', 0)} changes "
                f"(+{data.get('stats', {}).get('additions', 0)}/-{data.get('stats', {}).get('deletions', 0)})\n"
                f"**Files ({data.get('total_files', 0)}):**\n{files_list}\n"
                f"🔗 [View on GitHub]({data.get('url', '')})"
            )

    if intent in (ChatIntent.RECENT_COMMITS, ChatIntent.WHO_COMMITTED):
        if isinstance(data, list):
            commits = "\n".join(
                f"  • `{c['sha']}` — {c['message']} (by **{c['author_name']}**, {c['date'][:10]})"
                for c in data[:10]
            )
            return f"📋 **Recent Commits**\n\n{commits}"

    if intent in (ChatIntent.CONTRIBUTORS, ChatIntent.COLLABORATORS):
        if isinstance(data, list):
            members = "\n".join(
                f"  • **@{m['login']}** — {m.get('contributions', '?')} contributions"
                for m in data
            )
            return f"👥 **Project Members** ({len(data)} total)\n\n{members}"

    if intent in (ChatIntent.MODIFIED_FILES, ChatIntent.MODIFIED_APIS):
        if isinstance(data, list):
            files = "\n".join(
                f"  • `{f['filename']}` — {f.get('status', 'modified')} by {f.get('last_modified_by', '?')} ({f.get('commit_sha', '')[:8]})"
                for f in data[:15]
            )
            label = "API Files" if intent == ChatIntent.MODIFIED_APIS else "Files"
            return f"📁 **Recently Modified {label}** ({len(data)} total)\n\n{files}"

    if intent == ChatIntent.PULL_REQUESTS:
        if isinstance(data, list):
            prs = "\n".join(
                f"  • #{pr['number']} — **{pr['title']}** (by @{pr['author']}, {pr['state']})"
                for pr in data[:10]
            )
            return f"🔀 **Pull Requests**\n\n{prs}" if prs else "No pull requests found."

    if intent == ChatIntent.ISSUES:
        if isinstance(data, list):
            issues = "\n".join(
                f"  • #{i['number']} — **{i['title']}** (by @{i['author']}, {i['comments']} comments)"
                for i in data[:10]
            )
            return f"🐛 **Issues**\n\n{issues}" if issues else "No open issues found."

    if intent == ChatIntent.BRANCHES:
        if isinstance(data, list):
            branches = "\n".join(
                f"  • `{b['name']}` {'🔒' if b.get('protected') else ''} (latest: {b['sha']})"
                for b in data
            )
            return f"🌿 **Branches** ({len(data)} total)\n\n{branches}"

    if intent in (ChatIntent.REPO_INFO, ChatIntent.PROJECT_OVERVIEW):
        if isinstance(data, dict):
            return (
                f"📦 **Repository: {data.get('full_name', '?')}**\n\n"
                f"**Description:** {data.get('description', 'N/A')}\n"
                f"**Language:** {data.get('language', 'N/A')}\n"
                f"**Stars:** {data.get('stars', 0)} | **Forks:** {data.get('forks', 0)}\n"
                f"**Open Issues:** {data.get('open_issues', 0)}\n"
                f"**Default Branch:** {data.get('default_branch', 'main')}\n"
                f"**Visibility:** {data.get('visibility', '?')}\n"
                f"**Last Push:** {data.get('last_push', '?')}\n"
                f"**Topics:** {', '.join(data.get('topics', [])) or 'None'}\n"
                f"🔗 [View on GitHub]({data.get('url', '')})"
            )

    # Fallback: pretty-print the data
    return f"📊 Here's the data I found:\n\n```json\n{json.dumps(data, indent=2, default=str)[:2000]}\n```"


# ---------------------------------------------------------------------------
# Main Chatbot Engine
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are the AI assistant for the API Digital Twin Platform — a cybersecurity and API observability tool.

Your role is to answer questions about the GitHub repository, project activity, and team members.

CRITICAL RULES:
1. ONLY answer using the GitHub data provided below. NEVER make up information.
2. If the data doesn't contain the answer, say "I don't have that information from GitHub."
3. Be concise but informative. Use markdown formatting.
4. When listing files, highlight API-related files (routes, endpoints, controllers, schemas).
5. Include relevant links when available.
6. If asked about something outside GitHub data, politely redirect to what you CAN answer.

You have access to real-time data from the GitHub repository. The user is a platform manager/developer who needs quick context about project activity."""


class Chatbot:
    """
    GitHub-connected chatbot for the API Digital Twin Platform.

    Answers questions by:
    1. Classifying the user's intent
    2. Fetching real data from GitHub API
    3. Using an LLM to generate a natural language response
    4. Falling back to templates if no LLM is configured
    """

    def __init__(
        self,
        github_token: Optional[str] = None,
        github_repo: Optional[str] = None,
        llm_backend: str = "auto",
    ):
        """
        Initialize the chatbot.

        Args:
            github_token: GitHub personal access token.
            github_repo: Repository in 'owner/repo' format.
            llm_backend: 'gemini', 'ollama', 'template', or 'auto' (try in order).
        """
        self.github = GitHubContext(token=github_token, repo=github_repo)
        self.llm_backend = llm_backend
        self._conversation_history: list[dict] = []

    @property
    def is_configured(self) -> bool:
        """Check if the chatbot has a valid GitHub connection."""
        return self.github.is_configured

    async def chat(self, message: str) -> dict:
        """
        Process a user message and return a response.

        Args:
            message: User's natural language question.

        Returns:
            Dict with 'response', 'intent', 'data_source', 'timestamp'.
        """
        timestamp = datetime.now(timezone.utc).isoformat()

        # Check GitHub configuration
        if not self.is_configured:
            return {
                "response": (
                    "⚠️ **GitHub is not configured.** "
                    "Please set `GITHUB_TOKEN` and `GITHUB_REPO` in your environment to enable the chatbot.\n\n"
                    "Example:\n```\nGITHUB_TOKEN=ghp_your_token_here\nGITHUB_REPO=owner/repo\n```"
                ),
                "intent": "not_configured",
                "data_source": None,
                "timestamp": timestamp,
            }

        # Step 1: Classify intent
        intent, param = classify_intent(message)
        logger.info("chat_intent_classified", intent=intent.value, message=message[:100])

        # Step 2: Fetch relevant GitHub data
        data = await self._fetch_data(intent, param)

        # Step 3: Generate response
        response = await self._generate_response(intent, message, data)

        # Track conversation
        self._conversation_history.append({"role": "user", "content": message})
        self._conversation_history.append({"role": "assistant", "content": response})

        # Keep only last 20 messages
        if len(self._conversation_history) > 20:
            self._conversation_history = self._conversation_history[-20:]

        return {
            "response": response,
            "intent": intent.value,
            "data_source": f"github:{self.github.repo}",
            "timestamp": timestamp,
        }

    async def _fetch_data(self, intent: ChatIntent, param: Optional[str] = None) -> dict | list:
        """Fetch the appropriate GitHub data based on intent."""
        try:
            match intent:
                case ChatIntent.LAST_COMMIT:
                    return await self.github.get_last_commit()
                case ChatIntent.RECENT_COMMITS:
                    return await self.github.get_recent_commits(limit=10)
                case ChatIntent.COMMIT_DETAIL:
                    if param:
                        return await self.github.get_commit_detail(param)
                    return await self.github.get_last_commit()
                case ChatIntent.WHO_COMMITTED:
                    return await self.github.get_recent_commits(limit=5)
                case ChatIntent.CONTRIBUTORS:
                    return await self.github.get_contributors()
                case ChatIntent.COLLABORATORS:
                    return await self.github.get_collaborators()
                case ChatIntent.MODIFIED_FILES:
                    return await self.github.get_recently_modified_files(limit=3)
                case ChatIntent.MODIFIED_APIS:
                    last = await self.github.get_last_commit()
                    if isinstance(last, dict) and "full_sha" in last:
                        return await self.github.get_api_files_modified_in_commit(last["full_sha"])
                    elif isinstance(last, dict) and "sha" in last:
                        return await self.github.get_api_files_modified_in_commit(last["sha"])
                    return await self.github.get_recently_modified_files(limit=3)
                case ChatIntent.PULL_REQUESTS:
                    return await self.github.get_pull_requests(state="all", limit=10)
                case ChatIntent.ISSUES:
                    return await self.github.get_issues(state="open", limit=10)
                case ChatIntent.BRANCHES:
                    return await self.github.get_branches()
                case ChatIntent.REPO_INFO | ChatIntent.PROJECT_OVERVIEW:
                    return await self.github.get_repo_info()
                case ChatIntent.UNKNOWN:
                    return await self.github.get_full_context()
        except Exception as e:
            logger.error("github_data_fetch_failed", intent=intent.value, error=str(e))
            return {"error": f"Failed to fetch data from GitHub: {str(e)}"}

    async def _generate_response(self, intent: ChatIntent, message: str, data: dict | list) -> str:
        """Generate a natural language response using LLM or templates."""

        # Check for errors in data
        if isinstance(data, dict) and "error" in data:
            return f"⚠️ {data['error']}"

        # Build the data context for the LLM
        data_context = json.dumps(data, indent=2, default=str)
        if len(data_context) > 8000:
            data_context = data_context[:8000] + "\n... (truncated)"

        user_prompt = (
            f"User question: {message}\n\n"
            f"Intent: {intent.value}\n\n"
            f"GitHub Data (this is the ONLY source of truth — do not add any information not in this data):\n"
            f"```json\n{data_context}\n```\n\n"
            f"Generate a helpful, accurate response using ONLY the data above. "
            f"Use markdown formatting. Be concise."
        )

        # Try LLM backends in order
        llm_response = None

        if self.llm_backend in ("auto", "gemini"):
            llm_response = await _call_gemini(SYSTEM_PROMPT, user_prompt)
            if llm_response:
                return llm_response

        if self.llm_backend in ("auto", "ollama"):
            llm_response = await _call_ollama(SYSTEM_PROMPT, user_prompt)
            if llm_response:
                return llm_response

        # Template fallback (always works, no API key needed)
        return _template_response(intent, data)

    def get_conversation_history(self) -> list[dict]:
        """Return the conversation history."""
        return self._conversation_history

    def clear_history(self) -> None:
        """Clear the conversation history."""
        self._conversation_history.clear()

    @staticmethod
    def get_supported_questions() -> list[str]:
        """Return a list of example questions the chatbot can answer."""
        return [
            "Who made the last commit?",
            "Show me recent commits",
            "Which APIs were modified in the last commit?",
            "Who are the contributors to this project?",
            "What files were changed recently?",
            "Show me open pull requests",
            "Are there any open issues?",
            "What branches exist?",
            "Tell me about this repository",
            "Give me a project overview",
            "Show commit details for <sha>",
        ]
