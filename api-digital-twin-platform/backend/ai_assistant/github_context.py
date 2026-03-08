"""
GitHub Context Provider
========================

Async GitHub REST API client that fetches real-time repository data
for the chatbot. Uses httpx for native async support.

This is the chatbot's **source of truth** — every answer must be
grounded in data returned by these methods. No hallucination.

Architecture:
    User Question → Chatbot → GitHubContext → GitHub REST API → Raw Data → LLM → Answer

Supported data:
    - Commits (recent, by author, by file, by date)
    - Contributors / Collaborators
    - Pull Requests (open, closed, merged)
    - Issues
    - Repository metadata
    - File changes per commit (which APIs were modified)
    - Branches
"""

from datetime import datetime, timezone
from typing import Optional

import httpx
import structlog

from config import get_settings

logger = structlog.get_logger(__name__)
settings = get_settings()

GITHUB_API = "https://api.github.com"


class GitHubContext:
    """
    Async GitHub REST API client for chatbot context.

    Every method returns structured data from the GitHub API.
    The chatbot uses this data to answer user questions accurately.
    """

    def __init__(self, token: Optional[str] = None, repo: Optional[str] = None):
        """
        Initialize the GitHub context provider.

        Args:
            token: GitHub personal access token (classic or fine-grained).
            repo: Repository in 'owner/repo' format.
        """
        self.token = token or settings.integrations.GITHUB_TOKEN
        self.repo = repo or settings.integrations.GITHUB_REPO
        self._headers = {}
        if self.token:
            self._headers["Authorization"] = f"Bearer {self.token}"
        self._headers["Accept"] = "application/vnd.github+json"
        self._headers["X-GitHub-Api-Version"] = "2022-11-28"

    @property
    def is_configured(self) -> bool:
        """Check if GitHub integration is properly configured."""
        return bool(self.token and self.repo)

    async def _get(self, path: str, params: Optional[dict] = None) -> dict | list | None:
        """Make an authenticated GET request to the GitHub API."""
        url = f"{GITHUB_API}{path}"
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.get(url, headers=self._headers, params=params)
                if resp.status_code == 200:
                    return resp.json()
                elif resp.status_code == 404:
                    logger.warning("github_resource_not_found", path=path)
                    return None
                else:
                    logger.error("github_api_error", status=resp.status_code, path=path, body=resp.text[:200])
                    return None
        except Exception as e:
            logger.error("github_request_failed", path=path, error=str(e))
            return None

    # ------------------------------------------------------------------
    # Repository Info
    # ------------------------------------------------------------------

    async def get_repo_info(self) -> dict:
        """Fetch general repository information."""
        data = await self._get(f"/repos/{self.repo}")
        if not data:
            return {"error": "Could not fetch repository info"}
        return {
            "name": data.get("name"),
            "full_name": data.get("full_name"),
            "description": data.get("description"),
            "language": data.get("language"),
            "stars": data.get("stargazers_count"),
            "forks": data.get("forks_count"),
            "open_issues": data.get("open_issues_count"),
            "default_branch": data.get("default_branch"),
            "visibility": data.get("visibility"),
            "created_at": data.get("created_at"),
            "last_push": data.get("pushed_at"),
            "topics": data.get("topics", []),
            "url": data.get("html_url"),
        }

    # ------------------------------------------------------------------
    # Commits
    # ------------------------------------------------------------------

    async def get_recent_commits(self, limit: int = 10, author: Optional[str] = None) -> list[dict]:
        """
        Fetch recent commits, optionally filtered by author.

        Args:
            limit: Number of commits to fetch (max 100).
            author: Filter by author GitHub username.
        """
        params = {"per_page": min(limit, 100)}
        if author:
            params["author"] = author
        data = await self._get(f"/repos/{self.repo}/commits", params=params)
        if not data:
            return []
        return [
            {
                "sha": c["sha"][:8],
                "full_sha": c["sha"],
                "message": c["commit"]["message"].split("\n")[0],
                "full_message": c["commit"]["message"],
                "author_name": c["commit"]["author"]["name"],
                "author_login": c.get("author", {}).get("login", "unknown") if c.get("author") else "unknown",
                "author_avatar": c.get("author", {}).get("avatar_url") if c.get("author") else None,
                "date": c["commit"]["author"]["date"],
                "url": c["html_url"],
            }
            for c in data
        ]

    async def get_commit_detail(self, sha: str) -> dict:
        """
        Get full detail of a specific commit including changed files.

        Args:
            sha: Full or short SHA of the commit.
        """
        data = await self._get(f"/repos/{self.repo}/commits/{sha}")
        if not data:
            return {"error": f"Could not fetch commit {sha}"}

        files_changed = [
            {
                "filename": f["filename"],
                "status": f["status"],  # added, modified, removed, renamed
                "additions": f["additions"],
                "deletions": f["deletions"],
                "changes": f["changes"],
                "patch_preview": f.get("patch", "")[:300],
            }
            for f in data.get("files", [])
        ]

        return {
            "sha": data["sha"][:8],
            "message": data["commit"]["message"],
            "author_name": data["commit"]["author"]["name"],
            "author_login": data.get("author", {}).get("login", "unknown") if data.get("author") else "unknown",
            "date": data["commit"]["author"]["date"],
            "stats": {
                "total": data.get("stats", {}).get("total", 0),
                "additions": data.get("stats", {}).get("additions", 0),
                "deletions": data.get("stats", {}).get("deletions", 0),
            },
            "files_changed": files_changed,
            "total_files": len(files_changed),
            "url": data["html_url"],
        }

    async def get_last_commit(self) -> dict:
        """Get the most recent commit with full file details."""
        commits = await self.get_recent_commits(limit=1)
        if not commits:
            return {"error": "No commits found"}
        return await self.get_commit_detail(commits[0]["full_sha"])

    # ------------------------------------------------------------------
    # Contributors / Collaborators
    # ------------------------------------------------------------------

    async def get_contributors(self) -> list[dict]:
        """Fetch all repository contributors with commit counts."""
        data = await self._get(f"/repos/{self.repo}/contributors", params={"per_page": 100})
        if not data:
            return []
        return [
            {
                "login": c["login"],
                "contributions": c["contributions"],
                "avatar_url": c["avatar_url"],
                "profile_url": c["html_url"],
                "type": c["type"],  # User, Bot
            }
            for c in data
        ]

    async def get_collaborators(self) -> list[dict]:
        """Fetch repository collaborators (requires push access)."""
        data = await self._get(f"/repos/{self.repo}/collaborators", params={"per_page": 100})
        if not data:
            return []
        return [
            {
                "login": c["login"],
                "role": c.get("role_name", "unknown"),
                "avatar_url": c["avatar_url"],
                "profile_url": c["html_url"],
            }
            for c in data
        ]

    # ------------------------------------------------------------------
    # Pull Requests
    # ------------------------------------------------------------------

    async def get_pull_requests(self, state: str = "all", limit: int = 10) -> list[dict]:
        """
        Fetch pull requests.

        Args:
            state: 'open', 'closed', or 'all'.
            limit: Number of PRs to fetch.
        """
        data = await self._get(
            f"/repos/{self.repo}/pulls",
            params={"state": state, "per_page": min(limit, 100), "sort": "updated", "direction": "desc"},
        )
        if not data:
            return []
        return [
            {
                "number": pr["number"],
                "title": pr["title"],
                "state": pr["state"],
                "author": pr["user"]["login"] if pr.get("user") else "unknown",
                "created_at": pr["created_at"],
                "updated_at": pr["updated_at"],
                "merged_at": pr.get("merged_at"),
                "url": pr["html_url"],
                "labels": [l["name"] for l in pr.get("labels", [])],
                "draft": pr.get("draft", False),
            }
            for pr in data
        ]

    # ------------------------------------------------------------------
    # Issues
    # ------------------------------------------------------------------

    async def get_issues(self, state: str = "open", limit: int = 10) -> list[dict]:
        """Fetch repository issues."""
        data = await self._get(
            f"/repos/{self.repo}/issues",
            params={"state": state, "per_page": min(limit, 100), "sort": "updated", "direction": "desc"},
        )
        if not data:
            return []
        # Filter out PRs (GitHub returns PRs in the issues endpoint)
        return [
            {
                "number": i["number"],
                "title": i["title"],
                "state": i["state"],
                "author": i["user"]["login"] if i.get("user") else "unknown",
                "created_at": i["created_at"],
                "labels": [l["name"] for l in i.get("labels", [])],
                "comments": i.get("comments", 0),
                "url": i["html_url"],
            }
            for i in data
            if "pull_request" not in i
        ]

    # ------------------------------------------------------------------
    # Branches
    # ------------------------------------------------------------------

    async def get_branches(self) -> list[dict]:
        """Fetch repository branches."""
        data = await self._get(f"/repos/{self.repo}/branches", params={"per_page": 100})
        if not data:
            return []
        return [
            {
                "name": b["name"],
                "sha": b["commit"]["sha"][:8],
                "protected": b.get("protected", False),
            }
            for b in data
        ]

    # ------------------------------------------------------------------
    # Files changed in recent commits (API-focused)
    # ------------------------------------------------------------------

    async def get_recently_modified_files(self, limit: int = 5) -> list[dict]:
        """
        Get files modified in the last N commits.

        Useful for answering "which APIs were modified recently?"
        """
        commits = await self.get_recent_commits(limit=limit)
        all_files = []
        seen = set()

        for commit in commits:
            detail = await self.get_commit_detail(commit["full_sha"])
            for f in detail.get("files_changed", []):
                key = f["filename"]
                if key not in seen:
                    seen.add(key)
                    all_files.append({
                        "filename": f["filename"],
                        "status": f["status"],
                        "last_modified_by": commit["author_name"],
                        "last_modified_at": commit["date"],
                        "commit_sha": commit["sha"],
                        "commit_message": commit["message"],
                    })

        return all_files

    async def get_api_files_modified_in_commit(self, sha: str) -> list[dict]:
        """
        Get API-related files modified in a specific commit.

        Filters for files that look API-related (routes, endpoints, controllers,
        OpenAPI specs, etc.).
        """
        detail = await self.get_commit_detail(sha)
        api_keywords = [
            "route", "endpoint", "controller", "api", "handler",
            "openapi", "swagger", "schema", "model", "view",
        ]
        api_files = []
        for f in detail.get("files_changed", []):
            name_lower = f["filename"].lower()
            if any(kw in name_lower for kw in api_keywords):
                api_files.append(f)

        return api_files or detail.get("files_changed", [])  # Fallback to all files

    # ------------------------------------------------------------------
    # Aggregated Context for Chat
    # ------------------------------------------------------------------

    async def get_full_context(self) -> dict:
        """
        Get a comprehensive snapshot of the repository for the chatbot.

        Combines repo info, recent activity, and team data into
        a single context object that the LLM can reference.
        """
        repo_info = await self.get_repo_info()
        commits = await self.get_recent_commits(limit=5)
        contributors = await self.get_contributors()
        prs = await self.get_pull_requests(state="open", limit=5)
        issues = await self.get_issues(state="open", limit=5)
        branches = await self.get_branches()

        return {
            "repository": repo_info,
            "recent_commits": commits,
            "contributors": contributors,
            "open_pull_requests": prs,
            "open_issues": issues,
            "branches": branches,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
        }
