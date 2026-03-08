"""
GitHub Tool Module
==================

Integration with GitHub API for repository intelligence.
Provides data about commits, contributors, code changes,
and API-related files for the AI assistant and dashboards.

Architecture:
    GitHub REST API → GitHubTool → structured project data
"""

from datetime import datetime
from typing import Optional

import structlog
from config import get_settings

logger = structlog.get_logger(__name__)
settings = get_settings()


class GitHubTool:
    """
    GitHub integration for repository analysis and intelligence.

    Provides:
        - Recent commit history
        - Contributor activity
        - File change tracking
        - API spec file monitoring
        - Pull request analysis
    """

    def __init__(self, token: Optional[str] = None, repo: Optional[str] = None):
        """
        Initialize the GitHub tool.

        Args:
            token: GitHub personal access token. Defaults to config value.
            repo: Repository in 'owner/repo' format. Defaults to config value.
        """
        self.token = token or settings.integrations.GITHUB_TOKEN
        self.repo = repo or settings.integrations.GITHUB_REPO
        self._client = None

    def _get_client(self):
        """Lazy-initialize the GitHub client."""
        if self._client is None:
            if not self.token:
                raise ValueError("GitHub token not configured. Set GITHUB_TOKEN in environment.")
            from github import Github
            self._client = Github(self.token)
        return self._client

    async def get_recent_commits(self, limit: int = 20) -> list[dict]:
        """
        Fetch recent commits from the repository.

        Args:
            limit: Maximum number of commits to return.

        Returns:
            List of commit summaries.
        """
        try:
            github = self._get_client()
            repo = github.get_repo(self.repo)
            commits = repo.get_commits()[:limit]

            return [
                {
                    "sha": commit.sha[:8],
                    "message": commit.commit.message.split("\n")[0],
                    "author": commit.commit.author.name,
                    "date": commit.commit.author.date.isoformat(),
                    "url": commit.html_url,
                    "files_changed": commit.stats.total if commit.stats else 0,
                }
                for commit in commits
            ]
        except Exception as e:
            logger.error("github_commits_fetch_failed", error=str(e))
            return []

    async def get_contributors(self) -> list[dict]:
        """
        Fetch repository contributors.

        Returns:
            List of contributor summaries.
        """
        try:
            github = self._get_client()
            repo = github.get_repo(self.repo)
            contributors = repo.get_contributors()

            return [
                {
                    "login": c.login,
                    "contributions": c.contributions,
                    "avatar_url": c.avatar_url,
                    "profile_url": c.html_url,
                }
                for c in contributors
            ]
        except Exception as e:
            logger.error("github_contributors_fetch_failed", error=str(e))
            return []

    async def get_recent_pull_requests(self, state: str = "all", limit: int = 10) -> list[dict]:
        """
        Fetch recent pull requests.

        Args:
            state: PR state filter ('open', 'closed', 'all').
            limit: Maximum number of PRs to return.

        Returns:
            List of PR summaries.
        """
        try:
            github = self._get_client()
            repo = github.get_repo(self.repo)
            pulls = repo.get_pulls(state=state, sort="updated", direction="desc")[:limit]

            return [
                {
                    "number": pr.number,
                    "title": pr.title,
                    "state": pr.state,
                    "author": pr.user.login if pr.user else "unknown",
                    "created_at": pr.created_at.isoformat(),
                    "updated_at": pr.updated_at.isoformat(),
                    "url": pr.html_url,
                    "mergeable": pr.mergeable,
                }
                for pr in pulls
            ]
        except Exception as e:
            logger.error("github_prs_fetch_failed", error=str(e))
            return []

    async def find_api_spec_files(self) -> list[dict]:
        """
        Search for API specification files in the repository.

        Looks for OpenAPI, Swagger, and other API definition files.

        Returns:
            List of found spec file details.
        """
        try:
            github = self._get_client()
            repo = github.get_repo(self.repo)

            spec_patterns = ["openapi", "swagger", "api-spec", "api_spec"]
            spec_extensions = [".yaml", ".yml", ".json"]

            found = []
            contents = repo.get_contents("")
            queue = list(contents)

            while queue:
                item = queue.pop(0)
                if item.type == "dir":
                    try:
                        queue.extend(repo.get_contents(item.path))
                    except Exception:
                        continue
                else:
                    name_lower = item.name.lower()
                    is_spec = any(p in name_lower for p in spec_patterns)
                    has_ext = any(name_lower.endswith(ext) for ext in spec_extensions)

                    if is_spec or (has_ext and "api" in item.path.lower()):
                        found.append({
                            "path": item.path,
                            "name": item.name,
                            "size": item.size,
                            "url": item.html_url,
                            "download_url": item.download_url,
                        })

            return found
        except Exception as e:
            logger.error("github_spec_search_failed", error=str(e))
            return []

    async def get_repo_info(self) -> dict:
        """
        Fetch general repository information.

        Returns:
            Repository metadata dictionary.
        """
        try:
            github = self._get_client()
            repo = github.get_repo(self.repo)

            return {
                "name": repo.name,
                "full_name": repo.full_name,
                "description": repo.description,
                "language": repo.language,
                "stars": repo.stargazers_count,
                "forks": repo.forks_count,
                "open_issues": repo.open_issues_count,
                "default_branch": repo.default_branch,
                "last_push": repo.pushed_at.isoformat() if repo.pushed_at else None,
                "url": repo.html_url,
            }
        except Exception as e:
            logger.error("github_repo_info_failed", error=str(e))
            return {}
