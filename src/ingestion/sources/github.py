"""GitHub provider using the public unauthenticated search API.

Rate limit: 10 requests/minute unauthenticated. Sufficient for agentic use.
"""

from __future__ import annotations

import logging

import requests

from src.ingestion.sources.base import SourceProvider, SourceResult

logger = logging.getLogger(__name__)

GITHUB_SEARCH = "https://api.github.com/search/repositories"


class GitHubProvider(SourceProvider):
    name = "github"
    description = "Open-source repositories, code, and READMEs from GitHub"

    def search(self, query: str, max_results: int = 3) -> list[SourceResult]:
        try:
            params = {"q": query, "sort": "stars", "order": "desc", "per_page": max_results}
            headers = {"Accept": "application/vnd.github+json"}
            resp = requests.get(GITHUB_SEARCH, params=params, headers=headers, timeout=15)
            resp.raise_for_status()
            data = resp.json()

            results = []
            for repo in data.get("items", [])[:max_results]:
                description = repo.get("description") or ""
                name = repo.get("full_name", "")
                language = repo.get("language") or "Unknown"
                stars = repo.get("stargazers_count", 0)

                readme_content = self._fetch_readme(name)

                content_parts = [
                    f"Repository: {name}",
                    f"Language: {language} | Stars: {stars}",
                    f"Description: {description}" if description else "",
                ]
                if readme_content:
                    content_parts.append(f"\nREADME:\n{readme_content[:5000]}")

                results.append(
                    SourceResult(
                        name=self.name,
                        url=repo.get("html_url", ""),
                        title=name,
                        content="\n".join(filter(None, content_parts)),
                        snippet=description[:200],
                        source_type="code_repository",
                    )
                )
            return results
        except Exception as exc:
            logger.warning("GitHub search failed for '%s': %s", query, exc)
            return []

    @staticmethod
    def _fetch_readme(full_name: str) -> str:
        try:
            url = f"https://api.github.com/repos/{full_name}/readme"
            headers = {"Accept": "application/vnd.github.raw"}
            resp = requests.get(url, headers=headers, timeout=10)
            if resp.status_code == 200:
                return resp.text
        except Exception:
            pass
        return ""
