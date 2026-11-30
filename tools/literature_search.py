import time
import xml.etree.ElementTree as ET

import requests

from tools.base import ResearchTool
from agents.evidence_quality import deduplicate_sources, normalize_source


class LiteratureSearchTool(ResearchTool):
    """Search arXiv and fall back to OpenAlex when the primary provider fails."""

    ARXIV_URL = "https://export.arxiv.org/api/query"
    OPENALEX_URL = "https://api.openalex.org/works"
    MAX_QUERY_LENGTH = 2_000
    MAX_RESPONSE_BYTES = 5 * 1024 * 1024
    CONNECT_TIMEOUT_SECONDS = 5
    READ_TIMEOUT_SECONDS = 60
    MAX_ATTEMPTS = 3
    MAX_RETRY_AFTER_SECONDS = 30

    @property
    def name(self) -> str:
        return "literature_search"

    @property
    def description(self) -> str:
        return "Search scholarly literature using arXiv with OpenAlex fallback."

    def _request(self, url: str, params: dict, stream: bool = False):
        last_error = None
        for attempt in range(self.MAX_ATTEMPTS):
            try:
                response = requests.get(
                    url,
                    params=params,
                    headers={"User-Agent": "AURA Research Agent/1.0"},
                    timeout=(self.CONNECT_TIMEOUT_SECONDS, self.READ_TIMEOUT_SECONDS),
                    stream=stream,
                )
                if response.status_code == 429 or response.status_code >= 500:
                    retry_after = response.headers.get("Retry-After")
                    try:
                        delay = min(float(retry_after), self.MAX_RETRY_AFTER_SECONDS) if retry_after else 2 ** attempt
                    except (TypeError, ValueError):
                        delay = 2 ** attempt
                    response.close()
                    if attempt + 1 < self.MAX_ATTEMPTS:
                        time.sleep(max(0, delay))
                        continue
                response.raise_for_status()
                return response
            except requests.exceptions.RequestException as exc:
                last_error = exc
                if attempt + 1 < self.MAX_ATTEMPTS:
                    time.sleep(2 ** attempt)
        raise RuntimeError(f"Provider request failed after {self.MAX_ATTEMPTS} attempts: {last_error}") from last_error

    def _read_bounded(self, response) -> bytes:
        length = response.headers.get("Content-Length")
        if length is not None and int(length) > self.MAX_RESPONSE_BYTES:
            raise RuntimeError("Literature provider response exceeds the configured size limit.")
        chunks, size = [], 0
        for chunk in response.iter_content(chunk_size=64 * 1024):
            if chunk:
                size += len(chunk)
                if size > self.MAX_RESPONSE_BYTES:
                    raise RuntimeError("Literature provider response exceeds the configured size limit.")
                chunks.append(chunk)
        return b"".join(chunks)

    def _search_arxiv(self, query: str, max_results: int) -> list[dict]:
        response = self._request(self.ARXIV_URL, {
            "search_query": f"all:{query}", "start": 0, "max_results": max_results,
            "sortBy": "relevance", "sortOrder": "descending",
        }, stream=True)
        try:
            root = ET.fromstring(self._read_bounded(response))
        except ET.ParseError as exc:
            raise RuntimeError("Failed to parse arXiv response.") from exc
        finally:
            response.close()
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        records = []
        for entry in root.findall("atom:entry", ns):
            published = entry.findtext("atom:published", default="", namespaces=ns)
            authors = [
                name.text.strip()
                for author in entry.findall("atom:author", ns)
                if (name := author.find("atom:name", ns)) is not None and name.text
            ]
            records.append({
                "title": entry.findtext("atom:title", default="", namespaces=ns).strip(),
                "publication_year": published[:4] if published else None,
                "authors": authors,
                "abstract": entry.findtext("atom:summary", default="", namespaces=ns).strip(),
                "url": entry.findtext("atom:id", default="", namespaces=ns).strip(),
            })
        return records

    @staticmethod
    def _abstract_from_inverted_index(index) -> str | None:
        if not isinstance(index, dict):
            return None
        tokens = [
            (position, word)
            for word, positions in index.items()
            if isinstance(positions, list)
            for position in positions
            if isinstance(position, int)
        ]
        return " ".join(word for _, word in sorted(tokens)) or None

    def _search_openalex(self, query: str, max_results: int) -> list[dict]:
        response = self._request(self.OPENALEX_URL, {
            "search": query,
            "per-page": max_results,
            "select": "id,doi,title,publication_year,authorships,abstract_inverted_index,primary_location",
        })
        try:
            payload = response.json()
        except ValueError as exc:
            raise RuntimeError("Failed to parse OpenAlex response.") from exc
        finally:
            response.close()
        records = []
        for work in payload.get("results", []):
            authors = [
                a.get("author", {}).get("display_name")
                for a in work.get("authorships", [])
                if a.get("author", {}).get("display_name")
            ]
            location = work.get("primary_location") or {}
            landing_url = location.get("landing_page_url")
            if isinstance(landing_url, dict):
                landing_url = landing_url.get("url")
            records.append({
                "title": work.get("title"),
                "publication_year": work.get("publication_year"),
                "authors": authors,
                "abstract": self._abstract_from_inverted_index(work.get("abstract_inverted_index")),
                "url": work.get("doi") or landing_url or work.get("id"),
                "doi": work.get("doi"),
                "publisher": (location.get("source") or {}).get("display_name"),
            })
        return records

    def execute(self, query: str, max_results: int = 5) -> dict:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Literature search query cannot be empty.")
        query = query.strip()
        if len(query) > self.MAX_QUERY_LENGTH:
            raise ValueError(f"Literature search query exceeds {self.MAX_QUERY_LENGTH} characters.")
        if isinstance(max_results, bool) or not isinstance(max_results, int):
            raise ValueError("max_results must be an integer.")
        if not 1 <= max_results <= 25:
            raise ValueError("max_results must be between 1 and 25.")

        errors = {}
        for provider, search in (("arxiv", self._search_arxiv), ("openalex", self._search_openalex)):
            try:
                print(f"Searching scholarly literature with {provider}...")
                records = search(query, max_results)
                normalized = deduplicate_sources([
                    normalize_source(record, query=query, provider=provider) for record in records
                ])
                results = [{
                    **item.model_dump(mode="json"),
                    "title": item.title, "authors": item.authors, "abstract": item.abstract,
                    "url": item.url, "publication_year": item.publication_year,
                } for item in normalized]
                return {
                    "query": query, "source": provider, "results": results,
                    "count": len(results), "raw_count": len(records),
                    "deduplicated_count": len(records) - len(results),
                    "provider_errors": errors,
                }
            except (RuntimeError, requests.exceptions.RequestException) as exc:
                errors[provider] = str(exc)[:500]
        raise RuntimeError("All literature providers failed: " + "; ".join(
            f"{provider}: {error}" for provider, error in errors.items()
        ))
