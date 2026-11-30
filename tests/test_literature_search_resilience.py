import requests

from tools.literature_search import LiteratureSearchTool


def test_arxiv_failure_falls_back_to_openalex_and_records_provider(monkeypatch):
    tool = LiteratureSearchTool()
    monkeypatch.setattr(
        tool, "_search_arxiv",
        lambda query, max_results: (_ for _ in ()).throw(RuntimeError("HTTP 429 rate limited")),
    )
    monkeypatch.setattr(
        tool, "_search_openalex",
        lambda query, max_results: [{
            "title": "Multimodal dementia prediction",
            "publication_year": 2024,
            "authors": ["Example Author"],
            "abstract": "A published study abstract.",
            "url": "https://doi.org/10.1234/example",
            "doi": "10.1234/example",
        }],
    )

    result = tool.execute("Alzheimer multimodal AI", max_results=3)

    assert result["source"] == "openalex"
    assert result["count"] == 1
    assert result["provider_errors"]["arxiv"] == "HTTP 429 rate limited"
    assert result["results"][0]["source_provider"] == "openalex"
    assert result["results"][0]["doi"] == "10.1234/example"


def test_openalex_abstract_inverted_index_is_reconstructed():
    index = {"research": [2], "AI": [0], "supports": [1]}
    assert LiteratureSearchTool._abstract_from_inverted_index(index) == "AI supports research"


def test_all_provider_failures_are_reported(monkeypatch):
    tool = LiteratureSearchTool()
    monkeypatch.setattr(tool, "_search_arxiv", lambda *args: (_ for _ in ()).throw(RuntimeError("arxiv down")))
    monkeypatch.setattr(tool, "_search_openalex", lambda *args: (_ for _ in ()).throw(RuntimeError("openalex down")))

    import pytest
    with pytest.raises(RuntimeError, match="arxiv down.*openalex down"):
        tool.execute("research query")


def test_openalex_string_landing_page_url_is_preserved(monkeypatch):
    class FakeResponse:
        status_code = 200
        headers = {}

        def raise_for_status(self):
            pass

        def json(self):
            return {
                "results": [{
                    "title": "Phishing detection with language models",
                    "publication_year": 2025,
                    "authorships": [],
                    "abstract_inverted_index": None,
                    "primary_location": {
                        "landing_page_url": "https://example.org/paper"
                    },
                    "doi": None,
                    "id": "https://openalex.org/W123",
                }]
            }

        def close(self):
            pass

    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: FakeResponse())

    records = LiteratureSearchTool()._search_openalex("phishing detection", 5)

    assert records[0]["url"] == "https://example.org/paper"

