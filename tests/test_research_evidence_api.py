from fastapi.testclient import TestClient

import api.app as api_module
from api.app import create_app
from agents.evidence_quality import normalize_source
from storage.database.memory import InMemoryDatabase
from storage.models.execution import ExecutionResult
from storage.models.research import ResearchPlan, ResearchRun, ResearchRunStatus, ResearchTask


class FakeDirector:
    def __init__(self, database):
        self.database = database

    def create_plan(self, question):
        plan = ResearchPlan(
            question=question,
            objectives=["Review relevant evidence"],
            success_criteria=["Return traceable papers"],
        )
        self.database.save_research_plan(plan)
        return plan

    def create_tasks(self, plan):
        task = ResearchTask(
            task_id="task_evidence_api",
            description="Search scholarly literature",
            task_type="literature_review",
        )
        self.database.save_research_task(task)
        return [task]

    def start_run(self, run_id, question):
        run = ResearchRun(run_id=run_id, research_question=question)
        run.transition_to(ResearchRunStatus.PLANNED)
        self.database.save_research_run(run)
        return run


def build_client():
    database = InMemoryDatabase()
    app = create_app(database=database, director=FakeDirector(database), experiment_adapters={})
    return TestClient(app), database


def test_run_sources_only_returns_sources_referenced_by_that_run():
    client, database = build_client()
    created = client.post(
        "/research/runs/sync",
        json={"question": "How are LLMs used for phishing detection?"},
    ).json()
    run_id = created["run"]["run_id"]
    source = normalize_source(
        {
            "title": "Evidence-grounded phishing detection",
            "authors": ["A. Researcher"],
            "abstract": "A study of explainable phishing detection.",
            "url": "https://arxiv.org/abs/2601.01234",
            "publication_year": 2026,
        },
        query="phishing detection",
        provider="arxiv",
    )
    unrelated = normalize_source(
        {"title": "Unrelated paper", "url": "https://arxiv.org/abs/1901.00001", "publication_year": 2019},
        query="unrelated",
        provider="arxiv",
    )
    legacy = normalize_source(
        {"title": "Legacy 2021 source", "url": "https://arxiv.org/abs/2101.00009", "publication_year": 2021},
        query="phishing detection",
        provider="arxiv",
    )
    database.save_research_source(source)
    database.save_research_source(unrelated)
    database.save_research_source(legacy)
    database.save_execution_result(
        ExecutionResult(
            result_id="evidence-result",
            run_id=run_id,
            task_id=created["tasks"][0]["task_id"],
            tool_id="literature_search",
            implementation_id="aura.literature-search",
            output={"results": [source.model_dump(mode="json"), legacy.model_dump(mode="json")]},
        )
    )

    response = client.get(f"/research/runs/{run_id}/sources")

    assert response.status_code == 200
    assert [item["source_id"] for item in response.json()] == [source.source_id]


def test_run_sources_returns_404_for_unknown_run():
    client, _ = build_client()

    assert client.get("/research/runs/missing/sources").status_code == 404


def test_recommended_papers_uses_scholarly_search_and_sorts_recent_first(monkeypatch):
    client, _ = build_client()
    created = client.post(
        "/research/runs/sync",
        json={"question": "How are LLMs used for phishing detection?"},
    ).json()
    boundary = normalize_source(
        {"title": "Boundary year paper", "url": "https://arxiv.org/abs/2101.00001", "publication_year": 2021},
        query="phishing",
        provider="arxiv",
    )
    older = normalize_source(
        {"title": "Older eligible paper", "url": "https://arxiv.org/abs/2201.00001", "publication_year": 2022},
        query="phishing",
        provider="arxiv",
    )
    newer = normalize_source(
        {"title": "Newer paper", "url": "https://arxiv.org/abs/2601.00002", "publication_year": 2026},
        query="phishing",
        provider="arxiv",
    )
    undated = normalize_source(
        {"title": "Undated paper", "url": "https://arxiv.org/abs/2001.00002"},
        query="phishing",
        provider="arxiv",
    )

    class FakeLiteratureSearchTool:
        def execute(self, query, max_results):
            assert query == created["run"]["research_question"]
            assert max_results == 15
            return {"results": [boundary.model_dump(mode="json"), older.model_dump(mode="json"), newer.model_dump(mode="json"), undated.model_dump(mode="json")]}

    monkeypatch.setattr(api_module, "LiteratureSearchTool", FakeLiteratureSearchTool)

    response = client.get(f"/research/runs/{created['run']['run_id']}/recommended-papers")

    assert response.status_code == 200
    assert [item["title"] for item in response.json()] == ["Newer paper", "Older eligible paper"]
    assert all(item["publication_year"] > 2021 for item in response.json())


def test_recommended_papers_returns_503_when_provider_search_fails(monkeypatch):
    client, _ = build_client()
    created = client.post(
        "/research/runs/sync",
        json={"question": "How are LLMs used for phishing detection?"},
    ).json()

    class FailingLiteratureSearchTool:
        def execute(self, query, max_results):
            raise RuntimeError("all providers unavailable")

    monkeypatch.setattr(api_module, "LiteratureSearchTool", FailingLiteratureSearchTool)

    response = client.get(f"/research/runs/{created['run']['run_id']}/recommended-papers")

    assert response.status_code == 503
    assert "all providers unavailable" in response.json()["detail"]
