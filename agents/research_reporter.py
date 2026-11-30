import uuid

from agents.research_quality import ResearchQualityEvaluator
from storage.database.base import Database
from storage.models.experiment import ExperimentResult
from storage.models.execution import ExecutionResult
from storage.models.report import ResearchReport
from storage.models.research import ResearchPlan, ResearchRun, ResearchTask


class ResearchReportBuilder:
    """Build an auditable report from supplied persisted research artifacts."""

    @staticmethod
    def _persisted_task_findings(
        tasks: list[ResearchTask],
        executions: list[ExecutionResult],
    ) -> list[str]:
        """Recover validated synthesis findings from persisted task-analysis outputs."""
        task_by_id = {task.task_id: task for task in tasks}
        finding_task_types = {
            "data_synthesis", "synthesis", "final_synthesis",
            "final_evaluation", "report_generation",
        }
        execution_by_id = {
            item.result_id: item
            for item in executions
            if item.status == "success"
        }

        def collect_refs(value, refs: set[str]) -> None:
            if isinstance(value, dict):
                for key, nested in value.items():
                    if key in {"result_id", "source_result_id", "source_id"} and isinstance(nested, str):
                        refs.add(nested)
                    elif key == "dependency_result_ids" and isinstance(nested, list):
                        refs.update(ref for ref in nested if isinstance(ref, str))
                    collect_refs(nested, refs)
            elif isinstance(value, list):
                for nested in value:
                    collect_refs(nested, refs)

        successful = list(execution_by_id.values())
        recovered: list[str] = []
        for item in successful:
            if item.metadata.get("execution_type") != "task_analysis":
                continue
            if item.output.get("analysis_status") != "completed":
                continue
            task = task_by_id.get(item.task_id)
            if task is None or task.task_type.strip().lower() not in finding_task_types:
                continue
            analysis = item.output.get("analysis")
            if not isinstance(analysis, dict):
                continue
            dependency_ids = item.output.get("dependency_result_ids", [])
            if not isinstance(dependency_ids, list):
                continue
            allowed_evidence_refs: set[str] = set()
            for dependency_id in dependency_ids:
                dependency = execution_by_id.get(dependency_id)
                if dependency is None or dependency.result_id == item.result_id:
                    continue
                allowed_evidence_refs.add(dependency.result_id)
                collect_refs(dependency.output, allowed_evidence_refs)
                collect_refs(dependency.metadata, allowed_evidence_refs)
            evidence = analysis.get("evidence")
            if not allowed_evidence_refs or not isinstance(evidence, list) or not any(
                isinstance(entry, dict)
                and isinstance(entry.get("claim"), str)
                and entry["claim"].strip()
                and entry.get("source_result_id") in allowed_evidence_refs
                for entry in evidence
            ):
                continue
            findings = analysis.get("findings")
            if isinstance(findings, list):
                recovered.extend(
                    finding.strip()
                    for finding in findings
                    if isinstance(finding, str) and finding.strip()
                )
        return recovered

    def __init__(self, quality_evaluator: ResearchQualityEvaluator | None = None):
        self.quality_evaluator = quality_evaluator or ResearchQualityEvaluator()

    def build_and_save(
        self,
        database: Database,
        run: ResearchRun,
        plan: ResearchPlan,
        tasks: list[ResearchTask],
        execution_results: list[ExecutionResult],
        experiment_results: list[ExperimentResult],
    ) -> ResearchReport:
        """Build a report and persist it through the database contract."""
        report = self.build(
            run, plan, tasks, execution_results, experiment_results
        )
        database.save_research_report(report)
        return report

    def build(
        self,
        run: ResearchRun,
        plan: ResearchPlan,
        tasks: list[ResearchTask],
        execution_results: list[ExecutionResult],
        experiment_results: list[ExperimentResult],
    ) -> ResearchReport:
        executions = [r for r in execution_results if r.run_id == run.run_id]
        experiments = [r for r in experiment_results if r.run_id == run.run_id]
        quality = self.quality_evaluator.evaluate(
            run, tasks, executions, experiments
        )
        execution_counts = {
            "total": len(executions),
            "successful": sum(r.status == "success" for r in executions),
            "failed": sum(r.status != "success" for r in executions),
        }
        experiment_counts = {
            "total": len(experiments),
            "completed": sum(r.status == "completed" for r in experiments),
            "failed": sum(r.status == "failed" for r in experiments),
            "passed": sum(r.passed is True for r in experiments),
        }
        findings = []
        seen_findings = set()
        for finding in [
            *(finding.strip() for finding in run.findings if isinstance(finding, str) and finding.strip()),
            *self._persisted_task_findings(tasks, executions),
        ]:
            normalized = finding.casefold()
            if normalized not in seen_findings:
                seen_findings.add(normalized)
                findings.append(finding)
        if findings:
            # Keep the conclusion concrete: use only findings recorded by this run.
            # Do not turn execution counts or quality scores into research claims.
            conclusion_points = findings[:3]
            summary = " ".join(conclusion_points)
            if len(findings) > len(conclusion_points):
                summary += f" {len(findings) - len(conclusion_points)} additional finding(s) are listed below."
        else:
            summary = (
                "No conclusion can be drawn because this run has no recorded findings. "
                "The report below summarizes execution evidence and quality checks only."
            )
        return ResearchReport(
            report_id=str(uuid.uuid4()),
            run_id=run.run_id,
            research_question=plan.question,
            run_status=run.status.value if hasattr(run.status, "value") else str(run.status),
            summary=summary,
            findings=findings,
            execution_summary=execution_counts,
            experiment_summary=experiment_counts,
            quality=quality,
            metadata={
                "task_count": len(tasks),
                "completed_task_count": len(set(run.completed_tasks)),
                "failed_task_count": len(set(run.failed_tasks)),
                "success_criteria": list(plan.success_criteria),
                "findings_recovered_from_task_outputs": bool(
                    self._persisted_task_findings(tasks, executions)
                ),
                "execution_artifacts": [
                    {
                        "result_id": result.result_id,
                        "task_id": result.task_id,
                        "execution_type": result.metadata.get("execution_type", "tool"),
                        "tool_id": result.tool_id,
                        "status": result.status,
                        "analysis_status": result.output.get("analysis_status"),
                        "dependency_result_ids": result.metadata.get("dependency_result_ids", []),
                    }
                    for result in executions
                ],
            },
        )
