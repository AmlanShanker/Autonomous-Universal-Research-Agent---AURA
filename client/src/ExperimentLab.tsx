import { useCallback, useEffect, useMemo, useState } from "react";
import { AlertTriangle, BarChart3, CheckCircle2, ChevronDown, Clock3, FlaskConical, LoaderCircle, RefreshCw, ShieldCheck, XCircle } from "lucide-react";

type RunOption = { run_id: string; research_question: string; status?: string };
type ExperimentEnvironment = {
  python_version?: string | null;
  implementation?: string | null;
  platform?: string | null;
  runtime_python_version?: string | null;
  runtime_implementation?: string | null;
  runtime_platform?: string | null;
  adapter_version?: string | null;
  dependency_lock_sha256?: string | null;
  code_revision?: string | null;
  package_versions?: Record<string, string>;
};
type ExperimentResult = {
  result_id: string;
  experiment_id: string;
  run_id: string;
  task_id: string;
  status: "completed" | "failed";
  parameter_snapshot_id?: string | null;
  environment: ExperimentEnvironment;
  artifact_ids: string[];
  metrics: Record<string, number>;
  outputs: Record<string, unknown>;
  evaluation: Record<string, boolean>;
  passed?: boolean | null;
  error?: string | null;
  metadata: Record<string, unknown>;
  started_at: string;
  finished_at: string;
};

const API_URL = (import.meta.env.VITE_AURA_API_URL || "http://127.0.0.1:8001").replace(/\/$/, "");

async function getExperiments(runId: string): Promise<ExperimentResult[]> {
  const response = await fetch(`${API_URL}/research/runs/${encodeURIComponent(runId)}/experiments`);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof payload.detail === "string" ? payload.detail : "Could not load experiment results.");
  if (!Array.isArray(payload)) throw new Error("The experiments endpoint returned an unexpected response.");
  return payload as ExperimentResult[];
}

function label(value: string) {
  return value.replace(/[_-]+/g, " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
}
function dateLabel(value?: string) {
  if (!value) return "Not recorded";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}
function prettyJson(value: unknown) {
  return JSON.stringify(value, null, 2);
}

function MetricCard({ name, value, count }: { name: string; value: number; count: number }) {
  const percent = Math.max(0, Math.min(100, Math.abs(value) * 100));
  return <article className="experiment-metric-card">
    <span>{label(name)}</span>
    <strong>{Number.isFinite(value) ? value.toFixed(4) : "—"}</strong>
    <div className="experiment-metric-track"><i style={{ width: `${percent}%` }} /></div>
    <small>Mean across {count} result{count === 1 ? "" : "s"}</small>
  </article>;
}

function ResultCard({ result }: { result: ExperimentResult }) {
  const [expanded, setExpanded] = useState(false);
  const environment = result.environment || {};
  const evaluationEntries = Object.entries(result.evaluation || {});
  const metricEntries = Object.entries(result.metrics || {});
  const packages = Object.entries(environment.package_versions || {});
  return <article className="experiment-result-card">
    <div className="experiment-result-heading">
      <div>
        <div className="experiment-result-kicker">EXPERIMENT RESULT · {result.result_id}</div>
        <h3>Experiment {result.experiment_id}</h3>
        <p>Task {result.task_id}</p>
      </div>
      <div className="experiment-result-status">
        <span className={`status-pill ${result.status === "completed" ? "completed" : "failed"}`}>{result.status}</span>
        {result.passed === true ? <span className="experiment-pass"><CheckCircle2 size={13} /> Passed</span> : result.passed === false ? <span className="experiment-fail"><XCircle size={13} /> Did not pass</span> : <span className="experiment-neutral">Evaluation not recorded</span>}
      </div>
    </div>
    <div className="experiment-result-meta">
      <span><Clock3 size={13} /> Started {dateLabel(result.started_at)}</span>
      <span>Finished {dateLabel(result.finished_at)}</span>
    </div>
    {metricEntries.length > 0 && <div className="experiment-inline-metrics">{metricEntries.map(([name, value]) => <div key={name}><span>{label(name)}</span><strong>{Number.isFinite(value) ? value.toFixed(4) : "—"}</strong></div>)}</div>}
    {evaluationEntries.length > 0 && <div className="experiment-evaluation"><span>SUCCESS CRITERIA</span>{evaluationEntries.map(([name, passed]) => <span className={passed ? "criterion-pass" : "criterion-fail"} key={name}>{passed ? <CheckCircle2 size={12} /> : <XCircle size={12} />}{label(name)}</span>)}</div>}
    {result.error && <div className="experiment-error"><AlertTriangle size={14} />{result.error}</div>}
    <button className="experiment-details-toggle" type="button" aria-expanded={expanded} onClick={() => setExpanded((current) => !current)}>{expanded ? "Hide result details" : "Inspect result details"}</button>
    {expanded && <div className="experiment-detail-grid">
      <section><h4>Reproducibility environment</h4><dl>
        <dt>Declared Python</dt><dd>{environment.python_version || "Not recorded"}</dd>
        <dt>Runtime Python</dt><dd>{environment.runtime_python_version || "Not recorded"}</dd>
        <dt>Implementation</dt><dd>{environment.runtime_implementation || environment.implementation || "Not recorded"}</dd>
        <dt>Platform</dt><dd>{environment.runtime_platform || environment.platform || "Not recorded"}</dd>
        <dt>Adapter version</dt><dd>{environment.adapter_version || "Not recorded"}</dd>
        <dt>Code revision</dt><dd>{environment.code_revision || "Not recorded"}</dd>
        <dt>Parameter snapshot</dt><dd>{result.parameter_snapshot_id || "Not recorded"}</dd>
        <dt>Dependency lock SHA-256</dt><dd>{environment.dependency_lock_sha256 || "Not recorded"}</dd>
      </dl>{packages.length > 0 && <pre>{prettyJson(Object.fromEntries(packages))}</pre>}</section>
      <section><h4>Outputs and metadata</h4><pre>{prettyJson(result.outputs || {}) || "{}"}</pre><h4>Result metadata</h4><pre>{prettyJson(result.metadata || {}) || "{}"}</pre></section>
      <section className="experiment-artifacts"><h4>Artifacts</h4>{result.artifact_ids?.length ? result.artifact_ids.map((id) => <code key={id}>{id}</code>) : <p>No artifacts were recorded for this result.</p>}</section>
    </div>}
  </article>;
}

export default function ExperimentLab({ runs, selectedRunId, onSelectRun }: {
  runs: RunOption[];
  selectedRunId: string;
  onSelectRun: (runId: string) => void;
}) {
  const [results, setResults] = useState<ExperimentResult[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [search, setSearch] = useState("");
  const [statusFilter, setStatusFilter] = useState("all");
  const selectedRun = runs.find((run) => run.run_id === selectedRunId) || null;

  const loadResults = useCallback(async () => {
    if (!selectedRunId) { setResults([]); return; }
    setLoading(true);
    setError("");
    try {
      setResults(await getExperiments(selectedRunId));
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Could not load experiment results.");
    } finally {
      setLoading(false);
    }
  }, [selectedRunId]);

  useEffect(() => {
    setResults([]);
    setSearch("");
    setStatusFilter("all");
    void loadResults();
  }, [loadResults]);

  const visibleResults = useMemo(() => {
    const query = search.trim().toLowerCase();
    return results.filter((result) => {
      if (statusFilter !== "all" && result.status !== statusFilter) return false;
      if (!query) return true;
      return [result.result_id, result.experiment_id, result.task_id, result.error, ...Object.keys(result.metrics || {}), ...Object.keys(result.evaluation || {})]
        .filter(Boolean).join(" ").toLowerCase().includes(query);
    });
  }, [results, search, statusFilter]);

  const metricSummaries = useMemo(() => {
    const names = [...new Set(results.flatMap((result) => Object.keys(result.metrics || {})))].sort();
    return names.map((name) => {
      const values = results.map((result) => result.metrics?.[name]).filter((value): value is number => typeof value === "number" && Number.isFinite(value));
      return { name, value: values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : 0, count: values.length };
    }).filter((metric) => metric.count > 0);
  }, [results]);
  const completed = results.filter((result) => result.status === "completed").length;
  const failed = results.filter((result) => result.status === "failed").length;
  const passed = results.filter((result) => result.passed === true).length;

  return <section className="page-section experiment-lab">
    <div className="page-heading">
      <div><div className="eyebrow"><FlaskConical size={13} /> EXPERIMENTATION</div><h1>Experiment lab</h1><p className="welcome-copy">Inspect persisted experiment outcomes, measured metrics, evaluation criteria, runtime environment and artifacts produced by AURA.</p></div>
      <span className="report-studio-mark"><BarChart3 size={23} /></span>
    </div>
    <div className="experiment-toolbar panel">
      <div className="report-launch-controls">
        <label htmlFor="experiment-run-select">Research run</label>
        <div className="experiment-select-wrap experiment-run-select-wrap"><select id="experiment-run-select" className="experiment-select" value={selectedRunId} onChange={(event) => onSelectRun(event.target.value)}>
          <option value="">Choose a research run</option>
          {runs.map((run) => <option key={run.run_id} value={run.run_id}>{run.research_question.slice(0, 110)}</option>)}
        </select><ChevronDown className="experiment-select-chevron" size={16} aria-hidden="true" /></div>
      </div>
      {selectedRun && <p className="experiment-selected-question">{selectedRun.research_question}</p>}
      <button className="secondary-button experiment-refresh" onClick={() => void loadResults()} disabled={!selectedRunId || loading}><RefreshCw size={14} /> Refresh results</button>
    </div>
    {!selectedRunId ? <div className="empty-state"><FlaskConical size={25} /><strong>Select a research run</strong><span>Choose an investigation to inspect its persisted experiment results.</span></div> :
      loading ? <div className="empty-state"><LoaderCircle className="spin" /> Loading persisted experiment results…</div> :
      error ? <div className="error-message"><AlertTriangle size={15} /> {error}</div> :
      <>
      {results.length === 0 && <section className="experiment-guide panel" aria-labelledby="experiment-guide-title">
        <div className="experiment-guide-heading"><div><div className="eyebrow">GETTING STARTED</div><h2 id="experiment-guide-title">How to get your first experiment result</h2><p>Experiment Lab is a results viewer. Experiments are defined during research planning and run by the background worker—not launched from this page.</p></div><span className="experiment-guide-icon"><FlaskConical size={21} /></span></div>
        <ol className="experiment-guide-steps">
          <li><strong>Create a research run</strong><span>Open Overview and submit a research question that explicitly asks for an experiment supported by AURA.</span></li>
          <li><strong>Provide usable benchmark data</strong><span>The currently registered adapter is <code>retrieval_benchmark</code>. It needs 1–500 memory records and 1–100 labeled query cases with relevant memory IDs. Do not ask AURA to invent missing labels or data.</span></li>
          <li><strong>Execute the run</strong><span>Open Agent pipeline, select this run, and start execution. Keep the AURA worker running in a separate terminal until the job finishes.</span></li>
          <li><strong>Return here and refresh</strong><span>Select the same run and choose Refresh results. Saved outcomes, metrics, evaluation criteria, and reproducibility details will appear below.</span></li>
        </ol>
        <div className="experiment-guide-note"><strong>What is supported today?</strong> The built-in benchmark measures AURA's research-memory retriever using precision@k, recall@k, mean reciprocal rank, and nDCG@k. It does not currently provide general-purpose model training, arbitrary Python experiments, BM25, FAISS, or dense-vector benchmarking.</div>
      </section>}
      <div className="experiment-summary-grid">
        <article className="experiment-summary-card"><span>TOTAL RESULTS</span><strong>{results.length}</strong><small>Persisted for this run</small></article>
        <article className="experiment-summary-card"><span>COMPLETED</span><strong>{completed}</strong><small>Execution status completed</small></article>
        <article className="experiment-summary-card"><span>PASSED EVALUATION</span><strong>{passed}</strong><small>Explicitly marked passed</small></article>
        <article className="experiment-summary-card"><span>FAILED</span><strong>{failed}</strong><small>Execution status failed</small></article>
      </div>
      {metricSummaries.length > 0 && <section className="experiment-metrics-section"><div className="experiment-section-heading"><div><div className="eyebrow">MEASURED PERFORMANCE</div><h2>Metric overview</h2></div><span>{metricSummaries.length} metric types</span></div><div className="experiment-metric-grid">{metricSummaries.map((metric) => <MetricCard key={metric.name} {...metric} />)}</div><p className="experiment-note">Metric cards show arithmetic means of the recorded values for this run. They are descriptive summaries, not additional backend evaluations.</p></section>}
      <section className="experiment-results-section"><div className="experiment-section-heading"><div><div className="eyebrow">PERSISTED RECORDS</div><h2>Experiment results</h2></div><span>{visibleResults.length} of {results.length}</span></div>
        <div className="experiment-filters"><div className="search-field"><BarChart3 size={15} /><input aria-label="Search experiment results" value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Search result, experiment, task, metric or error" /></div><div className="experiment-select-wrap experiment-status-select-wrap"><select className="experiment-select" aria-label="Filter experiment status" value={statusFilter} onChange={(event) => setStatusFilter(event.target.value)}><option value="all">All statuses</option><option value="completed">Completed</option><option value="failed">Failed</option></select><ChevronDown className="experiment-select-chevron" size={16} aria-hidden="true" /></div></div>
        {visibleResults.length ? <div className="experiment-result-list">{visibleResults.map((result) => <ResultCard key={result.result_id} result={result} />)}</div> : <div className="empty-state"><ShieldCheck size={24} /><strong>{results.length ? "No matching experiment results" : "No persisted experiments yet"}</strong><span>{results.length ? "Adjust the search or status filter." : "No experiment result has been saved for this run yet. Follow the getting-started steps above, then refresh this page after the worker completes the run."}</span></div>}
      </section></>}
    <p className="experiment-disclaimer">This page is read-only and displays records returned by the existing experiments endpoint. It does not launch new experiments, modify results, or infer missing experiment definitions.</p>
  </section>;
}
