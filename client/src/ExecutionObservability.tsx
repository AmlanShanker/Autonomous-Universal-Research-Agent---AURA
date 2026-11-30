import { useCallback, useEffect, useMemo, useState } from "react";
import { Activity, AlertTriangle, CheckCircle2, Clock3, Layers3, LoaderCircle, RefreshCw, Server, ShieldAlert, XCircle } from "lucide-react";

type RunOption = { run_id: string; research_question: string; status?: string };
type Job = {
  job_id: string; run_id: string; status: string; attempts: number; max_attempts: number;
  completed_tasks: number; total_tasks: number; progress: number; error?: string | null;
  worker_id?: string | null; created_at: string; updated_at: string; started_at?: string | null; finished_at?: string | null;
};
type Attempt = {
  attempt_id: string; job_id: string; attempt_number: number; worker_id: string; status: string;
  started_at: string; finished_at?: string | null; error?: string | null; error_type?: string | null; trace_id?: string | null;
};
type QueueStats = {
  total: number; queued: number; running: number; cancel_requested: number; succeeded: number;
  failed: number; cancelled: number; expired_leases: number; active_workers: number; oldest_queued_at?: string | null;
};
type Diagnostics = {
  job_id: string; run_id: string; status: string;
  tasks: { task_id: string; status: string; checkpoint_status?: string | null; checkpoint_error?: string | null }[];
};
const API_URL = (import.meta.env.VITE_AURA_API_URL || "http://127.0.0.1:8001").replace(/\/$/, "");

async function getJson<T>(path: string): Promise<T> {
  const response = await fetch(`${API_URL}${path}`);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof payload.detail === "string" ? payload.detail : `Request failed (${response.status}).`);
  return payload as T;
}
function date(value?: string | null) {
  if (!value) return "Not recorded";
  const parsed = new Date(value);
  return Number.isNaN(parsed.getTime()) ? value : parsed.toLocaleString();
}
function stateClass(value: string) { return value.toLowerCase().replace(/[^a-z0-9_-]/g, "-"); }
function Stat({ label, value, hint, tone }: { label: string; value: number | string; hint: string; tone?: string }) {
  return <article className="obs-stat"><span>{label}</span><strong className={tone || ""}>{value}</strong><small>{hint}</small></article>;
}

export default function ExecutionObservability({ runs, selectedRunId, onSelectRun }: {
  runs: RunOption[]; selectedRunId: string; onSelectRun: (runId: string) => void;
}) {
  const [jobs, setJobs] = useState<Job[]>([]);
  const [selectedJobId, setSelectedJobId] = useState("");
  const [attempts, setAttempts] = useState<Attempt[]>([]);
  const [diagnostics, setDiagnostics] = useState<Diagnostics | null>(null);
  const [queue, setQueue] = useState<QueueStats | null>(null);
  const [queueNote, setQueueNote] = useState("");
  const [loading, setLoading] = useState(false);
  const [detailLoading, setDetailLoading] = useState(false);
  const [error, setError] = useState("");
  const [detailError, setDetailError] = useState("");
  const selectedJob = jobs.find((job) => job.job_id === selectedJobId) || null;
  const selectedRun = runs.find((run) => run.run_id === selectedRunId) || null;

  const loadQueue = useCallback(async () => {
    try { setQueue(await getJson<QueueStats>("/research/jobs/queue/stats")); setQueueNote(""); }
    catch (caught) {
      setQueue(null);
      setQueueNote(caught instanceof Error && caught.message.includes("tenant-scoped")
        ? "Queue-wide totals are unavailable when API tenant authentication is enabled. Per-run job history remains available."
        : caught instanceof Error ? caught.message : "Queue statistics are unavailable.");
    }
  }, []);

  const loadJobs = useCallback(async () => {
    if (!selectedRunId) { setJobs([]); setSelectedJobId(""); return; }
    setLoading(true); setError("");
    try {
      const next = await getJson<Job[]>(`/research/runs/${encodeURIComponent(selectedRunId)}/jobs`);
      setJobs(next);
      setSelectedJobId((current) => next.some((job) => job.job_id === current) ? current : next[0]?.job_id || "");
    } catch (caught) { setJobs([]); setSelectedJobId(""); setError(caught instanceof Error ? caught.message : "Could not load execution history."); }
    finally { setLoading(false); }
  }, [selectedRunId]);

  const loadDetails = useCallback(async (jobId: string) => {
    if (!jobId) { setAttempts([]); setDiagnostics(null); return; }
    setDetailLoading(true); setDetailError("");
    try {
      const [nextAttempts, nextDiagnostics] = await Promise.all([
        getJson<Attempt[]>(`/research/jobs/${encodeURIComponent(jobId)}/attempts`),
        getJson<Diagnostics>(`/research/jobs/${encodeURIComponent(jobId)}/diagnostics`)
      ]);
      setAttempts(nextAttempts); setDiagnostics(nextDiagnostics);
    } catch (caught) { setAttempts([]); setDiagnostics(null); setDetailError(caught instanceof Error ? caught.message : "Could not load job diagnostics."); }
    finally { setDetailLoading(false); }
  }, []);

  const refresh = useCallback(async () => { await Promise.all([loadQueue(), loadJobs()]); }, [loadQueue, loadJobs]);
  useEffect(() => { void loadQueue(); }, [loadQueue]);
  useEffect(() => { void loadJobs(); }, [loadJobs]);
  useEffect(() => { void loadDetails(selectedJobId); }, [loadDetails, selectedJobId]);
  useEffect(() => {
    if (!selectedJob || !["queued", "running", "cancel_requested"].includes(selectedJob.status)) return;
    const timer = window.setInterval(() => { void refresh(); void loadDetails(selectedJobId); }, 3000);
    return () => window.clearInterval(timer);
  }, [selectedJob?.status, selectedJobId, refresh, loadDetails]);

  const counts = useMemo(() => ({
    completed: jobs.filter((job) => job.status === "succeeded").length,
    failed: jobs.filter((job) => job.status === "failed").length,
    active: jobs.filter((job) => ["queued", "running", "cancel_requested"].includes(job.status)).length,
  }), [jobs]);

  return <section className="page-section execution-observability">
    <div className="page-heading">
      <div><div className="eyebrow"><Activity size={13} /> OPERATIONS</div><h1>Execution observability</h1><p className="welcome-copy">Inspect durable job history, worker attempts, task checkpoints, and failure context without changing execution state.</p></div>
      <button className="secondary-button" onClick={() => void refresh()} disabled={loading}><RefreshCw size={14} /> Refresh data</button>
    </div>
    <div className="obs-run-toolbar panel">
      <div className="report-launch-controls"><label htmlFor="observability-run-select">Research run</label><select id="observability-run-select" value={selectedRunId} onChange={(event) => onSelectRun(event.target.value)}><option value="">Choose a research run</option>{runs.map((run) => <option key={run.run_id} value={run.run_id}>{run.research_question.slice(0, 110)}</option>)}</select></div>
      {selectedRun && <p>{selectedRun.research_question}</p>}
    </div>
    {queue ? <>
      <div className="obs-section-heading"><div><div className="eyebrow">QUEUE SNAPSHOT</div><h2>Background workload</h2></div><span>Point-in-time · refresh to update</span></div>
      <div className="obs-stats-grid">
        <Stat label="QUEUED" value={queue.queued} hint="Waiting for a worker" />
        <Stat label="RUNNING" value={queue.running} hint={`${queue.active_workers} active workers`} tone="obs-tone-active" />
        <Stat label="SUCCEEDED" value={queue.succeeded} hint="Completed jobs" tone="obs-tone-good" />
        <Stat label="FAILED" value={queue.failed} hint="Jobs needing attention" tone="obs-tone-bad" />
        <Stat label="CANCELLED" value={queue.cancelled} hint="Stopped jobs" />
        <Stat label="EXPIRED LEASES" value={queue.expired_leases} hint="Worker leases expired" />
      </div>
    </> : <div className="obs-queue-note"><Server size={15} /><span>{queueNote || "Loading queue statistics…"}</span></div>}
    {queueNote && queue && <p className="obs-muted">{queueNote}</p>}
    <div className="obs-section-heading"><div><div className="eyebrow">PERSISTED EXECUTION HISTORY</div><h2>Jobs for this research run</h2></div><span>{jobs.length} job{jobs.length === 1 ? "" : "s"} · {counts.active} active</span></div>
    {error && <div className="error-message"><AlertTriangle size={15} />{error}</div>}
    {!selectedRunId ? <div className="empty-state"><Layers3 size={24} /><strong>Select a research run</strong><span>Choose a run to inspect its durable jobs and worker attempts.</span></div> :
      loading ? <div className="empty-state"><LoaderCircle className="spin" /> Loading job history…</div> :
      jobs.length === 0 ? <div className="empty-state"><Clock3 size={24} /><strong>No execution jobs recorded</strong><span>Start this research run from Agent Pipeline. Once it is queued, its job history and attempts will appear here.</span></div> :
      <div className="obs-layout">
        <div className="obs-job-list">{jobs.map((job) => <button type="button" key={job.job_id} className={`obs-job-card ${job.job_id === selectedJobId ? "selected" : ""}`} onClick={() => setSelectedJobId(job.job_id)}>
          <div className="obs-job-top"><span className={`status-pill ${stateClass(job.status)}`}>{job.status.replace(/_/g, " ")}</span><time>{date(job.created_at)}</time></div>
          <strong>Job {job.job_id.slice(0, 12)}</strong><div className="obs-job-progress"><span style={{ width: `${Math.max(0, Math.min(100, job.progress || 0))}%` }} /></div>
          <small>{job.completed_tasks}/{job.total_tasks} tasks · {Math.round(job.progress || 0)}% · {job.attempts}/{job.max_attempts} attempts</small>
          {job.error && <p>{job.error}</p>}
        </button>)}</div>
        <section className="obs-detail panel">
          {selectedJob ? <>
            <div className="obs-detail-heading"><div><div className="eyebrow">JOB DETAIL</div><h2>{selectedJob.job_id}</h2><p>Run {selectedJob.run_id}</p></div><span className={`status-pill ${stateClass(selectedJob.status)}`}>{selectedJob.status.replace(/_/g, " ")}</span></div>
            <div className="obs-job-facts"><div><span>Progress</span><strong>{Math.round(selectedJob.progress || 0)}%</strong></div><div><span>Tasks</span><strong>{selectedJob.completed_tasks}/{selectedJob.total_tasks}</strong></div><div><span>Attempts</span><strong>{selectedJob.attempts}/{selectedJob.max_attempts}</strong></div><div><span>Worker</span><strong>{selectedJob.worker_id || "Not assigned"}</strong></div><div><span>Started</span><strong>{date(selectedJob.started_at)}</strong></div><div><span>Finished</span><strong>{date(selectedJob.finished_at)}</strong></div></div>
            {selectedJob.error && <div className="obs-failure"><ShieldAlert size={15} /><div><strong>Job failure</strong><p>{selectedJob.error}</p></div></div>}
            <div className="obs-section-heading"><div><div className="eyebrow">WORKER LIFECYCLE</div><h2>Attempt timeline</h2></div><span>{attempts.length} attempts</span></div>
            {detailLoading ? <p className="obs-muted">Loading attempts and diagnostics…</p> : detailError ? <div className="error-message"><AlertTriangle size={14} />{detailError}</div> : attempts.length ? <div className="obs-timeline">{attempts.map((attempt) => <article className="obs-attempt" key={attempt.attempt_id}>
              <div className="obs-attempt-marker">{attempt.status === "succeeded" ? <CheckCircle2 size={15} /> : attempt.status === "failed" || attempt.status === "lease_expired" ? <XCircle size={15} /> : <Clock3 size={15} />}</div>
              <div className="obs-attempt-content"><div className="obs-attempt-title"><strong>Attempt {attempt.attempt_number}</strong><span className={`status-pill ${stateClass(attempt.status)}`}>{attempt.status.replace(/_/g, " ")}</span></div>
                <p>Worker: {attempt.worker_id}</p><small>{date(attempt.started_at)}{attempt.finished_at ? ` → ${date(attempt.finished_at)}` : " · In progress"}</small>
                {attempt.error_type && <div className="obs-diagnostic-line"><span>Error type</span><code>{attempt.error_type}</code></div>}
                {attempt.error && <div className="obs-failure-text">{attempt.error}</div>}
                {attempt.trace_id && <div className="obs-diagnostic-line"><span>Trace ID</span><code>{attempt.trace_id}</code></div>}
              </div>
            </article>)}</div> : <div className="obs-inline-empty">No worker attempt has been recorded for this job yet.</div>}
            {diagnostics && <><div className="obs-section-heading"><div><div className="eyebrow">CHECKPOINT STATE</div><h2>Task diagnostics</h2></div><span>{diagnostics.tasks.length} tasks</span></div>
              <div className="obs-task-diagnostics">{diagnostics.tasks.map((task) => <article key={task.task_id}><div><strong>{task.task_id}</strong><span className={`status-pill ${stateClass(task.status)}`}>{task.status}</span></div><small>Checkpoint: {task.checkpoint_status || "Not recorded"}</small>{task.checkpoint_error && <p>{task.checkpoint_error}</p>}</article>)}</div>
            </>}
          </> : <div className="empty-state">Select a job to inspect its details.</div>}
        </section>
      </div>}
    <p className="obs-disclaimer">Read-only observability. Queue totals are global where the API permits them; job history and diagnostics are scoped to the selected research run. Refreshing does not enqueue, cancel, or retry work.</p>
  </section>;
}
