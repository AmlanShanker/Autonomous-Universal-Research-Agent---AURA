import { useEffect, useState } from "react";
import { AlertTriangle, BookOpenCheck, CheckCircle2, Download, FileText, LoaderCircle, Printer, RefreshCw, ShieldCheck, Sparkles } from "lucide-react";

type RunOption = { run_id: string; research_question: string; status?: string };
type QualityDimension = { score: number; details: string; warnings?: string[] };
type RecommendedPaper = { source_id: string; title: string; authors: string[]; abstract?: string | null; url: string; doi?: string | null; publisher?: string | null; publication_year?: number | null; source_provider: string };
type ResearchReport = {
  report_id: string;
  run_id: string;
  research_question: string;
  run_status: string;
  summary: string;
  findings: string[];
  execution_summary: Record<string, number>;
  experiment_summary: Record<string, number>;
  quality: { overall_score: number; dimensions: Record<string, QualityDimension>; warnings: string[]; assessed_at?: string };
  metadata: Record<string, unknown>;
  generated_at: string;
};

const API_URL = (import.meta.env.VITE_AURA_API_URL || "http://127.0.0.1:8000").replace(/\/$/, "");

function prettyLabel(value: string) {
  return value.replace(/[_-]+/g, " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
}
function scoreLabel(score: number) {
  return `${Math.round(score * 100)}%`;
}

export default function ResearchReportStudio({ runs, selectedRunId, onSelectRun }: {
  runs: RunOption[];
  selectedRunId: string;
  onSelectRun: (runId: string) => void;
}) {
  const [report, setReport] = useState<ResearchReport | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [papers, setPapers] = useState<RecommendedPaper[]>([]);
  const [papersLoading, setPapersLoading] = useState(false);
  const [papersError, setPapersError] = useState("");
  const selectedRun = runs.find((run) => run.run_id === selectedRunId) || null;

  async function generateReport() {
    if (!selectedRunId || loading) return;
    setLoading(true);
    setError("");
    setReport(null);
    try {
      const response = await fetch(`${API_URL}/research/runs/${encodeURIComponent(selectedRunId)}/report`, { method: "POST" });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(typeof payload.detail === "string" ? payload.detail : "AURA could not generate this research report.");
      setReport(payload as ResearchReport);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Could not generate the research report.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    if (!report?.run_id) { setPapers([]); return; }
    let active = true;
    setPapersLoading(true);
    setPapersError("");
    fetch(`${API_URL}/research/runs/${encodeURIComponent(report.run_id)}/recommended-papers?limit=10`)
      .then(async (response) => {
        const payload = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(typeof payload.detail === "string" ? payload.detail : "Could not discover recent papers.");
        return payload as RecommendedPaper[];
      })
      .then((payload) => { if (active) setPapers(payload.filter((paper) => paper.publication_year !== null && paper.publication_year !== undefined && paper.publication_year > 2021)); })
      .catch((caught) => { if (active) setPapersError(caught instanceof Error ? caught.message : "Could not discover recent papers."); })
      .finally(() => { if (active) setPapersLoading(false); });
    return () => { active = false; };
  }, [report?.run_id]);

  function safePaperUrl(value?: string | null) {
    if (!value) return null;
    try {
      const parsed = new URL(value);
      return parsed.protocol === "https:" || parsed.protocol === "http:" ? parsed.toString() : null;
    } catch { return null; }
  }

  function reportAsMarkdown(value: ResearchReport) {
    const lines = [
      `# ${value.research_question}`,
      "",
      `- Report ID: ${value.report_id}`,
      `- Run ID: ${value.run_id}`,
      `- Run status at generation: ${prettyLabel(value.run_status)}`,
      `- Generated: ${value.generated_at || "Unknown"}`,
      "",
      "## Executive synthesis",
      "",
      value.summary || "No summary was returned.",
      "",
      "## Key findings",
      "",
      ...(value.findings?.length ? value.findings.map((finding, index) => `${index + 1}. ${finding}`) : ["No individual findings were returned."]),
      "",
      "## Research quality assessment",
      "",
      `**Overall score:** ${scoreLabel(value.quality?.overall_score ?? 0)} (automated assessment signal, not peer review)`,
      "",
      ...Object.entries(value.quality?.dimensions || {}).flatMap(([name, dimension]) => [
        `### ${prettyLabel(name)} — ${scoreLabel(dimension.score)}`,
        "",
        dimension.details || "No details provided.",
        ...(dimension.warnings || []).map((warning) => `- Warning: ${warning}`),
        "",
      ]),
      ...(value.quality?.warnings?.length ? ["### Assessment warnings", "", ...value.quality.warnings.map((warning) => `- ${warning}`), ""] : []),
      "## Execution record",
      "",
      ...Object.entries(value.execution_summary || {}).map(([key, count]) => `- ${prettyLabel(key)}: ${count}`),
      "",
      "## Experiment record",
      "",
      ...Object.entries(value.experiment_summary || {}).map(([key, count]) => `- ${prettyLabel(key)}: ${count}`),
      "",
      "## Recent research papers (2022 onward)",
      "",
      ...(papers.filter((paper) => paper.publication_year != null && paper.publication_year > 2021).map((paper) => {
        const link = safePaperUrl(paper.url);
        return `- [${paper.title}](${link || "#"}) — ${paper.publication_year}; ${paper.authors?.join(", ") || "Authors unavailable"}; ${paper.source_provider}`;
      })),
      "",
      "## Interpretation note",
      "",
      "The quality score is an automated assessment of the report and available research artifacts. It does not independently verify claims or replace appraisal of original sources and methods.",
      "",
    ];
    return lines.join("\n");
  }

  function downloadMarkdown() {
    if (!report) return;
    const blob = new Blob([reportAsMarkdown(report)], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    const slug = report.research_question.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 56) || "aura-research-report";
    anchor.href = url;
    anchor.download = `${slug}-report.md`;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  const dimensions = report ? Object.entries(report.quality?.dimensions || {}) : [];
  const executionStats = report ? Object.entries(report.execution_summary || {}) : [];
  const experimentStats = report ? Object.entries(report.experiment_summary || {}) : [];

  return <section className="page-section report-studio">
    <div className="page-heading">
      <div><div className="eyebrow"><Sparkles size={13} /> EVIDENCE-LED SYNTHESIS</div><h1>Research report studio</h1><p className="welcome-copy">Get a direct answer from the findings recorded for one research run, with supporting results and limitations.</p></div>
      <span className="report-studio-mark"><BookOpenCheck size={23} /></span>
    </div>
    <div className="report-launch panel">
      <div className="report-launch-copy"><div className="eyebrow">REPORT GENERATION</div><h2>Bring the investigation together.</h2><p>Select a research run to see its conclusion. The conclusion uses that run's recorded findings; if no findings were saved, AURA will say that no conclusion can be drawn.</p></div>
      <div className="report-launch-controls">
        <label htmlFor="report-run-select">Research run</label>
        <select id="report-run-select" value={selectedRunId} onChange={(event) => onSelectRun(event.target.value)}>
          <option value="">Choose a research run</option>
          {runs.map((run) => <option key={run.run_id} value={run.run_id}>{run.research_question.slice(0, 100)}</option>)}
        </select>
        <button className="primary-button" onClick={() => void generateReport()} disabled={!selectedRunId || loading}>
          {loading ? <><LoaderCircle size={15} className="spin" /> Building report…</> : <><FileText size={15} /> Generate comprehensive report</>}
        </button>
      </div>
      {selectedRun && <div className="report-selected-run"><span className="status-pill">{selectedRun.status || "status unavailable"}</span><span>{selectedRun.research_question}</span></div>}
      {error && <div className="error-message report-error"><AlertTriangle size={15} /> {error}</div>}
    </div>
    {!report && !loading && <div className="report-empty"><div className="report-empty-icon"><FileText size={24} /></div><strong>Select a research run to see its conclusion.</strong><p>The conclusion will be based on findings saved for that run. AURA will not invent an answer when findings are missing.</p></div>}
    {loading && <div className="report-loading"><LoaderCircle className="spin" size={22} /><strong>Assembling the research narrative</strong><span>Reviewing persisted findings and assessing report quality…</span></div>}
    {report && <div className="report-document">
      <header className="report-document-header">
        <div><div className="eyebrow"><CheckCircle2 size={13} /> REPORT GENERATED</div><h2>{report.research_question}</h2><p>Generated {report.generated_at ? new Date(report.generated_at).toLocaleString() : "just now"} · Report {report.report_id}</p></div>
        <div className="report-score"><span>QUALITY SCORE</span><strong>{scoreLabel(report.quality.overall_score)}</strong><small>Assessment signal, not a peer-review verdict</small></div>
      </header>
      <section className="report-summary-block"><div className="report-section-title"><span className="report-section-icon"><Sparkles size={15} /></span><div><span className="eyebrow">EXECUTIVE SYNTHESIS</span><h3>Conclusion</h3></div></div><p>{report.summary || "No summary was returned by the report builder."}</p></section>
      <section className="report-findings-block"><div className="report-section-title"><span className="report-section-icon"><BookOpenCheck size={15} /></span><div><span className="eyebrow">EVIDENCE SYNTHESIS</span><h3>Key findings</h3></div><span className="count-pill">{report.findings?.length || 0}</span></div>
        {report.findings?.length ? <ol className="report-findings">{report.findings.map((finding, index) => <li key={index}><span>{String(index + 1).padStart(2, "0")}</span><p>{finding}</p></li>)}</ol> : <p className="muted">No individual findings were returned.</p>}
      </section>
      <section className="report-quality-block"><div className="report-section-title"><span className="report-section-icon"><ShieldCheck size={15} /></span><div><span className="eyebrow">TRANSPARENCY & LIMITATIONS</span><h3>Research quality assessment</h3></div></div>
        <div className="quality-grid">{dimensions.map(([name, dimension]) => <article className="quality-card" key={name}><div><strong>{prettyLabel(name)}</strong><span>{scoreLabel(dimension.score)}</span></div><div className="quality-track"><i style={{ width: `${Math.max(0, Math.min(100, dimension.score * 100))}%` }} /></div><p>{dimension.details}</p>{dimension.warnings?.map((warning, index) => <small key={index}><AlertTriangle size={11} /> {warning}</small>)}</article>)}</div>
        {report.quality.warnings?.length > 0 && <ul className="report-warnings">{report.quality.warnings.map((warning, index) => <li key={index}><AlertTriangle size={13} /> {warning}</li>)}</ul>}
      </section>
      <section className="report-record-grid">
        <article className="report-record-card"><span className="eyebrow">EXECUTION RECORD</span><h3>Task outcomes</h3>{executionStats.length ? executionStats.map(([key, value]) => <div key={key}><span>{prettyLabel(key)}</span><strong>{value}</strong></div>) : <p className="muted">No execution summary available.</p>}</article>
        <article className="report-record-card"><span className="eyebrow">EXPERIMENT RECORD</span><h3>Experiment outcomes</h3>{experimentStats.length ? experimentStats.map(([key, value]) => <div key={key}><span>{prettyLabel(key)}</span><strong>{value}</strong></div>) : <p className="muted">No experiment summary available.</p>}</article>
      </section>
      <section className="report-papers-block">
        <div className="report-section-title"><span className="report-section-icon"><BookOpenCheck size={15} /></span><div><span className="eyebrow">FURTHER READING</span><h3>Recent research papers</h3></div><span className="count-pill">{papers.length}</span></div>
        <p className="report-papers-intro">Only papers published after 2021 (2022 onward) are shown. Records are discovered from the research question; verify publication details at the linked publisher or repository before citing.</p>
        {papersLoading && <p className="muted">Searching scholarly providers for recent related papers…</p>}
        {papersError && <p className="report-paper-error"><AlertTriangle size={13} /> {papersError}</p>}
        {!papersLoading && papers.length > 0 && <div className="report-papers-list">{papers.map((paper) => <article className="report-paper-card" key={paper.source_id}>
          <div><span className="evidence-year">{paper.publication_year || "Year unavailable"} · {paper.source_provider}</span><h4>{paper.title}</h4><p>{paper.authors?.length ? paper.authors.join(", ") : "Author metadata unavailable"}{paper.publisher ? ` · ${paper.publisher}` : ""}</p>{paper.abstract && <p className="report-paper-abstract">{paper.abstract.slice(0, 420)}{paper.abstract.length > 420 ? "…" : ""}</p>}</div>
          <div className="report-paper-links">{safePaperUrl(paper.url) && <a href={safePaperUrl(paper.url) || undefined} target="_blank" rel="noreferrer">Open paper <BookOpenCheck size={12} /></a>}{paper.doi && safePaperUrl(`https://doi.org/${paper.doi}`) && <a href={safePaperUrl(`https://doi.org/${paper.doi}`) || undefined} target="_blank" rel="noreferrer">DOI</a>}</div>
        </article>)}</div>}
        {!papersLoading && !papersError && papers.length === 0 && <p className="muted">No additional matching papers were returned by the scholarly providers.</p>}
      </section>
      <footer className="report-provenance"><ShieldCheck size={15} /><span><strong>Interpretation note</strong> The quality score is an automated assessment of the report and available research artifacts. It does not independently verify claims or replace appraisal of original sources and methods.</span></footer>
      <div className="report-actions"><div className="report-export-actions"><button className="secondary-button" onClick={downloadMarkdown}><Download size={13} /> Export Markdown</button><button className="secondary-button" onClick={() => window.print()}><Printer size={13} /> Print / Save PDF</button><button className="secondary-button" onClick={() => void generateReport()} disabled={loading}><RefreshCw size={13} /> Regenerate report</button></div><span>Run status at generation: {prettyLabel(report.run_status)}</span></div>
    </div>}
  </section>;
}
