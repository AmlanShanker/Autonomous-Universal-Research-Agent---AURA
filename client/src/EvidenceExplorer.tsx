import { useCallback, useEffect, useMemo, useState } from "react";
import { AlertTriangle, BookOpen, ExternalLink, FileSearch, LoaderCircle, RefreshCw, Search, ShieldCheck } from "lucide-react";

type ResearchSource = {
  source_id: string;
  canonical_id: string;
  title: string;
  authors: string[];
  abstract?: string | null;
  url: string;
  doi?: string | null;
  arxiv_id?: string | null;
  publisher?: string | null;
  publication_year?: number | null;
  source_provider: string;
  retrieved_at?: string;
  retrieved_query?: string | null;
  credibility_score: number;
  credibility_reasons: string[];
};

type RunOption = { run_id: string; research_question: string; status?: string };
type Tab = "evidence" | "recommended";

const API_URL = (import.meta.env.VITE_AURA_API_URL || "http://127.0.0.1:8000").replace(/\/$/, "");

async function getSources(path: string): Promise<ResearchSource[]> {
  const response = await fetch(`${API_URL}${path}`);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof payload.detail === "string" ? payload.detail : "Could not load scholarly sources.");
  return payload as ResearchSource[];
}

function safeExternalUrl(value?: string | null): string | null {
  if (!value) return null;
  try {
    const parsed = new URL(value);
    return parsed.protocol === "https:" || parsed.protocol === "http:" ? parsed.toString() : null;
  } catch {
    return null;
  }
}

function SourceCard({ source, recommended = false }: { source: ResearchSource; recommended?: boolean }) {
  const sourceUrl = safeExternalUrl(source.url);
  const doiUrl = source.doi ? safeExternalUrl(`https://doi.org/${source.doi}`) : null;
  const authors = source.authors?.length ? source.authors.join(", ") : "Author metadata unavailable";
  return <article className="evidence-card">
    <div className="evidence-card-top">
      <span className="evidence-provider">{source.source_provider || "scholarly source"}</span>
      <span className="evidence-year">{source.publication_year || "Year unavailable"}</span>
    </div>
    <h3>{source.title || "Untitled source"}</h3>
    <p className="evidence-authors">{authors}</p>
    {source.publisher && <p className="evidence-publisher">{source.publisher}</p>}
    {source.abstract ? <details className="evidence-abstract"><summary>View abstract and citation details</summary><p>{source.abstract}</p><div className="evidence-provenance"><span>Canonical ID: {source.canonical_id}</span><span>Metadata completeness: {Math.round((source.credibility_score || 0) * 100)}%</span>{source.credibility_reasons?.map((reason, index) => <small key={index}>{reason}</small>)}</div></details> : <p className="evidence-no-abstract">No abstract was provided by the source.</p>}
    <div className="evidence-card-actions">
      {sourceUrl && <a href={sourceUrl} target="_blank" rel="noreferrer"><ExternalLink size={13} /> Open publication</a>}
      {doiUrl && <a href={doiUrl} target="_blank" rel="noreferrer">DOI <ExternalLink size={12} /></a>}
      {source.arxiv_id && <span>arXiv: {source.arxiv_id}</span>}
      {recommended && <span className="evidence-match">Matched to this research question</span>}
    </div>
  </article>;
}

export default function EvidenceExplorer({ runs, selectedRunId, onSelectRun }: {
  runs: RunOption[];
  selectedRunId: string;
  onSelectRun: (runId: string) => void;
}) {
  const [tab, setTab] = useState<Tab>("evidence");
  const [sources, setSources] = useState<ResearchSource[]>([]);
  const [recommendations, setRecommendations] = useState<ResearchSource[]>([]);
  const [loading, setLoading] = useState(false);
  const [recommendationsLoading, setRecommendationsLoading] = useState(false);
  const [error, setError] = useState("");
  const [recommendationError, setRecommendationError] = useState("");
  const [search, setSearch] = useState("");
  const selectedRun = runs.find((run) => run.run_id === selectedRunId) || null;

  const loadEvidence = useCallback(async () => {
    if (!selectedRunId) { setSources([]); return; }
    setLoading(true);
    setError("");
    try {
      setSources((await getSources(`/research/runs/${encodeURIComponent(selectedRunId)}/sources`)).filter((source) => source.publication_year !== null && source.publication_year !== undefined && source.publication_year > 2021));
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Could not load evidence.");
    } finally {
      setLoading(false);
    }
  }, [selectedRunId]);

  const loadRecommendations = useCallback(async () => {
    if (!selectedRunId) { setRecommendations([]); return; }
    setRecommendationsLoading(true);
    setRecommendationError("");
    try {
      setRecommendations((await getSources(`/research/runs/${encodeURIComponent(selectedRunId)}/recommended-papers?limit=20`)).filter((source) => source.publication_year !== null && source.publication_year !== undefined && source.publication_year > 2021));
    } catch (caught) {
      setRecommendationError(caught instanceof Error ? caught.message : "Could not discover recent papers.");
    } finally {
      setRecommendationsLoading(false);
    }
  }, [selectedRunId]);

  useEffect(() => {
    setSources([]);
    setRecommendations([]);
    setSearch("");
    void loadEvidence();
  }, [loadEvidence]);

  useEffect(() => {
    if (tab === "recommended" && recommendations.length === 0 && !recommendationsLoading && !recommendationError) {
      void loadRecommendations();
    }
  }, [tab, recommendations.length, recommendationsLoading, recommendationError, loadRecommendations]);

  const visibleSources = useMemo(() => {
    const list = tab === "evidence" ? sources : recommendations;
    const query = search.trim().toLowerCase();
    if (!query) return list;
    return list.filter((source) => [source.title, source.abstract, source.publisher, ...(source.authors || [])].join(" ").toLowerCase().includes(query));
  }, [tab, sources, recommendations, search]);

  return <section className="page-section evidence-explorer">
    <div className="page-heading">
      <div><div className="eyebrow"><FileSearch size={13} /> SOURCE INTELLIGENCE</div><h1>Evidence explorer</h1><p className="welcome-copy">Inspect the papers used in an investigation, open citation details, and discover scholarly work published from 2022 onward related to the same question.</p></div>
      <span className="report-studio-mark"><BookOpen size={23} /></span>
    </div>
    <div className="evidence-toolbar panel">
      <div className="report-launch-controls">
        <label htmlFor="evidence-run-select">Research run</label>
        <select id="evidence-run-select" value={selectedRunId} onChange={(event) => onSelectRun(event.target.value)}>
          <option value="">Choose a research run</option>
          {runs.map((run) => <option key={run.run_id} value={run.run_id}>{run.research_question.slice(0, 110)}</option>)}
        </select>
      </div>
      {selectedRun && <p className="evidence-selected-question">{selectedRun.research_question}</p>}
      <div className="evidence-tabs" role="tablist" aria-label="Evidence collections">
        <button role="tab" aria-selected={tab === "evidence"} className={tab === "evidence" ? "active" : ""} onClick={() => setTab("evidence")}>Run evidence <span>{sources.length}</span></button>
        <button role="tab" aria-selected={tab === "recommended"} className={tab === "recommended" ? "active" : ""} onClick={() => setTab("recommended")}>Recent paper recommendations <span>{recommendations.length}</span></button>
      </div>
      <div className="evidence-search-row">
        <div className="search-field"><Search size={15} /><input aria-label="Filter scholarly papers" value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Filter by title, author, publisher, or abstract" /></div>
        <button className="secondary-button" onClick={() => tab === "evidence" ? void loadEvidence() : void loadRecommendations()} disabled={loading || recommendationsLoading || !selectedRunId}><RefreshCw size={13} /> Refresh</button>
      </div>
    </div>
    {!selectedRunId ? <div className="empty-state"><BookOpen size={25} /><strong>Select a research run</strong><span>Choose an investigation to inspect its source material.</span></div> :
      tab === "evidence" && loading ? <div className="empty-state"><LoaderCircle className="spin" /> Loading persisted sources…</div> :
      tab === "recommended" && recommendationsLoading ? <div className="empty-state"><LoaderCircle className="spin" /> Searching scholarly providers for recent papers…</div> :
      (tab === "evidence" ? error : recommendationError) ? <div className="error-message"><AlertTriangle size={15} /> {tab === "evidence" ? error : recommendationError}</div> :
      visibleSources.length ? <div className="evidence-list">{visibleSources.map((source) => <SourceCard key={source.source_id} source={source} recommended={tab === "recommended"} />)}</div> :
      <div className="empty-state"><ShieldCheck size={25} /><strong>{search ? "No matching papers" : tab === "evidence" ? "No persisted scholarly sources yet" : "No recent papers found"}</strong><span>{search ? "Try a broader search term." : tab === "evidence" ? "Sources appear here after literature-search tasks complete and persist their results." : "The providers returned no matching publications for this research question."}</span></div>}
    {tab === "recommended" && recommendations.length > 0 && <p className="evidence-disclaimer">Only papers published after 2021 (2022 onward) are shown. Recommendations are retrieved from scholarly providers and ordered by publication year, then metadata completeness. Confirm publication details and relevance at the linked publisher or repository before citing.</p>}
  </section>;
}
