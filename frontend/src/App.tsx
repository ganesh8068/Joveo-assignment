import { FormEvent, useEffect, useState } from "react";
import type { MarketBrief, RunResponse } from "./types";

function formatMoney(val: number | null | undefined, currency: string): string {
  if (val === null || val === undefined) return "N/A";
  return `${currency} ${Math.round(val).toLocaleString()}`;
}

function downloadFile(content: string, filename: string, mimeType: string) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export default function App() {
  const [role, setRole] = useState("");
  const [location, setLocation] = useState("");
  const [seniority, setSeniority] = useState("");
  const [workMode, setWorkMode] = useState("");
  const [currency, setCurrency] = useState("");
  const [extraContext, setExtraContext] = useState("");
  const [userId, setUserId] = useState("default_user");
  const [requirePlanApproval, setRequirePlanApproval] = useState(false);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [runState, setRunState] = useState<RunResponse | null>(null);
  const [savedPrefs, setSavedPrefs] = useState<Record<string, unknown> | null>(null);

  // HITL state: clarification answers
  const [answers, setAnswers] = useState<string[]>([]);
  // HITL state: plan approval fields
  const [planVariants, setPlanVariants] = useState("");
  const [planLocation, setPlanLocation] = useState("");
  const [planDays, setPlanDays] = useState(30);
  const [planTarget, setPlanTarget] = useState(50);

  useEffect(() => {
    const uid = userId.trim() || "default_user";
    fetch(`/api/preferences/${encodeURIComponent(uid)}`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (data) setSavedPrefs(data.preferences ?? null);
      })
      .catch(() => {
        /* ignore offline probe during startup */
      });
  }, [userId]);

  function syncInterruptDefaults(res: RunResponse) {
    const intr = res.interrupt_payload;
    if (!intr) return;
    if (intr.type === "clarification") {
      setAnswers((intr.questions ?? []).map(() => ""));
    } else if (intr.type === "plan_approval" && intr.search_plan) {
      setPlanVariants((intr.search_plan.title_variants ?? []).join(", "));
      setPlanLocation(intr.search_plan.location ?? "");
      setPlanDays(intr.search_plan.max_days_old ?? 30);
      setPlanTarget(intr.search_plan.target_postings ?? 50);
    }
  }

  async function handleStartRun(e: FormEvent) {
    e.preventDefault();
    if (!role.trim() || !location.trim()) {
      setError("Please enter both a Role and a Location.");
      return;
    }

    setLoading(true);
    setError(null);
    setRunState(null);

    try {
      const resp = await fetch("/api/runs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          role: role.trim(),
          location: location.trim(),
          seniority: seniority.trim() || null,
          work_mode: workMode || null,
          currency: currency.trim().toUpperCase() || null,
          extra_context: extraContext.trim() || null,
          user_id: userId.trim() || "default_user",
          require_plan_approval: requirePlanApproval,
        }),
      });
      if (!resp.ok) {
        throw new Error(`API error (${resp.status}): ${await resp.text()}`);
      }
      const data: RunResponse = await resp.json();
      setRunState(data);
      setSavedPrefs(data.preferences ?? savedPrefs);
      syncInterruptDefaults(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start market scout run.");
    } finally {
      setLoading(false);
    }
  }

  async function handleResumeClarify(e: FormEvent) {
    e.preventDefault();
    if (!runState) return;
    setLoading(true);
    setError(null);

    try {
      const resp = await fetch(`/api/runs/${encodeURIComponent(runState.thread_id)}/resume`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ resume: { answers } }),
      });
      if (!resp.ok) {
        throw new Error(`Resume error (${resp.status}): ${await resp.text()}`);
      }
      const data: RunResponse = await resp.json();
      setRunState(data);
      setSavedPrefs(data.preferences ?? savedPrefs);
      syncInterruptDefaults(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to resume run.");
    } finally {
      setLoading(false);
    }
  }

  async function handleResumePlan(e: FormEvent) {
    e.preventDefault();
    if (!runState) return;
    setLoading(true);
    setError(null);

    const variants = planVariants
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);

    try {
      const resp = await fetch(`/api/runs/${encodeURIComponent(runState.thread_id)}/resume`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          resume: {
            title_variants: variants,
            location: planLocation.trim(),
            max_days_old: Number(planDays) || 30,
            target_postings: Number(planTarget) || 50,
          },
        }),
      });
      if (!resp.ok) {
        throw new Error(`Resume error (${resp.status}): ${await resp.text()}`);
      }
      const data: RunResponse = await resp.json();
      setRunState(data);
      setSavedPrefs(data.preferences ?? savedPrefs);
      syncInterruptDefaults(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to approve plan.");
    } finally {
      setLoading(false);
    }
  }

  function applyPreset(presetRole: string, presetLoc: string) {
    setRole(presetRole);
    setLocation(presetLoc);
    setSeniority("");
    setWorkMode("");
    setCurrency("");
    setExtraContext("");
    setError(null);
  }

  const brief: MarketBrief | null | undefined = runState?.market_brief;

  return (
    <div className="page">
      <header className="topbar">
        <div>
          <h1>Talent Market Scout Agent</h1>
          <p className="subtitle">
            Human-in-the-loop LangGraph agent turning hiring requests into evidence-backed market briefs.
          </p>
        </div>
        <div className="memory-pill">
          <span className="muted">Store ({userId || "default_user"}):</span>{" "}
          {savedPrefs && savedPrefs.currency ? (
            <strong>Preferred currency: {String(savedPrefs.currency)}</strong>
          ) : (
            <span>No saved preference yet</span>
          )}
        </div>
      </header>

      <section className="card">
        <div className="card-header-row">
          <h2>1. Hiring Request</h2>
          <div className="presets">
            <span className="muted">Presets:</span>
            <button type="button" className="btn-ghost" onClick={() => applyPreset("Data Analyst", "Bangalore")}>
              Data Analyst · Bangalore
            </button>
            <button type="button" className="btn-ghost" onClick={() => applyPreset("Engineer", "Texas")}>
              Engineer · Texas (HITL)
            </button>
          </div>
        </div>

        <form onSubmit={handleStartRun} className="form-grid">
          <label>
            Role *
            <input
              type="text"
              value={role}
              onChange={(e) => setRole(e.target.value)}
              placeholder="e.g., Data Analyst or Engineer"
              disabled={loading}
            />
          </label>
          <label>
            Location *
            <input
              type="text"
              value={location}
              onChange={(e) => setLocation(e.target.value)}
              placeholder="e.g., Bangalore or Texas"
              disabled={loading}
            />
          </label>
          <label>
            Seniority (optional)
            <input
              type="text"
              value={seniority}
              onChange={(e) => setSeniority(e.target.value)}
              placeholder="e.g., Senior, Mid-level"
              disabled={loading}
            />
          </label>
          <label>
            Work Mode (optional)
            <select value={workMode} onChange={(e) => setWorkMode(e.target.value)} disabled={loading}>
              <option value="">Unspecified</option>
              <option value="remote">Remote</option>
              <option value="hybrid">Hybrid</option>
              <option value="onsite">On-site</option>
              <option value="any">Any</option>
            </select>
          </label>
          <label>
            Currency (optional)
            <input
              type="text"
              value={currency}
              onChange={(e) => setCurrency(e.target.value)}
              placeholder="Auto / USD / INR / GBP"
              disabled={loading}
            />
          </label>
          <label>
            User ID (Store Memory)
            <input
              type="text"
              value={userId}
              onChange={(e) => setUserId(e.target.value)}
              placeholder="default_user"
              disabled={loading}
            />
          </label>
          <label className="span-2">
            Extra Context (optional)
            <input
              type="text"
              value={extraContext}
              onChange={(e) => setExtraContext(e.target.value)}
              placeholder="Domain requirements, niche skills, or campaign notes..."
              disabled={loading}
            />
          </label>

          <div className="form-actions span-2">
            <label className="checkbox-row">
              <input
                type="checkbox"
                checked={requirePlanApproval}
                onChange={(e) => setRequirePlanApproval(e.target.checked)}
                disabled={loading}
              />
              <span>Pause to approve search plan before fetching (2nd HITL step)</span>
            </label>
            <button type="submit" className="btn-primary" disabled={loading}>
              {loading ? "Running Agent..." : "Scout Market"}
            </button>
          </div>
        </form>
      </section>

      {error && <div className="alert alert-error">{error}</div>}

      {runState?.status === "interrupted" && runState.interrupt_payload?.type === "clarification" && (
        <section className="card card-pause">
          <div className="pause-badge">HITL Pause · Thread {runState.thread_id}</div>
          <h2>2. Clarify Hiring Request</h2>
          <p className="muted">{runState.interrupt_payload.reason}</p>

          <form onSubmit={handleResumeClarify} className="stack">
            {(runState.interrupt_payload.questions ?? []).map((q, idx) => (
              <label key={idx}>
                {idx + 1}. {q}
                <input
                  type="text"
                  value={answers[idx] ?? ""}
                  onChange={(e) => {
                    const next = [...answers];
                    next[idx] = e.target.value;
                    setAnswers(next);
                  }}
                  placeholder="Enter your answer (or leave blank to use default assumption)"
                  disabled={loading}
                />
              </label>
            ))}
            <div>
              <button type="submit" className="btn-primary" disabled={loading}>
                {loading ? "Resuming Graph..." : "Submit Answers & Resume"}
              </button>
            </div>
          </form>
        </section>
      )}

      {runState?.status === "interrupted" && runState.interrupt_payload?.type === "plan_approval" && (
        <section className="card card-pause">
          <div className="pause-badge">HITL Pause (Plan Approval) · Thread {runState.thread_id}</div>
          <h2>Review & Approve Search Plan</h2>
          <form onSubmit={handleResumePlan} className="form-grid">
            <label className="span-2">
              Title Variants (comma-separated)
              <input
                type="text"
                value={planVariants}
                onChange={(e) => setPlanVariants(e.target.value)}
                disabled={loading}
              />
            </label>
            <label>
              Location (`where`)
              <input
                type="text"
                value={planLocation}
                onChange={(e) => setPlanLocation(e.target.value)}
                disabled={loading}
              />
            </label>
            <label>
              Max Days Old
              <input
                type="number"
                min={1}
                max={180}
                value={planDays}
                onChange={(e) => setPlanDays(Number(e.target.value))}
                disabled={loading}
              />
            </label>
            <label>
              Target Postings
              <input
                type="number"
                min={10}
                max={300}
                value={planTarget}
                onChange={(e) => setPlanTarget(Number(e.target.value))}
                disabled={loading}
              />
            </label>
            <div className="form-actions span-2">
              <button type="submit" className="btn-primary" disabled={loading}>
                {loading ? "Fetching & Analysing..." : "Approve & Fetch Postings"}
              </button>
            </div>
          </form>
        </section>
      )}

      {brief && (
        <section className="brief-section">
          <div className="card">
            <div className="brief-header">
              <div>
                <h2>
                  Market Brief: {brief.role} — {brief.location}
                </h2>
                <div className="outlook-row">
                  <span className={`outlook-pill outlook-${brief.hiring_outlook.toLowerCase().replace(/\s+/g, "-")}`}>
                    {brief.hiring_outlook}
                  </span>
                  <span>{brief.hiring_outlook_reason}</span>
                </div>
              </div>
              <div className="export-buttons">
                <button
                  type="button"
                  className="btn-ghost"
                  onClick={() => downloadFile(runState?.brief_markdown ?? "", "market_brief.md", "text/markdown")}
                >
                  Download .md
                </button>
                <button
                  type="button"
                  className="btn-ghost"
                  onClick={() =>
                    downloadFile(JSON.stringify(brief, null, 2), "market_brief.json", "application/json")
                  }
                >
                  Download .json
                </button>
              </div>
            </div>

            <p className="summary-text">{brief.summary}</p>

            <div className="kpi-grid">
              <div className="kpi">
                <span className="kpi-label">Relevant Postings</span>
                <strong className="kpi-value">{brief.metrics.relevant_count}</strong>
                <span className="kpi-sub">{brief.metrics.total_fetched} fetched (deduped)</span>
              </div>
              <div className="kpi">
                <span className="kpi-label">Employer-Disclosed Pay</span>
                <strong className="kpi-value">{brief.metrics.disclosed_share_pct.toFixed(1)}%</strong>
                <span className="kpi-sub">
                  {brief.metrics.disclosed_count} of {brief.metrics.relevant_count} postings
                </span>
              </div>
              <div className="kpi">
                <span className="kpi-label">Median Annual Pay</span>
                <strong className="kpi-value">
                  {formatMoney(brief.metrics.salary_median, brief.metrics.currency)}
                </strong>
                <span className="kpi-sub">
                  IQR: {formatMoney(brief.metrics.salary_p25, brief.metrics.currency)} –{" "}
                  {formatMoney(brief.metrics.salary_p75, brief.metrics.currency)}
                </span>
              </div>
              <div className="kpi">
                <span className="kpi-label">Broadening Retries</span>
                <strong className="kpi-value">{brief.run_notes.search_retries_used} / 2</strong>
                <span className="kpi-sub">
                  {brief.metrics.date_range.oldest ?? "N/A"} → {brief.metrics.date_range.newest ?? "N/A"}
                </span>
              </div>
            </div>
          </div>

          <div className="card">
            <h3>Key Evidence-Backed Insights</h3>
            <ul className="insights-list">
              {brief.insights.map((ins, i) => (
                <li key={i} className="insight-item">
                  <div className="insight-badges">
                    <span className="cat-pill">{ins.category.toUpperCase()}</span>
                    <span className={`conf-pill conf-${ins.confidence.toLowerCase()}`}>{ins.confidence}</span>
                    <span className="count-pill">n={ins.evidence_count} postings</span>
                  </div>
                  <p>{ins.finding}</p>
                  <small className="muted">Threshold rationale: {ins.confidence_rationale}</small>
                </li>
              ))}
            </ul>
          </div>

          <div className="two-col">
            <div className="card">
              <h3>Most-Requested Skills (1x per posting)</h3>
              {brief.metrics.top_skills.length > 0 ? (
                <table>
                  <thead>
                    <tr>
                      <th>Skill</th>
                      <th className="num">Postings</th>
                      <th className="num">Share</th>
                    </tr>
                  </thead>
                  <tbody>
                    {brief.metrics.top_skills.slice(0, 12).map((sk) => (
                      <tr key={sk.skill}>
                        <td>{sk.skill}</td>
                        <td className="num">{sk.count}</td>
                        <td className="num">{sk.share_pct.toFixed(1)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              ) : (
                <p className="muted">No skills extracted.</p>
              )}
            </div>

            <div className="card">
              <h3>Top Hiring Employers</h3>
              {brief.metrics.top_employers.length > 0 ? (
                <table>
                  <thead>
                    <tr>
                      <th>Employer</th>
                      <th className="num">Postings</th>
                    </tr>
                  </thead>
                  <tbody>
                    {brief.metrics.top_employers.map((emp) => (
                      <tr key={emp.company}>
                        <td>{emp.company}</td>
                        <td className="num">{emp.count}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              ) : (
                <p className="muted">No named employer concentrations found.</p>
              )}
            </div>
          </div>

          <div className="card">
            <h3>Client Recommendations</h3>
            <div className="rec-grid">
              <div>
                <span className="muted">Suggested Job Title</span>
                <p><strong>{brief.recommendations.suggested_job_title}</strong></p>
              </div>
              <div>
                <span className="muted">Recommended Salary Band</span>
                <p><strong>{brief.recommendations.salary_band}</strong></p>
              </div>
              <div className="span-2">
                <span className="muted">Top Skills to Lead Job Description With</span>
                <p>{brief.recommendations.top_skills_to_lead.join(" · ")}</p>
              </div>
              <div className="span-2">
                <span className="muted">Campaign / Sourcing Tip</span>
                <p>{brief.recommendations.sourcing_tip}</p>
              </div>
            </div>
          </div>

          <details className="card">
            <summary><strong>Run Notes & Audit Trail</strong></summary>
            <div className="audit-body">
              <p>
                <strong>Clarifying Questions:</strong>{" "}
                {brief.run_notes.questions_asked.length === 0 ? "None (request was clear)" : ""}
              </p>
              {brief.run_notes.questions_asked.length > 0 && (
                <ul>
                  {brief.run_notes.questions_asked.map((qa, idx) => (
                    <li key={idx}>
                      <em>Q:</em> {qa.question} → <strong>A:</strong> {qa.answer}
                    </li>
                  ))}
                </ul>
              )}
              {brief.run_notes.assumptions.length > 0 && (
                <>
                  <p><strong>Assumptions:</strong></p>
                  <ul>
                    {brief.run_notes.assumptions.map((a, i) => (
                      <li key={i}>{a}</li>
                    ))}
                  </ul>
                </>
              )}
              {brief.run_notes.data_limitations.length > 0 && (
                <>
                  <p><strong>Data Limitations:</strong></p>
                  <ul>
                    {brief.run_notes.data_limitations.map((d, i) => (
                      <li key={i}>{d}</li>
                    ))}
                  </ul>
                </>
              )}
            </div>
          </details>
        </section>
      )}
    </div>
  );
}
