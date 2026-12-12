"""Markdown and JSON formatting utilities for MarketBrief."""

from __future__ import annotations

from typing import Optional

from talent_scout.state import MarketBrief


def _fmt_money(amount: Optional[float], currency: str) -> str:
    if amount is None:
        return "N/A"
    return f"{currency} {amount:,.0f}"


def render_brief_markdown(brief: MarketBrief) -> str:
    """Render a MarketBrief Pydantic object into clean, client-ready Markdown."""
    m = brief.metrics
    lines: list[str] = []

    lines.append(f"# Talent Market Brief: {brief.role} — {brief.location}")
    lines.append("")
    lines.append(f"**Hiring Outlook:** `{brief.hiring_outlook}` — {brief.hiring_outlook_reason}")
    lines.append("")

    lines.append("## Executive Summary")
    lines.append(brief.summary)
    lines.append("")

    lines.append("## Key Insights")
    for idx, insight in enumerate(brief.insights, start=1):
        lines.append(
            f"{idx}. **[{insight.category.upper()} | Confidence: {insight.confidence} | "
            f"n={insight.evidence_count} postings]** {insight.finding} "
            f"*(Rationale: {insight.confidence_rationale})*"
        )
    lines.append("")

    lines.append("## Market Snapshot (Verified Numbers)")
    lines.append(f"- **Postings Fetched (Deduplicated):** {m.total_fetched}")
    lines.append(f"- **Relevant Postings Analysed:** {m.relevant_count}")
    if m.date_range.get("oldest") or m.date_range.get("newest"):
        lines.append(
            f"- **Posting Date Window:** {m.date_range.get('oldest', 'N/A')} to {m.date_range.get('newest', 'N/A')}"
        )
    if m.recency_breakdown:
        rec_parts = [f"{k}: {v}" for k, v in m.recency_breakdown.items()]
        lines.append(f"- **Recency Breakdown:** {', '.join(rec_parts)}")

    lines.append(
        f"- **Employer-Disclosed Pay:** {m.disclosed_count}/{m.relevant_count} "
        f"({m.disclosed_share_pct:.1f}%) in {m.currency} ({m.period})"
    )
    if m.salary_median is not None:
        lines.append(
            f"- **Compensation Range ({m.currency}/{m.period}):** "
            f"Median {_fmt_money(m.salary_median, m.currency)} | "
            f"Middle 50% (IQR): {_fmt_money(m.salary_p25, m.currency)} – {_fmt_money(m.salary_p75, m.currency)} | "
            f"Full Range: {_fmt_money(m.salary_min, m.currency)} – {_fmt_money(m.salary_max, m.currency)}"
        )
    else:
        lines.append(f"- **Compensation Range ({m.currency}/{m.period}):** Insufficient employer-disclosed pay data")

    if m.top_employers:
        emp_str = ", ".join(f"{e['company']} ({e['count']})" for e in m.top_employers[:6])
        lines.append(f"- **Top Hiring Employers:** {emp_str}")

    if m.top_skills:
        lines.append("")
        lines.append("### Most-Requested Skills (Counted Once Per Posting)")
        lines.append("| Skill | Postings | Share |")
        lines.append("| --- | ---: | ---: |")
        for sk in m.top_skills[:12]:
            lines.append(f"| {sk['skill']} | {sk['count']} | {sk['share_pct']:.1f}% |")

    lines.append("")
    lines.append("## Recommendations")
    rec = brief.recommendations
    lines.append(f"- **Suggested Job Title:** {rec.suggested_job_title}")
    lines.append(f"- **Recommended Salary Band:** {rec.salary_band}")
    lines.append(f"- **Top Skills to Lead JD With:** {', '.join(rec.top_skills_to_lead)}")
    lines.append(f"- **Campaign / Sourcing Tip:** {rec.sourcing_tip}")
    lines.append("")

    rn = brief.run_notes
    lines.append("## Run Notes & Audit Trail")
    lines.append(f"- **Postings Fetched / Analysed:** {rn.postings_fetched} / {rn.postings_analysed}")
    lines.append(f"- **Broadening Retries Used:** {rn.search_retries_used} of 2")
    if rn.questions_asked:
        lines.append("- **Clarifying Questions & Answers:**")
        for qa in rn.questions_asked:
            lines.append(f"  - *Q:* {qa.question} → *A:* {qa.answer}")
    else:
        lines.append("- **Clarifying Questions:** None (request was clear)")

    if rn.assumptions:
        lines.append("- **Assumptions:**")
        for a in rn.assumptions:
            lines.append(f"  - {a}")
    if rn.data_limitations:
        lines.append("- **Data Limitations:**")
        for d in rn.data_limitations:
            lines.append(f"  - {d}")

    return "\n".join(lines) + "\n"
