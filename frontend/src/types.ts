export type ConfidenceLevel = "High" | "Medium" | "Low";
export type HiringOutlook = "Favourable" | "Competitive" | "Hard to fill";

export interface ClarificationQA {
  question: string;
  answer: string;
}

export interface BriefInsight {
  category: "demand" | "compensation" | "skills" | "competition";
  finding: string;
  evidence_count: number;
  confidence: ConfidenceLevel;
  confidence_rationale: string;
}

export interface BriefRecommendations {
  suggested_job_title: string;
  salary_band: string;
  top_skills_to_lead: string[];
  sourcing_tip: string;
}

export interface AggregatedMetrics {
  total_fetched: number;
  relevant_count: number;
  date_range: { oldest?: string | null; newest?: string | null };
  recency_breakdown: Record<string, number>;
  top_employers: Array<{ company: string; count: number }>;
  currency: string;
  period: string;
  disclosed_count: number;
  predicted_only_count: number;
  missing_count: number;
  disclosed_share_pct: number;
  salary_min?: number | null;
  salary_p25?: number | null;
  salary_median?: number | null;
  salary_p75?: number | null;
  salary_max?: number | null;
  salary_notes: string[];
  top_skills: Array<{ skill: string; count: number; share_pct: number }>;
  qualitative_themes: string[];
}

export interface RunNotes {
  questions_asked: ClarificationQA[];
  postings_fetched: number;
  postings_analysed: number;
  search_retries_used: number;
  search_queries_run: string[];
  assumptions: string[];
  data_limitations: string[];
}

export interface MarketBrief {
  role: string;
  location: string;
  summary: string;
  insights: BriefInsight[];
  recommendations: BriefRecommendations;
  hiring_outlook: HiringOutlook;
  hiring_outlook_reason: string;
  metrics: AggregatedMetrics;
  run_notes: RunNotes;
}

export interface SearchPlan {
  primary_role: string;
  title_variants: string[];
  location: string;
  country_code: string;
  max_days_old: number;
  target_postings: number;
  work_mode_filter?: string | null;
  broadening_notes: string[];
}

export interface InterruptPayload {
  type: "clarification" | "plan_approval";
  reason?: string;
  questions?: string[];
  search_plan?: SearchPlan;
  instructions?: string;
}

export interface RunResponse {
  thread_id: string;
  status: "interrupted" | "completed";
  interrupt_payload?: InterruptPayload | null;
  market_brief?: MarketBrief | null;
  brief_markdown: string;
  preferences?: Record<string, unknown> | null;
}
