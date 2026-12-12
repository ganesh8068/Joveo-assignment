"""LangChain tools for fetching job market data."""

from talent_scout.tools.jobs_api import (
    deduplicate_postings,
    normalize_adzuna_posting,
    search_jobs,
)

__all__ = ["search_jobs", "normalize_adzuna_posting", "deduplicate_postings"]
