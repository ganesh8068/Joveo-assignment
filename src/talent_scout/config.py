"""Configuration, confidence thresholds, FX rates, and Groq LLM helpers."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

# Confidence tag thresholds (documented in README.md and WRITEUP.md)
CONFIDENCE_HIGH_MIN_POSTINGS = 30
CONFIDENCE_MEDIUM_MIN_POSTINGS = 10
CONFIDENCE_HIGH_MIN_DISCLOSED_COUNT = 10
CONFIDENCE_HIGH_MIN_DISCLOSED_SHARE_PCT = 30.0
CONFIDENCE_MEDIUM_MIN_DISCLOSED_COUNT = 3
CONFIDENCE_MEDIUM_MIN_DISCLOSED_SHARE_PCT = 10.0

# Static approximate FX rates relative to USD for cross-currency normalization.
# Used when the user requests a currency different from the local job board's native currency.
USD_PER_UNIT: dict[str, float] = {
    "USD": 1.0,
    "INR": 0.0119,   # ~84 INR per USD
    "GBP": 1.27,     # ~0.79 GBP per USD
    "EUR": 1.08,     # ~0.93 EUR per USD
    "CAD": 0.73,     # ~1.37 CAD per USD
    "AUD": 0.65,     # ~1.54 AUD per USD
    "SGD": 0.74,     # ~1.35 SGD per USD
    "CHF": 1.13,
    "PLN": 0.25,
    "BRL": 0.18,
    "ZAR": 0.055,
    "NZD": 0.60,
    "MXN": 0.05,
}

# Adzuna country code -> native currency
COUNTRY_TO_CURRENCY: dict[str, str] = {
    "us": "USD",
    "in": "INR",
    "gb": "GBP",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "it": "EUR",
    "es": "EUR",
    "at": "EUR",
    "be": "EUR",
    "ca": "CAD",
    "au": "AUD",
    "sg": "SGD",
    "ch": "CHF",
    "pl": "PLN",
    "br": "BRL",
    "za": "ZAR",
    "nz": "NZD",
    "mx": "MXN",
}


class Settings(BaseSettings):
    """Application settings loaded from environment variables or `.env`."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    groq_fallback_model: str = "openai/gpt-oss-20b"

    adzuna_app_id: str = ""
    adzuna_app_key: str = ""

    default_currency: str = "USD"
    target_postings: int = 50
    min_postings_threshold: int = 15
    batch_size: int = 40
    max_search_retries: int = 2
    api_timeout_seconds: float = 15.0


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()


def build_chat_model(
    temperature: float = 0.0,
    use_fallback: bool = True,
) -> BaseChatModel:
    """Create a Groq chat model with optional smaller fallback model."""
    settings = get_settings()
    primary = ChatGroq(
        model=settings.groq_model,
        api_key=settings.groq_api_key or "missing-key",
        temperature=temperature,
        max_retries=2,
    )
    if not use_fallback or not settings.groq_fallback_model:
        return primary
    fallback = ChatGroq(
        model=settings.groq_fallback_model,
        api_key=settings.groq_api_key or "missing-key",
        temperature=temperature,
        max_retries=2,
    )
    return primary.with_fallbacks([fallback])


@retry(
    stop=stop_after_attempt(2),
    wait=wait_exponential(multiplier=1, min=1, max=4),
    reraise=True,
)
def invoke_structured_with_retry(
    schema: type[T],
    messages: list[BaseMessage],
    temperature: float = 0.0,
) -> T:
    """Invoke Groq structured output (json_schema -> fallback model) with retries."""
    settings = get_settings()
    primary_llm = ChatGroq(
        model=settings.groq_model,
        api_key=settings.groq_api_key or "missing-key",
        temperature=temperature,
        max_retries=1,
    )
    primary = primary_llm.with_structured_output(schema, method="json_schema")

    if settings.groq_fallback_model:
        fallback_llm = ChatGroq(
            model=settings.groq_fallback_model,
            api_key=settings.groq_api_key or "missing-key",
            temperature=temperature,
            max_retries=1,
        )
        fallback_json = fallback_llm.with_structured_output(schema, method="json_schema")
        fallback_fc = primary_llm.with_structured_output(schema, method="function_calling")
        runnable: Any = primary.with_fallbacks([fallback_json, fallback_fc])
    else:
        runnable = primary

    result = runnable.invoke(messages)
    if isinstance(result, schema):
        return result
    return schema.model_validate(result)
