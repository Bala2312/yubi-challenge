"""Application configuration loading with environment-variable overrides.

Precedence (highest last): defaults in app.yaml  ->  env vars (SENTINEL_*).
Keeping config in one typed object makes behaviour reproducible and testable.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_APP_CONFIG = REPO_ROOT / "configs" / "app.yaml"


class IngestionCfg(BaseModel):
    max_turns_per_conversation: int = 2000
    max_chars_per_turn: int = 20000
    dedupe_window: int = 100000
    allow_out_of_order: bool = True


class PreprocessingCfg(BaseModel):
    normalize_unicode: bool = True
    collapse_whitespace: bool = True
    lowercase_for_matching: bool = True


class LLMJudgeCfg(BaseModel):
    model: str = "claude-opus-5-5"
    effort: str = "medium"
    # uncertain_only: judge only conversations other layers marked uncertain
    # (cost control at 100k calls/day); all: judge every conversation.
    mode: str = "uncertain_only"
    timeout_s: float = 60.0
    max_retries: int = 2
    breaker_failures: int = 5
    breaker_reset_s: float = 60.0


class DetectionCfg(BaseModel):
    enable_rules: bool = True
    enable_ml: bool = True
    enable_llm_judge: bool = False
    llm_judge: LLMJudgeCfg = LLMJudgeCfg()


class PolicyCfg(BaseModel):
    config_path: str = "configs/policies.yaml"
    on_missing_config: str = "fail_closed"


class EvaluationCfg(BaseModel):
    review_low: float = 0.35
    review_high: float = 0.65


class SecurityCfg(BaseModel):
    redact_pii_in_logs: bool = True
    pii_categories: list[str] = Field(default_factory=list)
    pii_allowlist: list[str] = Field(default_factory=list)
    retention_days: int = 365


class PerformanceCfg(BaseModel):
    worker_concurrency: int = 8
    queue_max: int = 5000


class AppConfig(BaseModel):
    version: str = "1.0.0"
    ingestion: IngestionCfg = IngestionCfg()
    preprocessing: PreprocessingCfg = PreprocessingCfg()
    detection: DetectionCfg = DetectionCfg()
    policy: PolicyCfg = PolicyCfg()
    evaluation: EvaluationCfg = EvaluationCfg()
    security: SecurityCfg = SecurityCfg()
    performance: PerformanceCfg = PerformanceCfg()

    def policy_path(self) -> Path:
        p = Path(self.policy.config_path)
        return p if p.is_absolute() else REPO_ROOT / p


def _apply_env_overrides(data: dict[str, Any]) -> dict[str, Any]:
    """Override nested keys via SENTINEL_<SECTION>__<KEY> env vars."""
    for env_key, raw in os.environ.items():
        if not env_key.startswith("SENTINEL_"):
            continue
        path = env_key[len("SENTINEL_") :].lower().split("__")
        node = data
        for part in path[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                break
        else:
            node[path[-1]] = _coerce(raw)
    return data


def _coerce(raw: str) -> Any:
    low = raw.lower()
    if low in {"true", "false"}:
        return low == "true"
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def load_config(path: str | Path | None = None) -> AppConfig:
    cfg_path = Path(path) if path else DEFAULT_APP_CONFIG
    data: dict[str, Any] = {}
    if cfg_path.exists():
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    data = _apply_env_overrides(data)
    return AppConfig.model_validate(data)


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    return load_config()
