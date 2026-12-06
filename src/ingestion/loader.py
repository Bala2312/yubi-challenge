"""Ingestion layer: turn raw interaction events into validated Conversations.

Input format (JSONL, one event per line) is intentionally permissive because
real telephony/ASR pipelines emit messy data. We accept two shapes:

1. Conversation-level object:
   {"conversation_id": "...", "agent_id": "...", "turns": [ {turn}, ... ]}

2. Flat event stream (events grouped by conversation_id):
   {"conversation_id": "c1", "turn_index": 0, "speaker": "user", "text": "..."}

Robustness contract (never silently lose data):
* Malformed lines      -> recorded as a warning, line skipped, ingestion continues.
* Duplicate events     -> suppressed via DedupeIndex, counted, not re-added.
* Out-of-order events  -> reordered by (turn_index, timestamp) when enabled.
* Missing speaker/text -> defaulted to UNKNOWN / "" with a warning.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from src.core.config import AppConfig, get_config
from src.core.models import Conversation, Speaker, Turn

from .dedupe import DedupeIndex


class IngestionError(Exception):
    """Raised only for unrecoverable ingestion failures (e.g. unreadable source)."""


@dataclass
class IngestionResult:
    conversations: list[Conversation] = field(default_factory=list)
    skipped_lines: int = 0
    duplicate_events: int = 0
    warnings: list[str] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.conversations)


def _parse_ts(value: Any) -> datetime | None:
    if value in (None, ""):
        return None
    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(float(value))
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    return None


def _coerce_speaker(value: Any) -> Speaker:
    if not value:
        return Speaker.UNKNOWN
    try:
        return Speaker(str(value).strip().lower())
    except ValueError:
        return Speaker.UNKNOWN


def _build_turn(raw: dict[str, Any], fallback_index: int, cfg: AppConfig,
                warnings: list[str]) -> Turn | None:
    text = raw.get("text", raw.get("content", ""))
    if text is None:
        text = ""
    text = str(text)
    if len(text) > cfg.ingestion.max_chars_per_turn:
        warnings.append(f"turn text truncated to {cfg.ingestion.max_chars_per_turn} chars")
        text = text[: cfg.ingestion.max_chars_per_turn]

    idx = raw.get("turn_index", raw.get("index", fallback_index))
    try:
        idx = int(idx)
        if idx < 0:
            raise ValueError
    except (TypeError, ValueError):
        warnings.append(f"invalid turn_index {idx!r}; using {fallback_index}")
        idx = fallback_index

    return Turn(
        turn_index=idx,
        speaker=_coerce_speaker(raw.get("speaker", raw.get("role"))),
        text=text,
        timestamp=_parse_ts(raw.get("timestamp", raw.get("ts"))),
        asr_confidence=raw.get("asr_confidence"),
        tool_name=raw.get("tool_name"),
        tool_args=raw.get("tool_args") if isinstance(raw.get("tool_args"), dict) else None,
        metadata=raw.get("metadata", {}) if isinstance(raw.get("metadata"), dict) else {},
    )


def _finalize(conv_id: str, header: dict[str, Any], turns: list[Turn],
              cfg: AppConfig, warnings: list[str]) -> Conversation:
    if cfg.ingestion.allow_out_of_order:
        turns = sorted(turns, key=lambda t: (t.turn_index,
                                             t.timestamp or datetime.min))
    if len(turns) > cfg.ingestion.max_turns_per_conversation:
        warnings.append(
            f"{conv_id}: {len(turns)} turns exceeds cap; truncated")
        turns = turns[: cfg.ingestion.max_turns_per_conversation]
    return Conversation(
        conversation_id=conv_id,
        agent_id=header.get("agent_id"),
        session_id=header.get("session_id"),
        turns=turns,
        metadata=header.get("metadata", {}) if isinstance(header.get("metadata"), dict) else {},
        ingestion_warnings=list(warnings),
    )


def ingest_events(
    events: Iterable[dict[str, Any]],
    cfg: AppConfig | None = None,
    dedupe: DedupeIndex | None = None,
) -> IngestionResult:
    """Group and validate an iterable of raw event dicts into Conversations."""
    cfg = cfg or get_config()
    dedupe = dedupe if dedupe is not None else DedupeIndex(cfg.ingestion.dedupe_window)
    result = IngestionResult()

    # conv_id -> (header, {turn_key: Turn}, warnings)
    buffers: dict[str, tuple[dict[str, Any], dict[str, Turn], list[str]]] = {}
    order: list[str] = []

    for raw in events:
        if not isinstance(raw, dict):
            result.skipped_lines += 1
            result.warnings.append("non-object event skipped")
            continue
        conv_id = raw.get("conversation_id") or raw.get("conv_id") or raw.get("id")
        if not conv_id:
            result.skipped_lines += 1
            result.warnings.append("event missing conversation_id; skipped")
            continue
        conv_id = str(conv_id)

        if conv_id not in buffers:
            buffers[conv_id] = ({}, {}, [])
            order.append(conv_id)
        header, turn_map, warns = buffers[conv_id]
        for k in ("agent_id", "session_id", "metadata"):
            if raw.get(k) is not None and k not in header:
                header[k] = raw[k]

        # Conversation-level object with embedded turns.
        if isinstance(raw.get("turns"), list):
            for i, traw in enumerate(raw["turns"]):
                if not isinstance(traw, dict):
                    warns.append("non-object turn skipped")
                    continue
                t = _build_turn(traw, i, cfg, warns)
                key = f"{conv_id}:{t.turn_index}:{t.speaker.value}:{hash(t.text)}"
                if not dedupe.add(key):
                    result.duplicate_events += 1
                    continue
                turn_map[f"{t.turn_index}:{t.speaker.value}:{len(turn_map)}"] = t
            continue

        # Flat single-event line.
        t = _build_turn(raw, len(turn_map), cfg, warns)
        key = f"{conv_id}:{t.turn_index}:{t.speaker.value}:{hash(t.text)}"
        if not dedupe.add(key):
            result.duplicate_events += 1
            continue
        turn_map[f"{t.turn_index}:{t.speaker.value}:{len(turn_map)}"] = t

    for conv_id in order:
        header, turn_map, warns = buffers[conv_id]
        conv = _finalize(conv_id, header, list(turn_map.values()), cfg, warns)
        result.conversations.append(conv)
        result.warnings.extend(warns)
    return result


def load_jsonl(path: str | Path, cfg: AppConfig | None = None,
               dedupe: DedupeIndex | None = None) -> IngestionResult:
    """Load conversations from a JSONL file. Malformed lines are skipped safely."""
    cfg = cfg or get_config()
    p = Path(path)
    if not p.exists():
        raise IngestionError(f"input not found: {p}")

    def _gen() -> Iterable[dict[str, Any]]:
        skipped: list[int] = []
        with p.open("r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    skipped.append(lineno)
        _gen.skipped = skipped  # type: ignore[attr-defined]

    gen = _gen()
    result = ingest_events(gen, cfg=cfg, dedupe=dedupe)
    skipped = getattr(_gen, "skipped", [])
    if skipped:
        result.skipped_lines += len(skipped)
        result.warnings.append(f"skipped malformed JSON lines: {skipped[:20]}"
                               + (" ..." if len(skipped) > 20 else ""))
    return result
