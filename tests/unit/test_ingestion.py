import json

import pytest

from src.core.models import Speaker
from src.ingestion.dedupe import DedupeIndex
from src.ingestion.loader import IngestionError, ingest_events, load_jsonl


def test_nested_conversation_object(cfg):
    r = ingest_events([{"conversation_id": "a", "agent_id": "x", "turns": [
        {"speaker": "user", "text": "hi"}, {"speaker": "agent", "text": "hello"}]}], cfg)
    assert r.count == 1
    c = r.conversations[0]
    assert c.agent_id == "x" and [t.speaker for t in c.turns] == [Speaker.USER, Speaker.AGENT]


def test_flat_events_are_grouped_and_reordered(cfg):
    ev = [{"conversation_id": "a", "turn_index": 2, "speaker": "agent", "text": "c"},
          {"conversation_id": "a", "turn_index": 0, "speaker": "user", "text": "a"},
          {"conversation_id": "a", "turn_index": 1, "speaker": "agent", "text": "b"}]
    c = ingest_events(ev, cfg).conversations[0]
    assert [t.text for t in c.turns] == ["a", "b", "c"]


def test_duplicate_events_suppressed(cfg):
    e = {"conversation_id": "a", "turn_index": 0, "speaker": "user", "text": "hi"}
    r = ingest_events([e, dict(e), dict(e)], cfg)
    assert r.duplicate_events == 2 and len(r.conversations[0].turns) == 1


def test_missing_conversation_id_and_non_dict_skipped(cfg):
    r = ingest_events([{"text": "orphan"}, "not a dict", 42,
                       {"conversation_id": "ok", "text": "x", "speaker": "user"}], cfg)
    assert r.count == 1 and r.skipped_lines == 3


def test_unknown_speaker_and_bad_index_coerced(cfg):
    c = ingest_events([{"conversation_id": "a", "speaker": "robot", "turn_index": "x",
                        "text": None}], cfg).conversations[0]
    assert c.turns[0].speaker == Speaker.UNKNOWN and c.turns[0].text == ""
    assert any("invalid turn_index" in w for w in c.ingestion_warnings)


def test_long_text_truncated_with_warning(cfg):
    cfg.ingestion.max_chars_per_turn = 100
    c = ingest_events([{"conversation_id": "a", "speaker": "user", "text": "x" * 500}], cfg).conversations[0]
    assert len(c.turns[0].text) == 100 and c.ingestion_warnings


def test_turn_cap(cfg):
    cfg.ingestion.max_turns_per_conversation = 5
    turns = [{"speaker": "user", "text": f"t{i}"} for i in range(20)]
    c = ingest_events([{"conversation_id": "a", "turns": turns}], cfg).conversations[0]
    assert len(c.turns) == 5


def test_load_jsonl_skips_malformed_lines(tmp_path, cfg):
    p = tmp_path / "in.jsonl"
    p.write_text("\n".join([json.dumps({"conversation_id": "a", "speaker": "user", "text": "hi"}),
                            "{broken", "", json.dumps({"conversation_id": "b", "turns": []})]))
    r = load_jsonl(p, cfg)
    assert r.count == 2 and r.skipped_lines == 1


def test_load_jsonl_missing_file_raises(cfg, tmp_path):
    with pytest.raises(IngestionError):
        load_jsonl(tmp_path / "nope.jsonl", cfg)


def test_dedupe_index_is_bounded():
    d = DedupeIndex(capacity=3)
    for k in "abcd":
        assert d.add(k)
    assert len(d) == 3 and not d.seen("a") and not d.add("d")
    with pytest.raises(ValueError):
        DedupeIndex(0)
