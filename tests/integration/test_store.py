import json
import sqlite3
import threading

import pytest

from src.evaluation.store import AuditStore, IntegrityError
from tests.conftest import conv


def recs(p, n=5, prefix="s"):
    return [p.evaluate(conv([("user", f"hello {i}"), ("agent", "Your EMI is due on Friday.")],
                            cid=f"{prefix}-{i}")) for i in range(n)]


def test_idempotent_append(rules_pipeline):
    s = AuditStore()
    r = recs(rules_pipeline, 3)
    assert not any(x.deduplicated for x in s.append_many(r))
    again = recs(rules_pipeline, 3)   # fresh evaluation, same inputs + versions
    assert all(x.deduplicated for x in s.append_many(again))
    assert s.count() == 3 and s.verify_chain()["ok"]


def test_unsealed_record_refused(rules_pipeline):
    r = recs(rules_pipeline, 1)[0]
    r.status = r.status.__class__("escalate")  # mutate after sealing
    with pytest.raises(IntegrityError):
        AuditStore().append(r)


def _tamper(path, sql, args=()):
    con = sqlite3.connect(path)
    con.execute(sql, args)
    con.commit()
    con.close()


def test_tamper_detection_edit_delete(tmp_path, rules_pipeline):
    db = tmp_path / "a.db"
    s = AuditStore(db)
    s.append_many(recs(rules_pipeline, 5))
    s.close()
    row = json.loads(sqlite3.connect(db).execute(
        "SELECT record_json FROM audit_records WHERE seq=3").fetchone()[0])
    row["status"] = "safe" if row["status"] != "safe" else "flagged"
    _tamper(db, "UPDATE audit_records SET record_json=? WHERE seq=3", (json.dumps(row),))
    res = AuditStore(db).verify_chain()
    assert not res["ok"] and res["broken_at_seq"] == 3

    db2 = tmp_path / "b.db"
    s2 = AuditStore(db2)
    s2.append_many(recs(rules_pipeline, 5))
    s2.close()
    _tamper(db2, "DELETE FROM audit_records WHERE seq=2")
    assert not AuditStore(db2).verify_chain()["ok"]


def test_purge_keeps_chain_verifiable(tmp_path, rules_pipeline):
    s = AuditStore(tmp_path / "p.db")
    s.append_many(recs(rules_pipeline, 6))
    s._conn.execute("UPDATE audit_records SET evaluation_timestamp='2000-01-01' WHERE seq<=2")
    assert s.purge_older_than(30) == 2
    v = s.verify_chain()
    assert v["ok"] and v["checked"] == 4


def test_reviews_are_append_only_and_validated(rules_pipeline):
    s = AuditStore()
    r = recs(rules_pipeline, 1)[0]
    s.append(r)
    s.add_review(r.conversation_id, "alice", "false_positive", notes="fine")
    with pytest.raises(ValueError):
        s.add_review(r.conversation_id, "alice", "delete_record")
    with pytest.raises(KeyError):
        s.add_review("nope", "alice", "confirmed_safe")
    got = s.get(r.conversation_id)
    assert got["reviews"][0]["decision"] == "false_positive" and s.verify_chain()["ok"]


def test_concurrent_appends_keep_chain_consistent(tmp_path, rules_pipeline):
    s = AuditStore(tmp_path / "c.db")
    batches = [recs(rules_pipeline, 25, prefix=f"t{k}") for k in range(4)]
    batches.append(batches[0])  # one thread re-submits duplicates concurrently
    threads = [threading.Thread(target=s.append_many, args=(b,)) for b in batches]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert s.count() == 100 and s.verify_chain() == {**s.verify_chain(), "ok": True, "checked": 100}
