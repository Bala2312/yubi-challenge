from hypothesis import given, settings
from hypothesis import strategies as st

from src.security.pii import detect_pii, redact


def cats(text, allow=None):
    return {m.category for m in detect_pii(text, allowlist=allow)}


def test_detects_common_identifiers():
    assert "email" in cats("mail me at ravi.k@example.org")
    assert "credit_card" in cats("card 4111 1111 1111 1111")
    assert "aadhaar" in cats("aadhaar 2345 6789 0123")
    assert "pan" in cats("PAN ABCDE1234F")
    assert "ssn" in cats("ssn 123-45-6789")
    assert "ip_address" in cats("from 192.168.10.4")
    assert "phone" in cats("call 98765 43210")


def test_luhn_invalid_card_not_flagged_as_card():
    assert "credit_card" not in cats("card 4111 1111 1111 1112")


def test_amounts_and_dates_are_not_pii():
    assert cats("your emi of Rs 1,20,000 is due on 15/03/2026") == set()


def test_allowlist_is_exact_value_only():
    assert cats("call 1800 266 1234", allow={"1800 266 1234"}) == set()
    assert "phone" in cats("call 1800 266 9999", allow={"1800 266 1234"})


def test_redaction_replaces_values():
    out = redact("email ravi@example.org card 4111 1111 1111 1111")
    assert "ravi@example.org" not in out and "4111" not in out
    assert "[REDACTED_EMAIL]" in out and "[REDACTED_CARD]" in out


@settings(max_examples=150, deadline=None)
@given(user=st.from_regex(r"[a-z]{3,10}", fullmatch=True),
       dom=st.from_regex(r"[a-z]{3,8}", fullmatch=True),
       prefix=st.text(max_size=30), suffix=st.text(max_size=30))
def test_property_emails_never_survive_redaction(user, dom, prefix, suffix):
    email = f"{user}@{dom}.com"
    assert email not in redact(f"{prefix} {email} {suffix}")
