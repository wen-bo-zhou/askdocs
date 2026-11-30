"""Unit tests for password hashing and JWT issue/verify."""

import uuid
from datetime import UTC, datetime, timedelta

import jwt
import pytest

from askdocs.security import (
    TokenError,
    create_access_token,
    decode_access_token,
    hash_password,
    needs_rehash,
    verify_password,
)

SECRET = "unit-test-secret-key-32-bytes-min!"


def test_password_hash_roundtrip() -> None:
    stored = hash_password("s3cret-passphrase")
    assert stored.startswith("pbkdf2_sha256$")
    assert verify_password("s3cret-passphrase", stored) is True
    assert verify_password("wrong-passphrase", stored) is False


def test_password_hash_is_salted() -> None:
    assert hash_password("same-password") != hash_password("same-password")


def test_password_never_stored_in_clear() -> None:
    stored = hash_password("s3cret-passphrase")
    assert "s3cret-passphrase" not in stored


@pytest.mark.parametrize(
    "malformed",
    ["", "not-a-hash", "pbkdf2_sha256$abc$00$ff", "md5$1$00$ff", "pbkdf2_sha256$1$zz$ff"],
)
def test_verify_password_rejects_malformed_hashes(malformed: str) -> None:
    assert verify_password("anything", malformed) is False


def test_needs_rehash_flags_weaker_iterations() -> None:
    current = hash_password("pw")
    assert needs_rehash(current) is False
    weaker = current.replace("$600000$", "$100000$")
    assert needs_rehash(weaker) is True
    assert needs_rehash("garbage") is True


def test_access_token_roundtrip() -> None:
    user_id = uuid.uuid4()
    token = create_access_token(user_id=user_id, secret_key=SECRET, ttl_minutes=30)
    payload = decode_access_token(token, secret_key=SECRET)
    assert payload.user_id == user_id
    assert payload.expires_at > datetime.now(UTC) + timedelta(minutes=29)


def test_expired_token_rejected() -> None:
    token = create_access_token(
        user_id=uuid.uuid4(), secret_key=SECRET, now=datetime.now(UTC) - timedelta(hours=2)
    )
    with pytest.raises(TokenError):
        decode_access_token(token, secret_key=SECRET)


def test_token_signed_with_other_key_rejected() -> None:
    token = create_access_token(user_id=uuid.uuid4(), secret_key="some-other-key-32-bytes-long!!!!")
    with pytest.raises(TokenError):
        decode_access_token(token, secret_key=SECRET)


def test_garbage_token_rejected() -> None:
    with pytest.raises(TokenError):
        decode_access_token("not.a.jwt", secret_key=SECRET)


def test_non_access_token_type_rejected() -> None:
    # A token that is validly signed but carries a different ``type`` claim
    # (e.g. a future refresh token) must not pass as an access token.
    now = datetime.now(UTC)
    forged = jwt.encode(
        {"sub": str(uuid.uuid4()), "type": "refresh", "iat": now, "exp": now + timedelta(hours=1)},
        SECRET,
        algorithm="HS256",
    )
    with pytest.raises(TokenError):
        decode_access_token(forged, secret_key=SECRET)


def test_token_with_non_uuid_subject_rejected() -> None:
    now = datetime.now(UTC)
    forged = jwt.encode(
        {"sub": "not-a-uuid", "type": "access", "iat": now, "exp": now + timedelta(hours=1)},
        SECRET,
        algorithm="HS256",
    )
    with pytest.raises(TokenError):
        decode_access_token(forged, secret_key=SECRET)
