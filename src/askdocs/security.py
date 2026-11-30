"""Password hashing and JWT issue/verify.

Passwords are hashed with PBKDF2-HMAC-SHA256 (the same construction Django
uses by default) at the OWASP-recommended 600k iterations, so no native
extension is required on any platform. The stored format is self-describing::

    pbkdf2_sha256$<iterations>$<salt_hex>$<hash_hex>

which allows the iteration count to be raised later: verification reads the
count from the stored value, and :func:`needs_rehash` flags old hashes.

Access tokens are HS256 JWTs carrying the user id in ``sub`` and a ``type``
claim so a future refresh/other token kind can never be replayed as an access
token.
"""

import hashlib
import hmac
import secrets
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import jwt

_HASH_NAME = "pbkdf2_sha256"
_ALGORITHM = "sha256"
_ITERATIONS = 600_000
_SALT_BYTES = 16
_TOKEN_TYPE_ACCESS = "access"


class TokenError(Exception):
    """Raised when a bearer token is missing claims, expired, or forged."""


@dataclass(frozen=True)
class AccessTokenPayload:
    user_id: uuid.UUID
    expires_at: datetime


def hash_password(password: str) -> str:
    salt = secrets.token_hex(_SALT_BYTES)
    derived = hashlib.pbkdf2_hmac(
        _ALGORITHM, password.encode(), bytes.fromhex(salt), _ITERATIONS
    )
    return f"{_HASH_NAME}${_ITERATIONS}${salt}${derived.hex()}"


def verify_password(password: str, password_hash: str) -> bool:
    try:
        hash_name, iterations, salt, expected = password_hash.split("$")
        if hash_name != _HASH_NAME:
            return False
        derived = hashlib.pbkdf2_hmac(
            _ALGORITHM, password.encode(), bytes.fromhex(salt), int(iterations)
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(derived.hex(), expected)


def needs_rehash(password_hash: str) -> bool:
    """True when the stored hash used fewer iterations than currently required."""
    try:
        hash_name, iterations, _, _ = password_hash.split("$")
        return hash_name != _HASH_NAME or int(iterations) < _ITERATIONS
    except (ValueError, TypeError):
        return True


def create_access_token(
    *,
    user_id: uuid.UUID,
    secret_key: str,
    algorithm: str = "HS256",
    ttl_minutes: int = 60,
    now: datetime | None = None,
) -> str:
    issued_at = now or datetime.now(UTC)
    claims = {
        "sub": str(user_id),
        "type": _TOKEN_TYPE_ACCESS,
        "iat": issued_at,
        "exp": issued_at + timedelta(minutes=ttl_minutes),
    }
    return jwt.encode(claims, secret_key, algorithm=algorithm)


def decode_access_token(
    token: str, *, secret_key: str, algorithm: str = "HS256"
) -> AccessTokenPayload:
    try:
        claims = jwt.decode(
            token,
            secret_key,
            algorithms=[algorithm],
            options={"require": ["sub", "exp", "type"]},
        )
    except jwt.PyJWTError as exc:
        raise TokenError(str(exc)) from exc
    if claims["type"] != _TOKEN_TYPE_ACCESS:
        raise TokenError("not an access token")
    try:
        user_id = uuid.UUID(claims["sub"])
    except (ValueError, AttributeError) as exc:
        raise TokenError("invalid subject") from exc
    return AccessTokenPayload(
        user_id=user_id, expires_at=datetime.fromtimestamp(claims["exp"], tz=UTC)
    )
