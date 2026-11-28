"""JWT-based authentication service for PrivSynth.

Auth is OPTIONAL and disabled by default.  Enable it by setting:
    PRIVSYNTH_AUTH_SECRET=<32+ char random string>
    PRIVSYNTH_AUTH_ENABLED=1

When disabled every request is treated as "local-dev" and all protected
endpoints pass through without a token.

POST /api/auth/token    – issue a JWT (username + password from env)
POST /api/auth/refresh  – refresh a valid non-expired JWT

Tokens: HS256, 24-hour expiry (PRIVSYNTH_TOKEN_EXPIRE_HOURS).

Default credentials (when auth is enabled):
    PRIVSYNTH_DEFAULT_USER=admin
    PRIVSYNTH_DEFAULT_PASSWORD=privsynth-change-me
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import Any

# Module-level defaults captured once at import time (used as fallback only).
_SECRET_DEFAULT = ""
_DEFAULT_USER_DEFAULT = "admin"
_DEFAULT_PASS_DEFAULT = "privsynth-change-me"
_EXPIRE_HOURS_DEFAULT = 24

ALGORITHM = "HS256"


# ── Helpers that always read env at call time ──────────────────────────────

def _secret() -> str:
    return os.getenv("PRIVSYNTH_AUTH_SECRET", _SECRET_DEFAULT).strip()

def _expire_hours() -> int:
    return int(os.getenv("PRIVSYNTH_TOKEN_EXPIRE_HOURS", str(_EXPIRE_HOURS_DEFAULT)))

def _default_user() -> str:
    return os.getenv("PRIVSYNTH_DEFAULT_USER", _DEFAULT_USER_DEFAULT)

def _default_pass() -> str:
    return os.getenv("PRIVSYNTH_DEFAULT_PASSWORD", _DEFAULT_PASS_DEFAULT)


def auth_enabled() -> bool:
    """Read env at call time so tests can monkeypatch without reloading modules."""
    enabled = os.getenv("PRIVSYNTH_AUTH_ENABLED", "0").strip().lower() in ("1", "true", "yes", "on")
    return enabled and bool(_secret())


def _jose():
    from jose import jwt, JWTError
    return jwt, JWTError


def _passlib_ctx():
    from passlib.context import CryptContext
    return CryptContext(schemes=["bcrypt"], deprecated="auto")


# ── Token creation / verification ─────────────────────────────────────────

def create_access_token(username: str, extra: dict[str, Any] | None = None) -> str:
    jwt, _ = _jose()
    secret = _secret()
    if not secret:
        raise ValueError("PRIVSYNTH_AUTH_SECRET must be set to issue tokens.")
    payload: dict[str, Any] = {
        "sub": username,
        "exp": datetime.now(timezone.utc) + timedelta(hours=_expire_hours()),
        "iat": datetime.now(timezone.utc),
        "type": "access",
    }
    if extra:
        payload.update(extra)
    return jwt.encode(payload, secret, algorithm=ALGORITHM)


def decode_token(token: str) -> dict[str, Any]:
    """Decode and validate a JWT.  Raises jose.JWTError on failure."""
    jwt, _ = _jose()
    return jwt.decode(token, _secret(), algorithms=[ALGORITHM])


def verify_password(plain: str, hashed: str) -> bool:
    ctx = _passlib_ctx()
    return ctx.verify(plain, hashed)


def hash_password(plain: str) -> str:
    ctx = _passlib_ctx()
    return ctx.hash(plain)


# ── Credential validation ──────────────────────────────────────────────────

def authenticate_user(username: str, password: str) -> str | None:
    """Return the username string on success, None on failure."""
    if username != _default_user():
        return None
    pw = _default_pass()
    if pw.startswith("$2b$"):
        return username if verify_password(password, pw) else None
    return username if password == pw else None
