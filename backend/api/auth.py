"""Auth router: POST /api/auth/token, POST /api/auth/refresh.

When PRIVSYNTH_AUTH_ENABLED != 1 or PRIVSYNTH_AUTH_SECRET is not set, the
token endpoint still works (so the UI can test the flow) but every protected
endpoint skips the guard.

FastAPI dependency `get_current_user` returns the username string.
If auth is disabled it always returns "local-dev".
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel

from ..services.auth import (
    authenticate_user,
    auth_enabled,
    create_access_token,
    decode_token,
)

router = APIRouter(prefix="/api/auth", tags=["auth"])

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/token", auto_error=False)


# ── Schemas ────────────────────────────────────────────────────────────────

class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in_hours: int


class AuthStatusResponse(BaseModel):
    auth_enabled: bool
    message: str


# ── Dependency ─────────────────────────────────────────────────────────────

def get_current_user(token: str | None = Depends(oauth2_scheme)) -> str:
    """Return the authenticated username.

    • If auth is disabled → returns "local-dev" unconditionally.
    • If auth is enabled and token is missing/invalid → raises HTTP 401.
    """
    if not auth_enabled():
        return "local-dev"
    if token is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Set Authorization: Bearer <token>.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        payload = decode_token(token)
        username: str = payload.get("sub", "")
        if not username:
            raise ValueError("empty sub")
        return username
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token.",
            headers={"WWW-Authenticate": "Bearer"},
        )


# ── Endpoints ──────────────────────────────────────────────────────────────

@router.get("/status", response_model=AuthStatusResponse)
def auth_status():
    """Report whether auth is currently enforced."""
    enabled = auth_enabled()
    return AuthStatusResponse(
        auth_enabled=enabled,
        message="Auth is active. Supply a Bearer token from POST /api/auth/token."
        if enabled else "Auth is disabled. All requests run as 'local-dev'.",
    )


@router.post("/token", response_model=TokenResponse)
def login(form: OAuth2PasswordRequestForm = Depends()):
    """Issue a JWT for valid credentials.

    Works even when auth is disabled (useful for UI login-flow testing).
    Credentials: PRIVSYNTH_DEFAULT_USER / PRIVSYNTH_DEFAULT_PASSWORD env vars.
    """
    username = authenticate_user(form.username, form.password)
    if username is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    from ..services.auth import _expire_hours
    token = create_access_token(username)
    return TokenResponse(access_token=token, expires_in_hours=_expire_hours())


@router.post("/refresh", response_model=TokenResponse)
def refresh(current_user: str = Depends(get_current_user)):
    """Return a fresh token for the already-authenticated user."""
    from ..services.auth import _expire_hours
    token = create_access_token(current_user)
    return TokenResponse(access_token=token, expires_in_hours=_expire_hours())
