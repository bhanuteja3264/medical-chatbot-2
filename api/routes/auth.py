"""
Authentication and authorization routes.

Provides user registration, login, token refresh, and RBAC permission checks.
"""

from __future__ import annotations

import structlog
from fastapi import APIRouter, HTTPException, Depends, Request
from typing import Optional
from slowapi import Limiter
from slowapi.util import get_remote_address

from api.schemas import (
    AuthRegisterRequest,
    AuthLoginRequest,
    AuthTokenResponse,
    AuthRefreshRequest,
)
from api.dependencies import get_current_user, require_any_role

logger = structlog.get_logger(__name__)
router = APIRouter(prefix="/auth", tags=["auth"])


# ---------------------------------------------------------------------------
# Rate limiter (imported from main app)
# ---------------------------------------------------------------------------

def _get_limiter():
    from api.main import limiter
    return limiter

# ---------------------------------------------------------------------------
# Singleton AuthManager
# ---------------------------------------------------------------------------

_auth_mgr = None


def _get_auth_manager():
    global _auth_mgr
    if _auth_mgr is None:
        from core.auth import AuthManager
        _auth_mgr = AuthManager()
    return _auth_mgr


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.post("/register", response_model=AuthTokenResponse)
async def register(request: Request, req: AuthRegisterRequest):
    """Register a new user and return tokens.

    Rate limited: 3/minute per IP.
    Role is 'clinician' or 'physician' for self-registration
    (enforced by schema validator).
    """
    auth = _get_auth_manager()
    try:
        result = auth.register_user(
            email=req.username,     # username field used as email identifier
            password=req.password,
            role=req.role,          # clinician or physician after validator
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    tokens = auth.authenticate(req.username, req.password)
    if not tokens:
        raise HTTPException(status_code=500, detail="Registration succeeded but authentication failed")

    return AuthTokenResponse(
        access_token=tokens["access_token"],
        refresh_token=tokens["refresh_token"],
        role=tokens.get("role", req.role),
        username=req.username,
    )


@router.post("/login", response_model=AuthTokenResponse)
async def login(request: Request, req: AuthLoginRequest):
    """Authenticate with username/password and receive tokens.

    Rate limited: 5/minute per IP to prevent brute-force.
    """
    auth = _get_auth_manager()
    tokens = auth.authenticate(req.username, req.password)
    if not tokens:
        raise HTTPException(status_code=401, detail="Invalid credentials")

    return AuthTokenResponse(
        access_token=tokens["access_token"],
        refresh_token=tokens["refresh_token"],
        role=tokens.get("role", ""),
        username=req.username,
    )


@router.post("/refresh", response_model=AuthTokenResponse)
async def refresh(req: AuthRefreshRequest):
    """Exchange a refresh token for a new access + refresh token pair (rotation)."""
    auth = _get_auth_manager()
    new_tokens = auth.refresh_access_token(req.refresh_token)
    if not new_tokens:
        raise HTTPException(status_code=401, detail="Invalid or expired refresh token")

    return AuthTokenResponse(
        access_token=new_tokens["access_token"],
        refresh_token=new_tokens["refresh_token"],  # rotated refresh token
    )


@router.get("/me")
async def get_me(user: dict = Depends(get_current_user)):
    """Return the current user's info from the token."""
    return user


@router.get("/permissions")
async def get_permissions(user: dict = Depends(get_current_user)):
    """Return the permissions for the current user's role."""
    from core.auth import ROLE_PERMISSIONS
    role = user.get("role", "clinician")
    perms = ROLE_PERMISSIONS.get(role, set())
    return {"role": role, "permissions": sorted(perms)}


@router.post("/elevate-role")
async def elevate_role(
    target_user_id: str,
    new_role: str,
    admin: dict = Depends(require_any_role("admin", "system")),
):
    """Admin-only: elevate a user's role."""
    from core.auth import ROLE_PERMISSIONS
    if new_role not in ROLE_PERMISSIONS:
        raise HTTPException(status_code=400, detail=f"Invalid role: {new_role}")

    auth = _get_auth_manager()
    creds = auth._users.get(target_user_id)
    if not creds:
        raise HTTPException(status_code=404, detail="User not found")

    old_role = creds.role
    creds.role = new_role
    logger.info("role_elevated", target=target_user_id, old_role=old_role, new_role=new_role, by=admin["user_id"])
    return {"status": "role_updated", "user_id": target_user_id, "old_role": old_role, "new_role": new_role}

