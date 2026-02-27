"""
Shared FastAPI dependencies for authentication and authorization.

Provides reusable Depends() callables that enforce authentication
and RBAC permission checks on API routes.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

import structlog
from fastapi import Header, HTTPException, WebSocket, status

logger = structlog.get_logger(__name__)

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
# Core auth dependency — extract & validate user from Bearer token
# ---------------------------------------------------------------------------

async def get_current_user(authorization: Optional[str] = Header(None)) -> dict:
    """Extract user from Bearer token. Returns dict with user_id, email, role.

    When REQUIRE_AUTH is false (default for dev), allows unauthenticated
    access with a guest user identity.
    Raises HTTP 401 if token is missing, malformed, or expired when auth is required.
    """
    from core.config import REQUIRE_AUTH

    if not authorization:
        if not REQUIRE_AUTH:
            return {
                "user_id": "guest",
                "email": "guest@localhost",
                "role": "clinician",
            }
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Authorization header",
            headers={"WWW-Authenticate": "Bearer"},
        )

    parts = authorization.split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Authorization format. Use: Bearer <token>",
            headers={"WWW-Authenticate": "Bearer"},
        )

    auth = _get_auth_manager()
    payload = auth.validate_token(parts[1])
    if not payload:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return {
        "user_id": payload.user_id,
        "email": payload.email,
        "role": payload.role,
    }


# ---------------------------------------------------------------------------
# WebSocket auth — extract token from query param or first message
# ---------------------------------------------------------------------------

async def authenticate_websocket(ws: WebSocket) -> dict:
    """Authenticate a WebSocket connection via query param `token`.

    Usage:
        ws://host/ws?token=<access_token>

    Returns user dict or closes the connection with 1008 (Policy Violation).
    """
    token = ws.query_params.get("token")
    if not token:
        await ws.close(code=1008, reason="Missing authentication token")
        raise HTTPException(status_code=403, detail="WebSocket auth required")

    auth = _get_auth_manager()
    payload = auth.validate_token(token)
    if not payload:
        await ws.close(code=1008, reason="Invalid or expired token")
        raise HTTPException(status_code=403, detail="Invalid WebSocket token")

    return {
        "user_id": payload.user_id,
        "email": payload.email,
        "role": payload.role,
    }


# ---------------------------------------------------------------------------
# Permission-checking dependency factories
# ---------------------------------------------------------------------------

def require_permission(permission: str):
    """Factory that returns a dependency enforcing a specific permission.

    Usage::

        @router.get("/admin/users", dependencies=[Depends(require_permission("manage_users"))])
        async def list_users(...):
            ...
    """
    async def _check(authorization: Optional[str] = Header(None)) -> dict:
        user = await get_current_user(authorization)
        auth = _get_auth_manager()
        if not auth.check_permission(user["role"], permission):
            logger.warning(
                "permission_denied",
                user_id=user["user_id"],
                role=user["role"],
                required=permission,
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Permission '{permission}' required. Your role '{user['role']}' does not have it.",
            )
        return user

    return _check


def require_any_role(*roles: str):
    """Factory that returns a dependency enforcing one of the given roles.

    Usage::

        @router.post("/admin/action", dependencies=[Depends(require_any_role("admin", "system"))])
    """
    async def _check(authorization: Optional[str] = Header(None)) -> dict:
        user = await get_current_user(authorization)
        if user["role"] not in roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Requires one of roles: {', '.join(roles)}",
            )
        return user

    return _check
