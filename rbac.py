"""Offline JWT authentication, LAN HTTPS enforcement, RBAC, and document isolation.

No external network calls or cloud identity providers are used.
"""

from __future__ import annotations

import os
import uuid
from datetime import timedelta
from functools import wraps
from typing import Any, Callable, Dict, Iterable, Optional, Tuple

import jwt
from flask import current_app, g, jsonify, request

from auth_db import (
    DEFAULT_AUTH_DB_PATH,
    DEFAULT_SECRET_PATH,
    get_document_by_id,
    get_document_by_storage_name,
    get_user_by_id,
    is_token_revoked,
    load_or_create_secret,
    make_collision_safe_storage_name,
    record_audit_event,
    resolve_image_document,
    sanitize_display_filename,
    utc_now,
)

JWT_ALGORITHM = "HS256"
DEFAULT_TOKEN_TTL_MINUTES = int(os.environ.get("AUTH_TOKEN_TTL_MINUTES", "60"))

ROLE_PERMISSIONS: Dict[str, frozenset[str]] = {
    "admin": frozenset({
        "read_documents",
        "upload_documents",
        "ask_ai",
        "manage_users",
        "view_audit_logs",
        "view_system_diagnostics",
    }),
    "engineer": frozenset({
        "read_documents",
        "upload_documents",
        "ask_ai",
        "view_system_diagnostics",
    }),
    "operator": frozenset({
        "read_documents",
        "ask_ai",
    }),
    "auditor": frozenset({
        "read_documents",
        "ask_ai",
        "view_audit_logs",
    }),
}

_LOCALHOST_IPS = frozenset({"127.0.0.1", "::1", "::ffff:127.0.0.1"})


def get_auth_db_path() -> str:
    try:
        return current_app.config.get("AUTH_DB_PATH") or DEFAULT_AUTH_DB_PATH
    except RuntimeError:
        return DEFAULT_AUTH_DB_PATH


def get_jwt_secret() -> str:
    try:
        configured = current_app.config.get("JWT_SECRET_KEY")
        if configured:
            return configured
    except RuntimeError:
        pass
    return load_or_create_secret(DEFAULT_SECRET_PATH)


def get_client_ip(req: Any = None) -> str:
    target = req or request
    return (getattr(target, "remote_addr", None) or "").strip() or "unknown"


# ---------------------------------------------------------------------------
# Network Transport Security (HTTPS on LAN, HTTP allowed only on localhost)
# ---------------------------------------------------------------------------

def _is_truthy(val: Optional[str], default: bool = False) -> bool:
    if val is None:
        return default
    return str(val).strip().lower() in {"1", "true", "yes", "on"}


def is_localhost_request(req: Any) -> bool:
    """Return True only when both peer remote_addr and Host header resolve to loopback."""
    remote = (getattr(req, "remote_addr", None) or "").strip()
    if remote not in _LOCALHOST_IPS:
        return False
    host_header = (getattr(req, "host", "") or "").split(":")[0].strip("[]").lower()
    return host_header in {"localhost", "127.0.0.1", "::1", ""}


def is_transport_secure(req: Any) -> bool:
    """Enforce HTTPS/TLS for LAN requests; allow plain HTTP only on localhost when enabled."""
    if getattr(req, "is_secure", False):
        return True

    trust_proxy = _is_truthy(os.environ.get("TRUST_PROXY_HTTPS"), default=False)
    if trust_proxy:
        proto = (req.headers.get("X-Forwarded-Proto") or "").split(",")[0].strip().lower()
        if proto == "https":
            return True

    allow_localhost_http = _is_truthy(os.environ.get("ALLOW_LOCALHOST_HTTP"), default=True)
    if allow_localhost_http and is_localhost_request(req):
        return True

    return False


def enforce_transport_security(req: Any = None):
    """Return a 403 JSON response tuple if plain HTTP is used over a non-localhost network."""
    target = req or request
    if is_transport_secure(target):
        return None
    return (
        jsonify({
            "error": "HTTPS/TLS is required for non-localhost network connections.",
            "code": "TLS_REQUIRED",
        }),
        403,
    )


# ---------------------------------------------------------------------------
# JWT Creation & Verification
# ---------------------------------------------------------------------------

def create_access_token(
    user: Dict[str, Any],
    secret: Optional[str] = None,
    ttl_minutes: Optional[int] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Create a signed HS256 JWT containing user identity, role, jti, and token_version."""
    now = utc_now()
    ttl = ttl_minutes if ttl_minutes is not None else DEFAULT_TOKEN_TTL_MINUTES
    exp = now + timedelta(minutes=max(1, int(ttl)))
    jti = uuid.uuid4().hex
    payload = {
        "sub": str(user["id"]),
        "username": user["username"],
        "role": user["role"],
        "ver": int(user.get("token_version", 1)),
        "jti": jti,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    signing_key = secret or get_jwt_secret()
    token = jwt.encode(payload, signing_key, algorithm=JWT_ALGORITHM)
    if isinstance(token, bytes):
        token = token.decode("utf-8")
    return token, {"jti": jti, "expires_at": exp.isoformat(), "expires_in_seconds": int(ttl * 60)}


def extract_bearer_token(req: Any = None) -> Optional[str]:
    target = req or request
    auth_header = (target.headers.get("Authorization") or "").strip()
    if not auth_header:
        return None
    parts = auth_header.split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    return parts[1].strip() or None


def verify_access_token(
    token: str,
    db_path: str,
    secret: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], str]:
    """Decode JWT and validate expiry, revocation, account active status, and token_version."""
    if not token:
        return None, None, "Authentication token is required."

    signing_key = secret or get_jwt_secret()
    try:
        claims = jwt.decode(
            token,
            signing_key,
            algorithms=[JWT_ALGORITHM],
            options={"require": ["sub", "jti", "exp", "iat", "role", "ver"]},
        )
    except jwt.ExpiredSignatureError:
        return None, None, "Authentication token has expired."
    except jwt.InvalidTokenError:
        return None, None, "Invalid authentication token."

    jti = claims.get("jti", "")
    if is_token_revoked(db_path, jti):
        return None, None, "Authentication token has been revoked."

    try:
        user_id = int(claims["sub"])
    except (TypeError, ValueError):
        return None, None, "Invalid token subject."

    user = get_user_by_id(db_path, user_id)
    if user is None or not user.get("is_active"):
        return None, None, "User account is inactive or unavailable."

    if int(claims.get("ver", -1)) != int(user.get("token_version", 0)):
        return None, None, "Session invalidated. Please sign in again."

    return user, claims, ""


# ---------------------------------------------------------------------------
# Role-Based Access Control Decorators
# ---------------------------------------------------------------------------

def has_permission(role: str, permission: str) -> bool:
    return permission in ROLE_PERMISSIONS.get(role, frozenset())


def authenticate_optional_request(req: Any = None) -> Tuple[Optional[Dict[str, Any]], Optional[Tuple[Any, int]]]:
    """Check transport security and optional Bearer token (used by /health).

    Returns (None, None) when no Authorization header is sent;
    returns (user, None) for valid tokens; returns (None, error_response) if
    transport is insecure or an invalid/expired token was supplied.
    """
    target = req or request
    tls_error = enforce_transport_security(target)
    if tls_error is not None:
        return None, tls_error

    raw_auth = (target.headers.get("Authorization") or "").strip()
    if not raw_auth:
        return None, None

    token = extract_bearer_token(target)
    if not token:
        return None, (jsonify({"error": "Invalid Authorization header."}), 401)

    user, _claims, err = verify_access_token(token, get_auth_db_path())
    if user is None:
        return None, (jsonify({"error": err}), 401)
    return user, None


def require_auth(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Ensure secure transport and a valid, unrevoked, active user JWT."""
    @wraps(fn)
    def wrapper(*args, **kwargs):
        tls_error = enforce_transport_security(request)
        if tls_error is not None:
            return tls_error

        db_path = get_auth_db_path()
        token = extract_bearer_token(request)
        if not token:
            return jsonify({"error": "Authentication required."}), 401

        user, claims, err = verify_access_token(token, db_path)
        if user is None:
            record_audit_event(
                db_path=db_path,
                action="AUTH_REJECTED",
                resource=request.path,
                status_code=401,
                ip_address=get_client_ip(request),
                details={"reason": err},
            )
            return jsonify({"error": err}), 401

        g.current_user = user
        g.token_claims = claims
        return fn(*args, **kwargs)

    return wrapper


def require_role(*allowed_roles: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Enforce authentication plus membership in one of `allowed_roles`."""
    allowed = frozenset(allowed_roles)

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(fn)
        @require_auth
        def wrapper(*args, **kwargs):
            user = g.current_user
            if user["role"] not in allowed:
                record_audit_event(
                    db_path=get_auth_db_path(),
                    action="ACCESS_DENIED",
                    resource=request.path,
                    status_code=403,
                    user=user,
                    ip_address=get_client_ip(request),
                    details={"required_roles": sorted(allowed)},
                )
                return jsonify({"error": "Insufficient role permissions for this action."}), 403
            return fn(*args, **kwargs)

        return wrapper

    return decorator


# ---------------------------------------------------------------------------
# Strict Document Ownership & Visibility Isolation
# ---------------------------------------------------------------------------

def can_access_document(
    user: Dict[str, Any],
    doc: Optional[Dict[str, Any]],
    action: str = "read",
) -> bool:
    """Enforce strict document isolation before any ChromaDB retrieval or file read.

    Rules:
    - `private` documents are strictly accessible ONLY by their `owner_id`
      (never accessible by other users, regardless of role).
    - `department` documents are readable by owner, same-department users, or `admin`;
      modifiable only by owner (engineer/admin) or `admin`.
    - `organization` documents are readable by any active authenticated user
      (`admin`, `engineer`, `operator`, `auditor`); modifiable only by owner
      (engineer/admin) or `admin`.
    - `operator` and `auditor` are strictly read-only for documents.
    """
    if not user or not doc:
        return False

    uid = int(user["id"])
    role = user["role"]
    is_owner = int(doc["owner_id"]) == uid
    vis = doc.get("visibility", "private")

    if action == "read":
        if is_owner:
            return True
        if vis == "private":
            return False
        if vis == "organization":
            return role in ROLE_PERMISSIONS
        if vis == "department":
            if role == "admin":
                return True
            user_dept = (user.get("department") or "").strip().lower()
            doc_dept = (doc.get("department") or "").strip().lower()
            return bool(user_dept and doc_dept and user_dept == doc_dept)
        return False

    if action in ("write", "manage_visibility", "delete"):
        if role not in ("admin", "engineer"):
            return False
        if vis == "private":
            return is_owner
        return is_owner or role == "admin"

    return False


def authorize_document_access(
    db_path: str,
    user: Dict[str, Any],
    target: Any,
    action: str = "read",
    is_image: bool = False,
    ip_address: str = "",
) -> Tuple[Optional[Dict[str, Any]], Optional[Tuple[Any, int]]]:
    """Resolve document ACL and verify authorization before any ChromaDB or file access.

    `target` may be a `storage_name` string or integer `doc_id`.
    Returns `(doc_record, None)` when authorized, or `(None, (response, status_code))`.
    """
    doc: Optional[Dict[str, Any]] = None
    if isinstance(target, int) or (isinstance(target, str) and target.isdigit()):
        doc = get_document_by_id(db_path, int(target))
    if doc is None and isinstance(target, str):
        clean_name = os.path.basename(target.strip())
        if is_image:
            doc = resolve_image_document(db_path, clean_name)
        else:
            doc = get_document_by_storage_name(db_path, clean_name)

    if doc is None:
        return None, (jsonify({"error": "Document not found."}), 404)

    if not can_access_document(user, doc, action=action):
        record_audit_event(
            db_path=db_path,
            action="ACCESS_DENIED",
            resource=f"doc:{doc['storage_name']}",
            status_code=403,
            user=user,
            ip_address=ip_address,
            details={"requested_action": action, "visibility": doc.get("visibility")},
        )
        return None, (jsonify({"error": "Access denied to this document."}), 403)

    return doc, None
