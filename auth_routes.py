"""Flask Blueprint for offline authentication, RBAC user management, audit logs, and document ACLs."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Optional

from flask import Blueprint, g, jsonify, request

from auth_db import (
    VALID_ROLES,
    VALID_VISIBILITIES,
    authenticate_user,
    create_user,
    get_user_active_document,
    get_user_by_id,
    list_audit_logs,
    list_documents_for_user,
    list_users,
    record_audit_event,
    revoke_token,
    set_user_password,
    update_document_visibility,
    update_user,
    verify_audit_log_chain,
)
from rbac import (
    ROLE_PERMISSIONS,
    authorize_document_access,
    create_access_token,
    enforce_transport_security,
    get_auth_db_path,
    get_client_ip,
    require_auth,
    require_role,
)

auth_bp = Blueprint("auth", __name__, url_prefix="/auth")


def _safe_user_view(user: Dict[str, Any]) -> Dict[str, Any]:
    role = user.get("role", "")
    return {
        "id": user["id"],
        "username": user["username"],
        "full_name": user.get("full_name", ""),
        "role": role,
        "department": user.get("department", ""),
        "is_active": bool(user.get("is_active", 0)),
        "must_change_password": bool(user.get("must_change_password", 0)),
        "active_document": user.get("active_document"),
        "created_at": user.get("created_at"),
        "last_login_at": user.get("last_login_at"),
        "permissions": sorted(ROLE_PERMISSIONS.get(role, frozenset())),
    }


def _json_body() -> Optional[Dict[str, Any]]:
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else None


@auth_bp.route("/login", methods=["POST"])
def login():
    tls_error = enforce_transport_security(request)
    if tls_error is not None:
        return tls_error

    data = _json_body()
    if data is None:
        return jsonify({"error": "Valid JSON request body is required."}), 400

    username = data.get("username")
    password = data.get("password")
    if not isinstance(username, str) or not isinstance(password, str) or not username.strip() or not password:
        return jsonify({"error": "Username and password are required."}), 400

    db_path = get_auth_db_path()
    ip_addr = get_client_ip(request)
    user, err = authenticate_user(db_path, username, password)
    if user is None:
        status = 403 if ("disabled" in err.lower() or "locked" in err.lower()) else 401
        record_audit_event(
            db_path=db_path,
            action="LOGIN_FAILED",
            resource=f"user:{username.strip()}",
            status_code=status,
            username=username.strip(),
            role="anonymous",
            ip_address=ip_addr,
            details={"reason": err},
        )
        return jsonify({"error": err}), status

    token, meta = create_access_token(user)
    record_audit_event(
        db_path=db_path,
        action="LOGIN",
        resource=f"user:{user['username']}",
        status_code=200,
        user=user,
        ip_address=ip_addr,
        details={"jti": meta["jti"]},
    )
    return jsonify({
        "token": token,
        "token_type": "Bearer",
        "expires_in_seconds": meta["expires_in_seconds"],
        "expires_at": meta["expires_at"],
        "user": _safe_user_view(user),
    }), 200


@auth_bp.route("/logout", methods=["POST"])
@require_auth
def logout():
    db_path = get_auth_db_path()
    claims = g.token_claims
    user = g.current_user
    exp_ts = claims.get("exp")
    expires_iso = datetime.fromtimestamp(int(exp_ts), tz=timezone.utc).isoformat()
    revoke_token(db_path, claims["jti"], int(user["id"]), expires_iso)

    record_audit_event(
        db_path=db_path,
        action="LOGOUT",
        resource=f"user:{user['username']}",
        status_code=200,
        user=user,
        ip_address=get_client_ip(request),
        details={"jti": claims["jti"]},
    )
    return jsonify({"message": "Signed out successfully."}), 200


@auth_bp.route("/me", methods=["GET"])
@require_auth
def me():
    return jsonify({"user": _safe_user_view(g.current_user)}), 200


@auth_bp.route("/change-password", methods=["POST"])
@require_auth
def change_password():
    data = _json_body()
    if data is None:
        return jsonify({"error": "Valid JSON request body is required."}), 400

    current_password = data.get("current_password")
    new_password = data.get("new_password")
    if (
        not isinstance(current_password, str)
        or not isinstance(new_password, str)
        or not current_password
        or not new_password
    ):
        return jsonify({"error": "Both current_password and new_password are required."}), 400

    if current_password == new_password:
        return jsonify({"error": "New password must differ from the current password."}), 400

    db_path = get_auth_db_path()
    ip_addr = get_client_ip(request)
    user = g.current_user
    claims = g.token_claims

    verified_user, err = authenticate_user(db_path, user["username"], current_password)
    if verified_user is None:
        record_audit_event(
            db_path=db_path,
            action="PASSWORD_CHANGE_FAILED",
            resource=f"user:{user['username']}",
            status_code=401,
            user=user,
            ip_address=ip_addr,
            details={"reason": "Invalid current password"},
        )
        return jsonify({"error": "Current password is incorrect."}), 401

    try:
        set_user_password(
            db_path=db_path,
            user_id=int(user["id"]),
            new_password=new_password,
            must_change_password=False,
            enforce_strength=True,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    exp_iso = datetime.fromtimestamp(int(claims["exp"]), tz=timezone.utc).isoformat()
    revoke_token(db_path, claims["jti"], int(user["id"]), exp_iso)

    updated_user = get_user_by_id(db_path, int(user["id"])) or user
    new_token, meta = create_access_token(updated_user)

    record_audit_event(
        db_path=db_path,
        action="PASSWORD_CHANGED",
        resource=f"user:{user['username']}",
        status_code=200,
        user=updated_user,
        ip_address=ip_addr,
        details={"previous_sessions_invalidated": True},
    )
    return jsonify({
        "message": "Password updated successfully. Previous sessions have been invalidated.",
        "token": new_token,
        "token_type": "Bearer",
        "expires_in_seconds": meta["expires_in_seconds"],
        "expires_at": meta["expires_at"],
        "user": _safe_user_view(updated_user),
    }), 200


@auth_bp.route("/users", methods=["GET"])
@require_role("admin")
def get_users():
    db_path = get_auth_db_path()
    users = [_safe_user_view(u) for u in list_users(db_path)]
    return jsonify({"users": users}), 200


@auth_bp.route("/users", methods=["POST"])
@require_role("admin")
def create_new_user():
    data = _json_body()
    if data is None:
        return jsonify({"error": "Valid JSON request body is required."}), 400

    username = data.get("username")
    password = data.get("password")
    role = data.get("role")
    full_name = data.get("full_name", "")
    department = data.get("department", "")
    must_change = data.get("must_change_password", False)

    if not isinstance(username, str) or not isinstance(password, str) or not isinstance(role, str):
        return jsonify({"error": "username, password, and role must be provided as strings."}), 400
    if not isinstance(full_name, str) or not isinstance(department, str):
        return jsonify({"error": "full_name and department must be strings."}), 400
    if not isinstance(must_change, bool):
        return jsonify({"error": "must_change_password must be a boolean."}), 400
    if role not in VALID_ROLES:
        return jsonify({"error": f"Invalid role. Must be one of {VALID_ROLES}."}), 400

    db_path = get_auth_db_path()
    try:
        created = create_user(
            db_path=db_path,
            username=username,
            password=password,
            role=role,
            full_name=full_name,
            department=department,
            must_change_password=must_change,
            enforce_strength=True,
        )
    except ValueError as exc:
        msg = str(exc)
        status = 409 if "already exists" in msg.lower() else 400
        return jsonify({"error": msg}), status

    record_audit_event(
        db_path=db_path,
        action="USER_CREATE",
        resource=f"user:{created['username']}",
        status_code=201,
        user=g.current_user,
        ip_address=get_client_ip(request),
        details={"created_role": created["role"], "department": created["department"]},
    )
    return jsonify({"user": _safe_user_view(created)}), 201


@auth_bp.route("/users/<int:user_id>", methods=["PATCH"])
@require_role("admin")
def patch_user(user_id: int):
    data = _json_body()
    if data is None:
        return jsonify({"error": "Valid JSON request body is required."}), 400

    db_path = get_auth_db_path()
    target = get_user_by_id(db_path, user_id)
    if target is None:
        return jsonify({"error": "User not found."}), 404

    role = data.get("role")
    department = data.get("department")
    full_name = data.get("full_name")
    is_active = data.get("is_active")

    if role is not None:
        if not isinstance(role, str) or role not in VALID_ROLES:
            return jsonify({"error": f"Invalid role. Must be one of {VALID_ROLES}."}), 400
    if department is not None and not isinstance(department, str):
        return jsonify({"error": "department must be a string."}), 400
    if full_name is not None and not isinstance(full_name, str):
        return jsonify({"error": "full_name must be a string."}), 400
    if is_active is not None and not isinstance(is_active, bool):
        return jsonify({"error": "is_active must be a boolean."}), 400

    # Prevent an admin from locking themselves out via self-demotion or self-deactivation.
    if int(g.current_user["id"]) == user_id:
        if is_active is False:
            return jsonify({"error": "Administrators cannot deactivate their own account."}), 400
        if role is not None and role != "admin":
            return jsonify({"error": "Administrators cannot remove their own admin role."}), 400

    updated = update_user(
        db_path=db_path,
        user_id=user_id,
        role=role,
        department=department,
        full_name=full_name,
        is_active=is_active,
    )
    record_audit_event(
        db_path=db_path,
        action="USER_UPDATE",
        resource=f"user:{target['username']}",
        status_code=200,
        user=g.current_user,
        ip_address=get_client_ip(request),
        details={
            "updated_fields": sorted(
                k for k in ("role", "department", "full_name", "is_active") if data.get(k) is not None
            )
        },
    )
    return jsonify({"user": _safe_user_view(updated)}), 200  # type: ignore[arg-type]


@auth_bp.route("/audit-logs", methods=["GET"])
@require_role("admin", "auditor")
def get_audit_logs():
    db_path = get_auth_db_path()
    try:
        limit = int(request.args.get("limit", "100"))
        offset = int(request.args.get("offset", "0"))
    except ValueError:
        return jsonify({"error": "limit and offset must be integers."}), 400

    action = (request.args.get("action") or "").strip() or None
    verify = (request.args.get("verify") or "false").strip().lower() in {"1", "true", "yes"}

    result = list_audit_logs(db_path=db_path, limit=limit, offset=offset, action=action)
    if verify:
        result["chain_integrity"] = verify_audit_log_chain(db_path=db_path)
    return jsonify(result), 200


@auth_bp.route("/documents", methods=["GET"])
@require_auth
def get_authorized_documents():
    db_path = get_auth_db_path()
    user = g.current_user
    docs = list_documents_for_user(db_path, user)
    active_doc = get_user_active_document(db_path, int(user["id"]))
    return jsonify({
        "documents": docs,
        "active_document": active_doc,
    }), 200


@auth_bp.route("/documents/<int:document_id>/visibility", methods=["PATCH"])
@require_auth
def patch_document_visibility(document_id: int):
    data = _json_body()
    if data is None:
        return jsonify({"error": "Valid JSON request body is required."}), 400

    visibility = data.get("visibility")
    department = data.get("department")
    if not isinstance(visibility, str) or visibility not in VALID_VISIBILITIES:
        return jsonify({"error": f"Invalid visibility. Must be one of {VALID_VISIBILITIES}."}), 400
    if department is not None and not isinstance(department, str):
        return jsonify({"error": "department must be a string."}), 400

    db_path = get_auth_db_path()
    ip_addr = get_client_ip(request)

    # Enforces strict owner-only rule for private documents (even Admin cannot override).
    doc, err_resp = authorize_document_access(
        db_path=db_path,
        user=g.current_user,
        target=document_id,
        action="manage_visibility",
        ip_address=ip_addr,
    )
    if err_resp is not None:
        return err_resp

    updated = update_document_visibility(
        db_path=db_path,
        doc_id=int(doc["id"]),  # type: ignore[index]
        visibility=visibility,
        department=department,
    )
    record_audit_event(
        db_path=db_path,
        action="DOC_VISIBILITY_UPDATED",
        resource=f"doc:{doc['storage_name']}",  # type: ignore[index]
        status_code=200,
        user=g.current_user,
        ip_address=ip_addr,
        details={"visibility": visibility, "department": updated.get("department") if updated else ""},
    )
    return jsonify({"document": updated}), 200
