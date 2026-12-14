"""Local SQLite authentication, document ACL, token revocation, and hash-chained audit database.

All operations remain 100% local and offline. This module intentionally stays
separate from `chroma_db/chroma.sqlite3` so existing vector embeddings and
retrieval indices are never modified.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

VALID_ROLES = ("admin", "engineer", "operator", "auditor")
VALID_VISIBILITIES = ("private", "department", "organization")
VALID_DOC_TYPES = ("pdf", "text", "drawing_image")
GENESIS_HASH = "0" * 64

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_AUTH_DB_PATH = os.path.join(BASE_DIR, "auth.db")
DEFAULT_SECRET_PATH = os.path.join(BASE_DIR, ".auth_secret")

_password_hasher = PasswordHasher(
    time_cost=3,
    memory_cost=65536,
    parallelism=2,
    hash_len=32,
    salt_len=16,
)

_SENSITIVE_KEY_RE = re.compile(
    r"(password|passwd|pwd|secret|token|jwt|authorization|bearer|api_key|private_key)",
    re.IGNORECASE,
)
_BEARER_VALUE_RE = re.compile(r"Bearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE)
_JWT_VALUE_RE = re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b")

MAX_FAILED_ATTEMPTS = 5
LOCKOUT_MINUTES = 5
MIN_PASSWORD_LENGTH = 10


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_now_iso() -> str:
    return utc_now().isoformat()


def parse_iso(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts)
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _restrict_file_permissions(path: str) -> None:
    """Best-effort restriction of local secret/DB file permissions."""
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def load_or_create_secret(
    secret_path: str = DEFAULT_SECRET_PATH,
    env_var: str = "AUTH_SECRET_KEY",
) -> str:
    """Load JWT signing secret from environment or local protected file."""
    env_secret = (os.environ.get(env_var) or "").strip()
    if len(env_secret) >= 32:
        return env_secret

    if os.path.exists(secret_path):
        with open(secret_path, "r", encoding="utf-8") as handle:
            existing = handle.read().strip()
        if len(existing) >= 32:
            _restrict_file_permissions(secret_path)
            return existing

    secret = secrets.token_hex(32)
    parent = os.path.dirname(os.path.abspath(secret_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{secret_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        handle.write(secret)
    os.replace(tmp_path, secret_path)
    _restrict_file_permissions(secret_path)
    return secret


def validate_password_strength(password: str) -> Tuple[bool, str]:
    """Validate minimum industrial password complexity offline."""
    if not isinstance(password, str) or len(password) < MIN_PASSWORD_LENGTH:
        return False, f"Password must be at least {MIN_PASSWORD_LENGTH} characters long."
    has_upper = any(c.isupper() for c in password)
    has_lower = any(c.islower() for c in password)
    has_digit = any(c.isdigit() for c in password)
    if not (has_upper and has_lower and has_digit):
        return (
            False,
            "Password must contain at least one uppercase letter, one lowercase letter, and one digit.",
        )
    return True, ""


def hash_password(password: str) -> str:
    """Hash a password using Argon2id."""
    return _password_hasher.hash(password)


def verify_password(password: str, password_hash: str) -> Tuple[bool, bool]:
    """Verify password against Argon2id hash. Returns (is_valid, needs_rehash)."""
    if not password or not password_hash:
        return False, False
    try:
        valid = _password_hasher.verify(password_hash, password)
        needs_rehash = valid and _password_hasher.check_needs_rehash(password_hash)
        return valid, needs_rehash
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False, False


@contextmanager
def get_connection(db_path: str = DEFAULT_AUTH_DB_PATH):
    """Open a WAL-mode SQLite connection with foreign keys and busy timeout."""
    if db_path != ":memory:":
        parent = os.path.dirname(os.path.abspath(db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=15.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        if db_path != ":memory:":
            conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA busy_timeout = 10000;")
        yield conn
    finally:
        conn.close()


def init_auth_db(db_path: str = DEFAULT_AUTH_DB_PATH) -> None:
    """Create authentication, document ACL, revocation, and audit tables idempotently."""
    with get_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    full_name TEXT NOT NULL DEFAULT '',
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('admin', 'engineer', 'operator', 'auditor')),
                    department TEXT NOT NULL DEFAULT '',
                    is_active INTEGER NOT NULL DEFAULT 1,
                    must_change_password INTEGER NOT NULL DEFAULT 0,
                    token_version INTEGER NOT NULL DEFAULT 1,
                    active_document TEXT DEFAULT NULL,
                    failed_attempts INTEGER NOT NULL DEFAULT 0,
                    locked_until TEXT DEFAULT NULL,
                    created_at TEXT NOT NULL,
                    last_login_at TEXT DEFAULT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents_acl (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    storage_name TEXT NOT NULL UNIQUE,
                    display_name TEXT NOT NULL,
                    doc_type TEXT NOT NULL CHECK (doc_type IN ('pdf', 'text', 'drawing_image')),
                    owner_id INTEGER NOT NULL,
                    visibility TEXT NOT NULL DEFAULT 'private'
                        CHECK (visibility IN ('private', 'department', 'organization')),
                    department TEXT NOT NULL DEFAULT '',
                    sha256 TEXT DEFAULT NULL,
                    is_legacy INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (owner_id) REFERENCES users(id) ON DELETE RESTRICT
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_docs_owner ON documents_acl(owner_id);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_docs_display ON documents_acl(display_name);"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS revoked_tokens (
                    jti TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    expires_at TEXT NOT NULL,
                    revoked_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_revoked_exp ON revoked_tokens(expires_at);"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    user_id INTEGER DEFAULT NULL,
                    username TEXT NOT NULL DEFAULT '',
                    role TEXT NOT NULL DEFAULT '',
                    action TEXT NOT NULL,
                    resource TEXT NOT NULL DEFAULT '',
                    status_code INTEGER NOT NULL DEFAULT 200,
                    ip_address TEXT NOT NULL DEFAULT '',
                    details TEXT NOT NULL DEFAULT '',
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL
                );
                """
            )
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise
    if db_path != ":memory:":
        _restrict_file_permissions(db_path)


def _row_to_dict(row: Optional[sqlite3.Row]) -> Optional[Dict[str, Any]]:
    return dict(row) if row is not None else None


def _public_user_dict(row: Optional[sqlite3.Row]) -> Optional[Dict[str, Any]]:
    if row is None:
        return None
    d = dict(row)
    d.pop("password_hash", None)
    return d


# ---------------------------------------------------------------------------
# Sanitization & Hash-Chained Audit Logging
# ---------------------------------------------------------------------------
# Tamper-detection limitation:
# Each audit row chains `prev_hash` -> `entry_hash` (SHA-256) inside an
# IMMEDIATE SQLite transaction. This detects partial edits, deletions, or
# insertions by unprivileged tampering or SQL bugs. However, an attacker who
# gains OS write access to `auth.db` could truncate or recompute the entire
# chain from a modified row forward unless periodic hashes are exported to an
# external append-only log or WORM medium.


def sanitize_audit_details(details: Any) -> str:
    """Redact credentials, JWTs, secrets, and overly long content from audit details."""
    if details is None:
        return ""
    if isinstance(details, dict):
        cleaned = {}
        for k, v in details.items():
            key_str = str(k)
            if _SENSITIVE_KEY_RE.search(key_str):
                cleaned[key_str] = "[REDACTED]"
            else:
                cleaned[key_str] = sanitize_audit_details(v) if isinstance(v, (dict, list)) else _scrub_text(str(v))
        raw = json.dumps(cleaned, sort_keys=True, ensure_ascii=False)
    elif isinstance(details, list):
        raw = json.dumps([_scrub_text(str(x)) for x in details[:10]], ensure_ascii=False)
    else:
        raw = _scrub_text(str(details))

    if len(raw) > 500:
        return raw[:497] + "..."
    return raw


def _scrub_text(value: str) -> str:
    scrubbed = _BEARER_VALUE_RE.sub("Bearer [REDACTED]", value)
    scrubbed = _JWT_VALUE_RE.sub("[REDACTED_JWT]", scrubbed)
    return scrubbed


def _compute_audit_entry_hash(
    timestamp: str,
    user_id: Optional[int],
    username: str,
    role: str,
    action: str,
    resource: str,
    status_code: int,
    ip_address: str,
    details: str,
    prev_hash: str,
) -> str:
    payload = json.dumps(
        {
            "timestamp": timestamp,
            "user_id": user_id,
            "username": username,
            "role": role,
            "action": action,
            "resource": resource,
            "status_code": int(status_code),
            "ip_address": ip_address,
            "details": details,
            "prev_hash": prev_hash,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def record_audit_event(
    db_path: str,
    action: str,
    resource: str = "",
    status_code: int = 200,
    user: Optional[Dict[str, Any]] = None,
    username: str = "",
    role: str = "",
    ip_address: str = "",
    details: Any = "",
) -> Dict[str, Any]:
    """Append a hash-chained audit record atomically."""
    ts = utc_now_iso()
    uid = user.get("id") if user else None
    uname = (user.get("username") if user else username) or "anonymous"
    urole = (user.get("role") if user else role) or "anonymous"
    safe_resource = _scrub_text(str(resource or ""))[:260]
    safe_details = sanitize_audit_details(details)
    safe_ip = str(ip_address or "")[:64]

    with get_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            last = conn.execute(
                "SELECT entry_hash FROM audit_logs ORDER BY id DESC LIMIT 1"
            ).fetchone()
            prev_hash = last["entry_hash"] if last else GENESIS_HASH
            entry_hash = _compute_audit_entry_hash(
                timestamp=ts,
                user_id=uid,
                username=uname,
                role=urole,
                action=str(action),
                resource=safe_resource,
                status_code=int(status_code),
                ip_address=safe_ip,
                details=safe_details,
                prev_hash=prev_hash,
            )
            cur = conn.execute(
                """
                INSERT INTO audit_logs (
                    timestamp, user_id, username, role, action, resource,
                    status_code, ip_address, details, prev_hash, entry_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    uid,
                    uname,
                    urole,
                    str(action),
                    safe_resource,
                    int(status_code),
                    safe_ip,
                    safe_details,
                    prev_hash,
                    entry_hash,
                ),
            )
            conn.execute("COMMIT;")
            return {"id": cur.lastrowid, "entry_hash": entry_hash, "prev_hash": prev_hash}
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def verify_audit_log_chain(db_path: str = DEFAULT_AUTH_DB_PATH) -> Dict[str, Any]:
    """Verify hash-chain continuity and per-row SHA-256 digests across all audit rows."""
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM audit_logs ORDER BY id ASC").fetchall()

    expected_prev = GENESIS_HASH
    verified = 0
    for row in rows:
        if row["prev_hash"] != expected_prev:
            return {
                "valid": False,
                "total_entries": len(rows),
                "verified_entries": verified,
                "first_broken_id": row["id"],
                "error": "prev_hash mismatch (possible deleted or reordered entry)",
            }
        expected_entry = _compute_audit_entry_hash(
            timestamp=row["timestamp"],
            user_id=row["user_id"],
            username=row["username"],
            role=row["role"],
            action=row["action"],
            resource=row["resource"],
            status_code=row["status_code"],
            ip_address=row["ip_address"],
            details=row["details"],
            prev_hash=row["prev_hash"],
        )
        if not secrets.compare_digest(row["entry_hash"], expected_entry):
            return {
                "valid": False,
                "total_entries": len(rows),
                "verified_entries": verified,
                "first_broken_id": row["id"],
                "error": "entry_hash mismatch (row contents altered)",
            }
        expected_prev = row["entry_hash"]
        verified += 1

    return {
        "valid": True,
        "total_entries": len(rows),
        "verified_entries": verified,
        "first_broken_id": None,
        "error": None,
    }


def list_audit_logs(
    db_path: str = DEFAULT_AUTH_DB_PATH,
    limit: int = 100,
    offset: int = 0,
    action: Optional[str] = None,
) -> Dict[str, Any]:
    limit = max(1, min(int(limit), 500))
    offset = max(0, int(offset))
    with get_connection(db_path) as conn:
        if action:
            total = conn.execute(
                "SELECT COUNT(*) AS c FROM audit_logs WHERE action = ?", (action,)
            ).fetchone()["c"]
            rows = conn.execute(
                "SELECT * FROM audit_logs WHERE action = ? ORDER BY id DESC LIMIT ? OFFSET ?",
                (action, limit, offset),
            ).fetchall()
        else:
            total = conn.execute("SELECT COUNT(*) AS c FROM audit_logs").fetchone()["c"]
            rows = conn.execute(
                "SELECT * FROM audit_logs ORDER BY id DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
    return {"total": total, "logs": [dict(r) for r in rows]}


# ---------------------------------------------------------------------------
# User Management & Credential Verification
# ---------------------------------------------------------------------------

def create_user(
    db_path: str,
    username: str,
    password: str,
    role: str,
    full_name: str = "",
    department: str = "",
    must_change_password: bool = False,
    enforce_strength: bool = True,
) -> Dict[str, Any]:
    clean_username = (username or "").strip()
    if not clean_username or not re.match(r"^[A-Za-z0-9_.-]{3,64}$", clean_username):
        raise ValueError("Username must be 3-64 characters (letters, digits, _, ., -).")
    if role not in VALID_ROLES:
        raise ValueError(f"Invalid role '{role}'. Must be one of {VALID_ROLES}.")
    if enforce_strength:
        ok, msg = validate_password_strength(password)
        if not ok:
            raise ValueError(msg)

    pw_hash = hash_password(password)
    now = utc_now_iso()
    with get_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            cur = conn.execute(
                """
                INSERT INTO users (
                    username, full_name, password_hash, role, department,
                    is_active, must_change_password, token_version, created_at
                ) VALUES (?, ?, ?, ?, ?, 1, ?, 1, ?)
                """,
                (
                    clean_username,
                    (full_name or "").strip(),
                    pw_hash,
                    role,
                    (department or "").strip(),
                    1 if must_change_password else 0,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM users WHERE id = ?", (cur.lastrowid,)).fetchone()
            conn.execute("COMMIT;")
            return _public_user_dict(row)  # type: ignore[return-value]
        except sqlite3.IntegrityError as exc:
            conn.execute("ROLLBACK;")
            raise ValueError(f"Username '{clean_username}' already exists.") from exc
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def get_user_by_id(db_path: str, user_id: int) -> Optional[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return _public_user_dict(row)


def get_user_by_username(db_path: str, username: str) -> Optional[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE username = ? COLLATE NOCASE",
            ((username or "").strip(),),
        ).fetchone()
    return _public_user_dict(row)


def list_users(db_path: str) -> List[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM users ORDER BY id ASC").fetchall()
    return [_public_user_dict(r) for r in rows if r is not None]


def update_user(
    db_path: str,
    user_id: int,
    role: Optional[str] = None,
    department: Optional[str] = None,
    full_name: Optional[str] = None,
    is_active: Optional[bool] = None,
) -> Optional[Dict[str, Any]]:
    updates: List[str] = []
    params: List[Any] = []
    bump_token_version = False

    if role is not None:
        if role not in VALID_ROLES:
            raise ValueError(f"Invalid role '{role}'.")
        updates.append("role = ?")
        params.append(role)
        bump_token_version = True
    if department is not None:
        updates.append("department = ?")
        params.append(department.strip())
    if full_name is not None:
        updates.append("full_name = ?")
        params.append(full_name.strip())
    if is_active is not None:
        updates.append("is_active = ?")
        params.append(1 if is_active else 0)
        if not is_active:
            bump_token_version = True

    if bump_token_version:
        updates.append("token_version = token_version + 1")

    if not updates:
        return get_user_by_id(db_path, user_id)

    params.append(user_id)
    with get_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            conn.execute(f"UPDATE users SET {', '.join(updates)} WHERE id = ?", params)
            row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            conn.execute("COMMIT;")
            return _public_user_dict(row)
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def set_user_password(
    db_path: str,
    user_id: int,
    new_password: str,
    must_change_password: bool = False,
    enforce_strength: bool = True,
) -> bool:
    if enforce_strength:
        ok, msg = validate_password_strength(new_password)
        if not ok:
            raise ValueError(msg)
    pw_hash = hash_password(new_password)
    with get_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            cur = conn.execute(
                """
                UPDATE users
                SET password_hash = ?, must_change_password = ?,
                    token_version = token_version + 1,
                    failed_attempts = 0, locked_until = NULL
                WHERE id = ?
                """,
                (pw_hash, 1 if must_change_password else 0, user_id),
            )
            conn.execute("COMMIT;")
            return cur.rowcount > 0
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def authenticate_user(
    db_path: str,
    username: str,
    password: str,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Verify credentials with constant-time Argon2id check and lockout handling."""
    clean_username = (username or "").strip()
    if not clean_username or not password:
        return None, "Invalid username or password."

    with get_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            row = conn.execute(
                "SELECT * FROM users WHERE username = ? COLLATE NOCASE",
                (clean_username,),
            ).fetchone()
            if row is None:
                conn.execute("COMMIT;")
                return None, "Invalid username or password."

            if not row["is_active"]:
                conn.execute("COMMIT;")
                return None, "Account is disabled. Contact your administrator."

            locked_until = parse_iso(row["locked_until"])
            now = utc_now()
            if locked_until and locked_until > now:
                conn.execute("COMMIT;")
                return None, "Account temporarily locked due to repeated failed attempts."

            valid, needs_rehash = verify_password(password, row["password_hash"])
            if not valid:
                attempts = int(row["failed_attempts"] or 0) + 1
                new_lock = None
                if attempts >= MAX_FAILED_ATTEMPTS:
                    new_lock = (now + timedelta(minutes=LOCKOUT_MINUTES)).isoformat()
                conn.execute(
                    "UPDATE users SET failed_attempts = ?, locked_until = ? WHERE id = ?",
                    (attempts, new_lock, row["id"]),
                )
                conn.execute("COMMIT;")
                if new_lock:
                    return None, "Account temporarily locked due to repeated failed attempts."
                return None, "Invalid username or password."

            new_hash = hash_password(password) if needs_rehash else row["password_hash"]
            conn.execute(
                """
                UPDATE users
                SET failed_attempts = 0, locked_until = NULL,
                    last_login_at = ?, password_hash = ?
                WHERE id = ?
                """,
                (now.isoformat(), new_hash, row["id"]),
            )
            updated = conn.execute("SELECT * FROM users WHERE id = ?", (row["id"],)).fetchone()
            conn.execute("COMMIT;")
            return _public_user_dict(updated), ""
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def set_user_active_document(db_path: str, user_id: int, storage_name: Optional[str]) -> None:
    with get_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            conn.execute(
                "UPDATE users SET active_document = ? WHERE id = ?",
                (storage_name, user_id),
            )
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def get_user_active_document(db_path: str, user_id: int) -> Optional[str]:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT active_document FROM users WHERE id = ?", (user_id,)
        ).fetchone()
    return row["active_document"] if row else None


def bootstrap_initial_admin(db_path: str) -> Optional[Tuple[str, str]]:
    """Create initial admin if zero users exist. Returns (username, temp_password) when generated."""
    with get_connection(db_path) as conn:
        count = conn.execute("SELECT COUNT(*) AS c FROM users").fetchone()["c"]
    if count > 0:
        return None

    admin_username = (os.environ.get("INITIAL_ADMIN_USERNAME") or "admin").strip()
    env_pw = (os.environ.get("INITIAL_ADMIN_PASSWORD") or "").strip()
    generated = False
    if env_pw:
        ok, msg = validate_password_strength(env_pw)
        if not ok:
            raise ValueError(f"INITIAL_ADMIN_PASSWORD invalid: {msg}")
        password = env_pw
        must_change = False
    else:
        # Ensure generated password satisfies complexity (upper + lower + digit + >= 10 chars)
        password = f"Adm1n!{secrets.token_urlsafe(10)}"
        must_change = True
        generated = True

    create_user(
        db_path=db_path,
        username=admin_username,
        password=password,
        role="admin",
        full_name="System Administrator",
        department="Security",
        must_change_password=must_change,
        enforce_strength=True,
    )
    record_audit_event(
        db_path=db_path,
        action="BOOTSTRAP_ADMIN",
        resource=f"user:{admin_username}",
        status_code=201,
        username="system",
        role="system",
        details={"generated_temp_password": generated},
    )
    return (admin_username, password) if generated else None


# ---------------------------------------------------------------------------
# Token Revocation
# ---------------------------------------------------------------------------

def revoke_token(db_path: str, jti: str, user_id: int, expires_at_iso: str) -> None:
    now = utc_now_iso()
    with get_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            conn.execute(
                """
                INSERT OR IGNORE INTO revoked_tokens (jti, user_id, expires_at, revoked_at)
                VALUES (?, ?, ?, ?)
                """,
                (jti, user_id, expires_at_iso, now),
            )
            conn.execute(
                "DELETE FROM revoked_tokens WHERE expires_at < ?",
                (now,),
            )
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def is_token_revoked(db_path: str, jti: str) -> bool:
    if not jti:
        return True
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT 1 FROM revoked_tokens WHERE jti = ?", (jti,)
        ).fetchone()
    return row is not None


# ---------------------------------------------------------------------------
# Document Ownership, Collision-Safe Storage Names & Legacy Migration
# ---------------------------------------------------------------------------

def sanitize_display_filename(filename: str) -> str:
    """Return a safe single-segment filename preserving extension."""
    base = os.path.basename((filename or "").strip())
    # Remove control chars and path separators while keeping readable industrial names
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", base).strip(" .")
    return cleaned or f"document_{uuid.uuid4().hex[:8]}"


def make_collision_safe_storage_name(user_id: int, display_name: str) -> str:
    """Generate a unique storage_name so uploads never collide or overwrite existing files."""
    safe_display = sanitize_display_filename(display_name)
    return f"u{int(user_id)}_{uuid.uuid4().hex[:8]}_{safe_display}"


def register_document(
    db_path: str,
    storage_name: str,
    display_name: str,
    doc_type: str,
    owner_id: int,
    visibility: str = "private",
    department: str = "",
    sha256: Optional[str] = None,
    is_legacy: bool = False,
) -> Dict[str, Any]:
    if doc_type not in VALID_DOC_TYPES:
        raise ValueError(f"Invalid doc_type '{doc_type}'.")
    if visibility not in VALID_VISIBILITIES:
        raise ValueError(f"Invalid visibility '{visibility}'.")

    now = utc_now_iso()
    with get_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            conn.execute(
                """
                INSERT INTO documents_acl (
                    storage_name, display_name, doc_type, owner_id,
                    visibility, department, sha256, is_legacy, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    storage_name,
                    display_name,
                    doc_type,
                    owner_id,
                    visibility,
                    (department or "").strip(),
                    sha256,
                    1 if is_legacy else 0,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM documents_acl WHERE storage_name = ?",
                (storage_name,),
            ).fetchone()
            conn.execute("COMMIT;")
            return dict(row)  # type: ignore[arg-type]
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def find_owner_document_by_hash(
    db_path: str,
    owner_id: int,
    display_name: str,
    sha256: str,
    doc_type: str,
) -> Optional[Dict[str, Any]]:
    """Find an existing document owned by the same user with identical filename and SHA-256."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT * FROM documents_acl
            WHERE owner_id = ? AND display_name = ? AND sha256 = ? AND doc_type = ?
            ORDER BY id DESC LIMIT 1
            """,
            (owner_id, display_name, sha256, doc_type),
        ).fetchone()
    return _row_to_dict(row)


def get_document_by_storage_name(
    db_path: str, storage_name: str
) -> Optional[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM documents_acl WHERE storage_name = ?",
            (storage_name,),
        ).fetchone()
    return _row_to_dict(row)


def get_document_by_id(db_path: str, doc_id: int) -> Optional[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM documents_acl WHERE id = ?", (doc_id,)
        ).fetchone()
    return _row_to_dict(row)


def resolve_image_document(db_path: str, requested_filename: str) -> Optional[Dict[str, Any]]:
    """Resolve an uploaded drawing or its derived _overview.png / _regions.png to its ACL row."""
    clean = os.path.basename((requested_filename or "").strip())
    direct = get_document_by_storage_name(db_path, clean)
    if direct is not None:
        return direct

    for suffix in ("_overview.png", "_regions.png"):
        if clean.endswith(suffix):
            stem = clean[: -len(suffix)]
            with get_connection(db_path) as conn:
                rows = conn.execute(
                    "SELECT * FROM documents_acl WHERE doc_type = 'drawing_image' AND storage_name LIKE ?",
                    (f"{stem}.%",),
                ).fetchall()
            for r in rows:
                if os.path.splitext(r["storage_name"])[0] == stem:
                    return dict(r)
    return None


def list_documents_for_user(db_path: str, user: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return documents the user is permitted to read (strictly excluding other users' private docs)."""
    uid = int(user["id"])
    role = user["role"]
    dept = (user.get("department") or "").strip()

    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT d.*, u.username AS owner_username
            FROM documents_acl d
            JOIN users u ON u.id = d.owner_id
            ORDER BY d.created_at DESC, d.id DESC
            """
        ).fetchall()

    visible: List[Dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        vis = item["visibility"]
        if item["owner_id"] == uid:
            visible.append(item)
        elif vis == "private":
            continue
        elif vis == "organization":
            visible.append(item)
        elif vis == "department":
            if role == "admin" or (dept and item["department"].lower() == dept.lower()):
                visible.append(item)
    return visible


def update_document_visibility(
    db_path: str,
    doc_id: int,
    visibility: str,
    department: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    if visibility not in VALID_VISIBILITIES:
        raise ValueError(f"Invalid visibility '{visibility}'.")
    with get_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            if department is not None:
                conn.execute(
                    "UPDATE documents_acl SET visibility = ?, department = ? WHERE id = ?",
                    (visibility, department.strip(), doc_id),
                )
            else:
                conn.execute(
                    "UPDATE documents_acl SET visibility = ? WHERE id = ?",
                    (visibility, doc_id),
                )
            row = conn.execute("SELECT * FROM documents_acl WHERE id = ?", (doc_id,)).fetchone()
            conn.execute("COMMIT;")
            return _row_to_dict(row)
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def _infer_doc_type(filename: str) -> Optional[str]:
    ext = os.path.splitext(filename)[1].lower()
    if ext == ".pdf":
        return "pdf"
    if ext == ".txt":
        return "text"
    if ext in {".jpg", ".jpeg", ".png", ".webp"}:
        return "drawing_image"
    return None


def _compute_sha256_safe(path: str) -> Optional[str]:
    if not path or not os.path.isfile(path):
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def migrate_legacy_documents(
    db_path: str = DEFAULT_AUTH_DB_PATH,
    documents_dir: Optional[str] = None,
    images_dir: Optional[str] = None,
    doc_cache_path: Optional[str] = None,
    chroma_sources: Optional[Iterable[Tuple[str, str]]] = None,
    default_visibility: str = "organization",
) -> Dict[str, int]:
    """Idempotently register pre-existing documents into `documents_acl` without modifying files or ChromaDB.

    `chroma_sources` is an optional iterable of `(source_name, document_type)` pairs read
    from ChromaDB by the caller (e.g. `api.py`) so this module never needs to open ChromaDB directly.
    """
    if default_visibility not in VALID_VISIBILITIES:
        raise ValueError(f"Invalid default_visibility '{default_visibility}'.")

    with get_connection(db_path) as conn:
        admin_row = conn.execute(
            "SELECT id, department FROM users WHERE role = 'admin' ORDER BY id ASC LIMIT 1"
        ).fetchone()
    if admin_row is None:
        raise RuntimeError("Cannot migrate legacy documents before an admin user exists.")
    owner_id = int(admin_row["id"])

    discovered: Dict[str, Tuple[str, Optional[str]]] = {}

    if chroma_sources:
        for src, dtype in chroma_sources:
            if not src:
                continue
            normalized_type = dtype if dtype in VALID_DOC_TYPES else (_infer_doc_type(src) or "text")
            discovered[src] = (normalized_type, None)

    if doc_cache_path and os.path.isfile(doc_cache_path):
        try:
            with open(doc_cache_path, "r", encoding="utf-8") as handle:
                cache_data = json.load(handle)
            if isinstance(cache_data, dict):
                for fname, meta in cache_data.items():
                    dtype = _infer_doc_type(fname) or "pdf"
                    sha = meta.get("sha256") if isinstance(meta, dict) else None
                    discovered[fname] = (dtype, sha)
        except (OSError, json.JSONDecodeError):
            pass

    if documents_dir and os.path.isdir(documents_dir):
        for entry in sorted(os.listdir(documents_dir)):
            full = os.path.join(documents_dir, entry)
            if not os.path.isfile(full):
                continue
            dtype = _infer_doc_type(entry)
            if dtype in ("pdf", "text") and entry not in discovered:
                discovered[entry] = (dtype, _compute_sha256_safe(full))

    if images_dir and os.path.isdir(images_dir):
        for entry in sorted(os.listdir(images_dir)):
            full = os.path.join(images_dir, entry)
            if not os.path.isfile(full):
                continue
            if entry.endswith(("_overview.png", "_regions.png", "_processed.jpg")):
                continue
            dtype = _infer_doc_type(entry)
            if dtype == "drawing_image" and entry not in discovered:
                discovered[entry] = (dtype, _compute_sha256_safe(full))

    inserted = 0
    skipped = 0
    now = utc_now_iso()
    with get_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            for source_name, (dtype, sha) in sorted(discovered.items()):
                existing = conn.execute(
                    "SELECT 1 FROM documents_acl WHERE storage_name = ?",
                    (source_name,),
                ).fetchone()
                if existing:
                    skipped += 1
                    continue
                if sha is None and documents_dir and dtype in ("pdf", "text"):
                    sha = _compute_sha256_safe(os.path.join(documents_dir, source_name))
                if sha is None and images_dir and dtype == "drawing_image":
                    sha = _compute_sha256_safe(os.path.join(images_dir, source_name))

                conn.execute(
                    """
                    INSERT INTO documents_acl (
                        storage_name, display_name, doc_type, owner_id,
                        visibility, department, sha256, is_legacy, created_at
                    ) VALUES (?, ?, ?, ?, ?, '', ?, 1, ?)
                    """,
                    (source_name, source_name, dtype, owner_id, default_visibility, sha, now),
                )
                inserted += 1
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise

    if inserted > 0:
        record_audit_event(
            db_path=db_path,
            action="LEGACY_DOC_MIGRATION",
            resource="documents_acl",
            status_code=200,
            username="system",
            role="system",
            details={"inserted": inserted, "skipped": skipped},
        )
    return {"inserted": inserted, "skipped": skipped}
