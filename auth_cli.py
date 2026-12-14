"""Offline CLI administration tool for air-gapped Industrial AI deployments.

Supports user provisioning, password resets, account activation, audit-log
hash-chain verification, and offline self-signed LAN TLS certificate generation.
"""

from __future__ import annotations

import argparse
import getpass
import ipaddress
import json
import os
import sys
from datetime import timedelta

from auth_db import (
    DEFAULT_AUTH_DB_PATH,
    VALID_ROLES,
    bootstrap_initial_admin,
    get_user_by_username,
    init_auth_db,
    list_users,
    record_audit_event,
    set_user_password,
    update_user,
    create_user,
    utc_now,
    verify_audit_log_chain,
)


def _prompt_password(confirm: bool = True) -> str:
    pw = getpass.getpass("Password: ")
    if confirm:
        pw2 = getpass.getpass("Confirm password: ")
        if pw != pw2:
            raise ValueError("Passwords do not match.")
    return pw


def generate_self_signed_tls_cert(
    cert_path: str,
    key_path: str,
    hostname: str = "localhost",
    lan_ip: str = "",
    days: int = 365,
) -> None:
    """Generate a local offline X.509 TLS certificate + RSA private key using cryptography."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Industrial AI On-Premise"),
        x509.NameAttribute(NameOID.COMMON_NAME, hostname or "localhost"),
    ])

    san_entries = [
        x509.DNSName("localhost"),
        x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
    ]
    if hostname and hostname.lower() != "localhost":
        san_entries.append(x509.DNSName(hostname))
    if lan_ip:
        san_entries.append(x509.IPAddress(ipaddress.ip_address(lan_ip)))

    now = utc_now()
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=max(1, int(days))))
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )

    for target in (cert_path, key_path):
        parent = os.path.dirname(os.path.abspath(target))
        if parent:
            os.makedirs(parent, exist_ok=True)

    with open(key_path, "wb") as f:
        f.write(
            key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.PKCS8,
                encryption_algorithm=serialization.NoEncryption(),
            )
        )
    try:
        os.chmod(key_path, 0o600)
    except OSError:
        pass

    with open(cert_path, "wb") as f:
        f.write(cert.public_bytes(serialization.Encoding.PEM))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline administration CLI for Industrial AI Authentication & RBAC"
    )
    parser.add_argument(
        "--db",
        default=DEFAULT_AUTH_DB_PATH,
        help=f"Path to auth SQLite database (default: {DEFAULT_AUTH_DB_PATH})",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init-db", help="Initialize auth.db schema")
    p_init.add_argument("--bootstrap-admin", action="store_true", help="Create initial admin if empty")

    p_create = sub.add_parser("create-user", help="Create a new local user")
    p_create.add_argument("--username", required=True)
    p_create.add_argument("--role", required=True, choices=VALID_ROLES)
    p_create.add_argument("--full-name", default="")
    p_create.add_argument("--department", default="")
    p_create.add_argument("--password", default=None, help="Optional password (omit to prompt securely)")
    p_create.add_argument("--must-change-password", action="store_true")

    sub.add_parser("list-users", help="List registered local users")

    p_reset = sub.add_parser("reset-password", help="Reset a user's password offline")
    p_reset.add_argument("--username", required=True)
    p_reset.add_argument("--password", default=None)
    p_reset.add_argument("--must-change-password", action="store_true")

    p_active = sub.add_parser("set-active", help="Enable or disable a user account")
    p_active.add_argument("--username", required=True)
    p_active.add_argument("--active", required=True, choices=["true", "false"])

    sub.add_parser("verify-audit", help="Verify hash-chain integrity of audit_logs")

    p_tls = sub.add_parser("generate-tls-cert", help="Generate offline self-signed LAN TLS certificate")
    p_tls.add_argument("--cert", default=os.path.join(os.path.dirname(DEFAULT_AUTH_DB_PATH), "certs", "server.crt"))
    p_tls.add_argument("--key", default=os.path.join(os.path.dirname(DEFAULT_AUTH_DB_PATH), "certs", "server.key"))
    p_tls.add_argument("--hostname", default="localhost")
    p_tls.add_argument("--lan-ip", default="")
    p_tls.add_argument("--days", type=int, default=365)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    db_path = args.db

    if args.command == "init-db":
        init_auth_db(db_path)
        print(f"Initialized auth database at: {db_path}")
        if args.bootstrap_admin:
            created = bootstrap_initial_admin(db_path)
            if created:
                uname, _ = created
                print(f"Bootstrapped initial admin '{uname}' with a generated temporary password.")
                print(
                    "Set an accessible password with the reset-password command; "
                    "the temporary password is not displayed."
                )
            else:
                print("Admin or existing users already present; bootstrap skipped.")
        return 0

    if args.command == "create-user":
        init_auth_db(db_path)
        password = args.password if args.password is not None else _prompt_password(confirm=True)
        user = create_user(
            db_path=db_path,
            username=args.username,
            password=password,
            role=args.role,
            full_name=args.full_name,
            department=args.department,
            must_change_password=args.must_change_password,
        )
        record_audit_event(
            db_path=db_path,
            action="CLI_CREATE_USER",
            resource=f"user:{user['username']}",
            status_code=201,
            username="cli_admin",
            role="admin",
            details={"created_role": user["role"], "department": user["department"]},
        )
        print(json.dumps(user, indent=2))
        return 0

    if args.command == "list-users":
        init_auth_db(db_path)
        print(json.dumps(list_users(db_path), indent=2))
        return 0

    if args.command == "reset-password":
        init_auth_db(db_path)
        user = get_user_by_username(db_path, args.username)
        if user is None:
            print(f"User '{args.username}' not found.", file=sys.stderr)
            return 1
        password = args.password if args.password is not None else _prompt_password(confirm=True)
        set_user_password(
            db_path=db_path,
            user_id=user["id"],
            new_password=password,
            must_change_password=args.must_change_password,
        )
        record_audit_event(
            db_path=db_path,
            action="CLI_RESET_PASSWORD",
            resource=f"user:{user['username']}",
            status_code=200,
            username="cli_admin",
            role="admin",
        )
        print(f"Password updated and active sessions invalidated for '{user['username']}'.")
        return 0

    if args.command == "set-active":
        init_auth_db(db_path)
        user = get_user_by_username(db_path, args.username)
        if user is None:
            print(f"User '{args.username}' not found.", file=sys.stderr)
            return 1
        active = args.active == "true"
        updated = update_user(db_path, user["id"], is_active=active)
        record_audit_event(
            db_path=db_path,
            action="CLI_SET_ACTIVE",
            resource=f"user:{user['username']}",
            status_code=200,
            username="cli_admin",
            role="admin",
            details={"is_active": active},
        )
        print(json.dumps(updated, indent=2))
        return 0

    if args.command == "verify-audit":
        init_auth_db(db_path)
        result = verify_audit_log_chain(db_path)
        print(json.dumps(result, indent=2))
        return 0 if result["valid"] else 2

    if args.command == "generate-tls-cert":
        generate_self_signed_tls_cert(
            cert_path=args.cert,
            key_path=args.key,
            hostname=args.hostname,
            lan_ip=args.lan_ip,
            days=args.days,
        )
        print(f"Generated offline TLS certificate: {args.cert}")
        print(f"Generated private key: {args.key}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
