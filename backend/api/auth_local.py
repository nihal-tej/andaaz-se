from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import time
from pathlib import Path
from typing import Any, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT_DIR / "local_data"
USERS_FILE = DATA_DIR / "users.json"
SESSIONS_FILE = DATA_DIR / "sessions.json"

SESSION_COOKIE_NAME = "andaaz_session"
SESSION_TTL_SEC = 7 * 86400  # 7 days

_USERNAME_RE = re.compile(r"^[a-z0-9_.-]{3,32}$")


def _ensure_data_dir() -> None:
    """Creates `local_data/` directory if it does not already exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def _load_json(path: Path) -> dict[str, Any]:
    """Reads a JSON dict from disk, returning `{}` on missing or corrupt files."""
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_json(path: Path, data: dict[str, Any]) -> None:
    """Writes a JSON object to disk with UTF-8 encoding."""
    _ensure_data_dir()
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def normalize_username(raw: str) -> str:
    """Trims and lowercases a username so lookups are case-insensitive."""
    return (raw or "").strip().lower()


def _hash_password(password: str, salt_hex: str) -> str:
    """Derives a scrypt password digest hex string using the provided 16-byte hex salt."""
    salt = bytes.fromhex(salt_hex)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1)
    return dk.hex()


def public_user(record: dict[str, Any]) -> dict[str, str]:
    """Returns only public-safe user fields (`username`, `displayName`), stripping password hashes."""
    return {
        "username": str(record["username"]),
        "displayName": str(record.get("displayName") or record["username"]),
    }


def validate_registration(
    username: str,
    password: str,
    display_name: Optional[str] = None,
) -> tuple[str, str]:
    """Validates registration inputs and returns `(normalized_username, display_name)`."""
    clean_user = normalize_username(username)
    if not _USERNAME_RE.match(clean_user):
        raise ValueError(
            "Username must be 3-32 characters (letters, numbers, '.', '_', or '-')."
        )
    if not password or len(password) < 4:
        raise ValueError("Password must be at least 4 characters.")

    clean_display = (display_name or "").strip() or clean_user
    if len(clean_display) > 60:
        raise ValueError("Display name must be 60 characters or fewer.")
    return clean_user, clean_display


def build_user_record(
    username: str,
    password: str,
    display_name: Optional[str] = None,
) -> dict[str, Any]:
    """Validates credentials and builds a salted scrypt user record for persistence."""
    clean_user, clean_display = validate_registration(username, password, display_name)
    salt_hex = secrets.token_hex(16)
    return {
        "username": clean_user,
        "displayName": clean_display,
        "salt": salt_hex,
        "passwordHash": _hash_password(password, salt_hex),
        "createdAt": int(time.time()),
    }


def verify_user_password(record: Any, password: str) -> bool:
    """Checks `password` against a stored user record in constant time."""
    if not isinstance(record, dict):
        return False
    salt_hex = str(record.get("salt") or "")
    expected_hash = str(record.get("passwordHash") or "")
    if not salt_hex or not expected_hash:
        return False
    try:
        actual_hash = _hash_password(password or "", salt_hex)
    except ValueError:
        return False
    return hmac.compare_digest(actual_hash, expected_hash)


def _create_session(user_record: dict[str, Any]) -> str:
    """Creates a 7-day session token while pruning expired local sessions."""
    now = time.time()
    sessions = _load_json(SESSIONS_FILE)
    # Prune expired sessions opportunistically
    sessions = {
        tok: sess
        for tok, sess in sessions.items()
        if isinstance(sess, dict) and float(sess.get("expiresAt", 0)) > now
    }
    token = secrets.token_urlsafe(32)
    sessions[token] = {
        "username": user_record["username"],
        "displayName": user_record.get("displayName") or user_record["username"],
        "createdAt": int(now),
        "expiresAt": int(now + SESSION_TTL_SEC),
    }
    _save_json(SESSIONS_FILE, sessions)
    return token


def register_user(
    username: str,
    password: str,
    display_name: Optional[str] = None,
) -> tuple[dict[str, str], str]:
    """Registers a new user locally and returns `(public_user, session_token)`."""
    clean_user, _ = validate_registration(username, password, display_name)
    users = _load_json(USERS_FILE)
    if clean_user in users:
        raise ValueError(f"Username '{clean_user}' is already taken.")

    record = build_user_record(username, password, display_name)
    users[clean_user] = record
    _save_json(USERS_FILE, users)
    token = _create_session(record)
    return public_user(record), token


def authenticate_user(username: str, password: str) -> tuple[dict[str, str], str]:
    """Authenticates an existing user locally and issues a new session token."""
    clean_user = normalize_username(username)
    users = _load_json(USERS_FILE)
    record = users.get(clean_user)
    if not verify_user_password(record, password):
        raise ValueError("Invalid username or password.")

    token = _create_session(record)
    return public_user(record), token


def get_session_user(token: Optional[str]) -> Optional[dict[str, str]]:
    """Looks up an active local session token, pruning it if expired."""
    if not token:
        return None
    sessions = _load_json(SESSIONS_FILE)
    sess = sessions.get(token)
    if not isinstance(sess, dict):
        return None
    if float(sess.get("expiresAt", 0)) <= time.time():
        sessions.pop(token, None)
        _save_json(SESSIONS_FILE, sessions)
        return None
    username = sess.get("username")
    if not username:
        return None
    return {
        "username": str(username),
        "displayName": str(sess.get("displayName") or username),
    }


def logout_session(token: Optional[str]) -> None:
    """Deletes a local session token from disk."""
    if not token:
        return
    sessions = _load_json(SESSIONS_FILE)
    if token in sessions:
        sessions.pop(token, None)
        _save_json(SESSIONS_FILE, sessions)


def list_public_users() -> list[dict[str, str]]:
    """Lists all registered cooks sorted alphabetically by display name."""
    users = _load_json(USERS_FILE)
    out = [
        public_user(rec)
        for rec in users.values()
        if isinstance(rec, dict) and rec.get("username")
    ]
    out.sort(key=lambda u: u["displayName"].lower())
    return out
