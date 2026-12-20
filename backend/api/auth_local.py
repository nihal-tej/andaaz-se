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
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_json(path: Path, data: dict[str, Any]) -> None:
    _ensure_data_dir()
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def normalize_username(raw: str) -> str:
    return (raw or "").strip().lower()


def _hash_password(password: str, salt_hex: str) -> str:
    salt = bytes.fromhex(salt_hex)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1)
    return dk.hex()


def _public_user(record: dict[str, Any]) -> dict[str, str]:
    return {
        "username": record["username"],
        "displayName": record.get("displayName") or record["username"],
    }


def _create_session(user_record: dict[str, Any]) -> str:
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

    users = _load_json(USERS_FILE)
    if clean_user in users:
        raise ValueError(f"Username '{clean_user}' is already taken.")

    salt_hex = secrets.token_hex(16)
    record = {
        "username": clean_user,
        "displayName": clean_display,
        "salt": salt_hex,
        "passwordHash": _hash_password(password, salt_hex),
        "createdAt": int(time.time()),
    }
    users[clean_user] = record
    _save_json(USERS_FILE, users)
    token = _create_session(record)
    return _public_user(record), token


def authenticate_user(username: str, password: str) -> tuple[dict[str, str], str]:
    clean_user = normalize_username(username)
    users = _load_json(USERS_FILE)
    record = users.get(clean_user)
    if not isinstance(record, dict):
        raise ValueError("Invalid username or password.")

    salt_hex = record.get("salt", "")
    expected_hash = record.get("passwordHash", "")
    actual_hash = _hash_password(password or "", salt_hex)
    if not expected_hash or not hmac.compare_digest(actual_hash, expected_hash):
        raise ValueError("Invalid username or password.")

    token = _create_session(record)
    return _public_user(record), token


def get_session_user(token: Optional[str]) -> Optional[dict[str, str]]:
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
    if not token:
        return
    sessions = _load_json(SESSIONS_FILE)
    if token in sessions:
        sessions.pop(token, None)
        _save_json(SESSIONS_FILE, sessions)


def list_public_users() -> list[dict[str, str]]:
    users = _load_json(USERS_FILE)
    out = [
        _public_user(rec)
        for rec in users.values()
        if isinstance(rec, dict) and rec.get("username")
    ]
    out.sort(key=lambda u: u["displayName"].lower())
    return out
