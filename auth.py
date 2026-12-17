"""Password hashing, verification, and user ID validation helpers."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets

_PBKDF2_ITERATIONS = 600_000
_USER_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._@-]{1,62}[a-z0-9]$|^[a-z0-9]{2,64}$")
_PASSWORD_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnpqrstuvwxyz23456789@#$%"


def normalize_user_id(user_id: str) -> str:
    """Normalize a user ID by trimming whitespace and lowercasing."""
    return user_id.strip().lower()


def validate_user_id(user_id: str) -> tuple[bool, str]:
    """Validate normalized user ID format and return (ok, normalized_or_error)."""
    norm = normalize_user_id(user_id)
    if len(norm) < 3 or len(norm) > 64:
        return False, "User ID must be between 3 and 64 characters."
    if not _USER_ID_PATTERN.match(norm):
        return False, "User ID may contain letters, numbers, '.', '_', '@', and '-' only."
    return True, norm


def hash_password(password: str, *, iterations: int = _PBKDF2_ITERATIONS) -> str:
    """Hash a plaintext password using salted PBKDF2-HMAC-SHA256."""
    if not password or len(password) < 6:
        raise ValueError("Password must be at least 6 characters long.")
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2-HMAC-SHA256 hash."""
    if not password or not stored_hash:
        return False
    parts = stored_hash.split("$")
    if len(parts) != 4 or parts[0] != "pbkdf2_sha256":
        return False
    try:
        iterations = int(parts[1])
        salt = bytes.fromhex(parts[2])
        expected = bytes.fromhex(parts[3])
    except ValueError:
        return False
    if iterations <= 0 or not salt or not expected:
        return False
    computed = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(computed, expected)


def generate_temp_password(length: int = 12) -> str:
    """Generate a readable random password for provisioning a user account."""
    safe_len = max(8, length)
    return "".join(secrets.choice(_PASSWORD_ALPHABET) for _ in range(safe_len))
