"""Credentials encryption for secure storage."""

import base64
import hashlib
import json
import os
import sys

from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2

from src.storage.config import settings


def derive_key(password: str, salt: bytes) -> bytes:
    kdf = PBKDF2(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=100000,
    )
    return base64.urlsafe_b64encode(kdf.derive(password.encode()))


def get_encryption_key() -> bytes | None:
    key_env = settings.credentials_key_env
    key = os.environ.get(key_env)
    if not key:
        return None
    salt = b"warningmap_salt_v1"
    return derive_key(key, salt)


def encrypt_credentials(credentials: dict) -> dict:
    key = get_encryption_key()
    if key is None:
        return credentials
    f = Fernet(key)
    encrypted = {}
    for k, v in credentials.items():
        if isinstance(v, str) and v:
            encrypted[k] = f.encrypt(v.encode()).decode()
        else:
            encrypted[k] = v
    encrypted["_encrypted"] = True
    return encrypted


def decrypt_credentials(credentials: dict) -> dict:
    if not credentials.get("_encrypted"):
        return credentials
    key = get_encryption_key()
    if key is None:
        raise ValueError("No encryption key available")
    f = Fernet(key)
    decrypted = {}
    for k, v in credentials.items():
        if k == "_encrypted":
            continue
        if isinstance(v, str) and v:
            try:
                decrypted[k] = f.decrypt(v.encode()).decode()
            except Exception:
                decrypted[k] = v
        else:
            decrypted[k] = v
    return decrypted


def save_encrypted_credentials(
    credentials: dict,
    config_path: str = "config/credentials.json",
) -> None:
    from pathlib import Path

    encrypted = encrypt_credentials(credentials)
    path = Path(config_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(encrypted, f, indent=2)


def load_encrypted_credentials(config_path: str = "config/credentials.json") -> dict:
    from pathlib import Path

    path = Path(config_path)
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        credentials = json.load(f)
    if credentials.get("_encrypted"):
        return decrypt_credentials(credentials)
    return credentials


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "generate-key":
        key = Fernet.generate_key()
        print(f"Generated encryption key: {key.decode()}")
        print(f"Set {settings.credentials_key_env} environment variable with this key")
    else:
        print("Usage: python -m src.utils.credentials generate-key")
        print("  Generate a new encryption key")
