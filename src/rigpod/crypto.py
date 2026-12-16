"""Local at-rest encryption for secrets and private registry credentials."""

from __future__ import annotations

import os
from pathlib import Path

from cryptography.fernet import Fernet


class SecretBox:
    """Fernet symmetric encryption backed by an owner-only 0600 key file in data_root."""

    def __init__(self, key_path: Path) -> None:
        self.key_path = key_path
        self._fernet = Fernet(self._load_or_create_key())

    def _load_or_create_key(self) -> bytes:
        self.key_path.parent.mkdir(parents=True, exist_ok=True)
        if self.key_path.exists():
            os.chmod(self.key_path, 0o600)
            return self.key_path.read_bytes().strip()

        key = Fernet.generate_key()
        old_umask = os.umask(0o177)
        try:
            fd = os.open(str(self.key_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                os.write(fd, key)
            finally:
                os.close(fd)
        except FileExistsError:
            return self.key_path.read_bytes().strip()
        finally:
            os.umask(old_umask)
        os.chmod(self.key_path, 0o600)
        return key

    def encrypt(self, plaintext: str) -> str:
        return self._fernet.encrypt(plaintext.encode("utf-8")).decode("ascii")

    def decrypt(self, ciphertext: str) -> str:
        return self._fernet.decrypt(ciphertext.encode("ascii")).decode("utf-8")
