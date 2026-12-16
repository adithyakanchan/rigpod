"""Local at-rest encryption for secrets and private registry credentials."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

from rigpod.errors import RigpodError

logger = logging.getLogger(__name__)

# Marks values encrypted in columns that older versions stored as plaintext.
_SEALED_PREFIX = "enc:v1:"
_FINGERPRINT_PREFIX = "hmac-sha256:"


class SecretBox:
    """Fernet symmetric encryption backed by an owner-only 0600 key file in data_root."""

    def __init__(self, key_path: Path) -> None:
        self.key_path = key_path
        key = self._load_or_create_key()
        self._fernet = Fernet(key)
        self._fingerprint_key = hmac.digest(key, b"rigpod request fingerprint v1", "sha256")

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

    def seal(self, plaintext: str) -> str:
        """Encrypt a value for a column that may also hold plaintext from an older version."""
        return _SEALED_PREFIX + self.encrypt(plaintext)

    def unseal(self, stored: str) -> str:
        if not stored.startswith(_SEALED_PREFIX):
            return stored
        try:
            return self.decrypt(stored.removeprefix(_SEALED_PREFIX))
        except InvalidToken as exc:
            raise RigpodError(
                f"Stored credentials cannot be decrypted with {self.key_path}. "
                "Restore the original master key, or recreate the affected resource.",
                code="decryption_failed",
            ) from exc

    def ensure_sealed(self, stored: str) -> str:
        return stored if stored.startswith(_SEALED_PREFIX) else self.seal(stored)

    def seal_env(self, env: dict[str, str]) -> str:
        return self.seal(json.dumps(env)) if env else "{}"

    def unseal_env(self, stored: str | None) -> dict[str, str]:
        return json.loads(self.unseal(stored or "{}"))

    def unseal_env_for_display(self, stored: str | None) -> dict[str, str]:
        """Like `unseal_env`, but empty if the master key was lost, so listing and stopping work."""
        try:
            return self.unseal_env(stored)
        except RigpodError as exc:
            logger.warning("%s", exc.message)
            return {}

    def fingerprint(self, text: str) -> str:
        """Keyed digest, so a stored fingerprint cannot be used to guess the credentials in it."""
        digest = hmac.new(self._fingerprint_key, text.encode("utf-8"), hashlib.sha256)
        return _FINGERPRINT_PREFIX + digest.hexdigest()

    def ensure_fingerprint(self, stored: str) -> str:
        return stored if stored.startswith(_FINGERPRINT_PREFIX) else self.fingerprint(stored)
