"""Small authenticated, encrypted snapshots. Never stores user media bytes."""
import base64
import hashlib
import json
import os
from pathlib import Path
import secrets
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

MAGIC = b'PDDBOT-STATE-1\0'
MAX_BYTES = 2 * 1024 * 1024


class StateError(RuntimeError):
    pass


class StateStore:
    def __init__(self, path: Path, key: str, owner: int):
        try:
            raw = base64.urlsafe_b64decode(key)
            if len(raw) != 32:
                raise ValueError()
        except Exception:
            raise StateError('STATE_KEY должен содержать отдельный ключ шифрования из 32 байт.') from None
        self.path, self.owner = Path(path), owner
        self.cipher = AESGCM(raw)
        self.sequence, self.last_digest = 0, None

    def decode(self, data):
        if len(data) > MAX_BYTES or not data.startswith(MAGIC):
            raise StateError('Некорректный снимок памяти. Перезапись остановлена.')
        try:
            payload = json.loads(self.cipher.decrypt(data[len(MAGIC):len(MAGIC)+12],
                data[len(MAGIC)+12:], MAGIC).decode('utf-8'))
            if payload.get('version') != 1 or payload.get('owner') != self.owner:
                raise ValueError()
            if not isinstance(payload.get('sequence'), int) or payload['sequence'] < 1:
                raise ValueError()
            if not isinstance(payload.get('runtime'), dict):
                raise ValueError()
            return payload
        except Exception:
            raise StateError('Память не расшифрована или относится к другому владельцу. Перезапись остановлена.') from None

    def load(self):
        if not self.path.exists():
            return None
        payload = self.decode(self.path.read_bytes())
        self.sequence = payload['sequence']
        self.last_digest = self.digest(payload['runtime'])
        return payload['runtime']

    @staticmethod
    def digest(runtime):
        return hashlib.sha256(json.dumps(runtime, ensure_ascii=False, sort_keys=True).encode()).digest()

    def save(self, runtime):
        digest = self.digest(runtime)
        if digest == self.last_digest and self.path.exists():
            return
        payload = {'version': 1, 'owner': self.owner, 'sequence': self.sequence + 1, 'runtime': runtime}
        raw = json.dumps(payload, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        if len(raw) > MAX_BYTES - 128:
            raise StateError('Снимок памяти превысил ограничение размера.')
        nonce = secrets.token_bytes(12)
        encrypted = MAGIC + nonce + self.cipher.encrypt(nonce, raw, MAGIC)
        self.write_bytes(encrypted)
        self.sequence += 1
        self.last_digest = digest

    def write_bytes(self, data):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix('.tmp')
        with temporary.open('wb') as stream:
            os.chmod(temporary, 0o600)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, self.path)
