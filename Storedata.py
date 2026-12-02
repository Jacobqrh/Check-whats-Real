import os
import sqlite3
import time
from contextlib import contextmanager
from typing import List, Optional
import numpy as np
from cryptography.fernet import Fernet
DB_PATH = os.getenv('FACE_DB', 'faces.db')
KEY_PATH = os.getenv('FACE_KEY_FILE', 'secret.key')

def _load_key() -> bytes:
    env_key = os.getenv('FACE_KEY')
    if env_key:
        return env_key.encode()
    if os.path.exists(KEY_PATH):
        with open(KEY_PATH, 'rb') as f:
            return f.read()
    key = Fernet.generate_key()
    with open(KEY_PATH, 'wb') as f:
        f.write(key)
    os.chmod(KEY_PATH, 384)
    return key

class Store:

    def __init__(self):
        self.fernet = Fernet(_load_key())
        with self._tx() as db:
            db.executescript('\n                CREATE TABLE IF NOT EXISTS users (\n                    username TEXT PRIMARY KEY,\n                    created_at REAL NOT NULL\n                );\n                CREATE TABLE IF NOT EXISTS embeddings (\n                    id INTEGER PRIMARY KEY AUTOINCREMENT,\n                    username TEXT NOT NULL REFERENCES users(username) ON DELETE CASCADE,\n                    data BLOB NOT NULL\n                );\n                CREATE TABLE IF NOT EXISTS attempts (\n                    username TEXT NOT NULL,\n                    ts REAL NOT NULL\n                );\n                ')

    @contextmanager
    def _tx(self):
        db = sqlite3.connect(DB_PATH)
        db.execute('PRAGMA foreign_keys = ON')
        try:
            yield db
            db.commit()
        finally:
            db.close()

    def exists(self, username: str) -> bool:
        with self._tx() as db:
            row = db.execute('SELECT 1 FROM users WHERE username = ?', (username,)).fetchone()
        return row is not None

    def add_user(self, username: str, embeddings: List[np.ndarray]) -> bool:
        try:
            with self._tx() as db:
                db.execute('INSERT INTO users VALUES (?, ?)', (username, time.time()))
                for e in embeddings:
                    blob = self.fernet.encrypt(e.astype(np.float32).tobytes())
                    db.execute('INSERT INTO embeddings (username, data) VALUES (?, ?)', (username, blob))
            return True
        except sqlite3.IntegrityError:
            return False

    def get_embeddings(self, username: str) -> Optional[np.ndarray]:
        with self._tx() as db:
            rows = db.execute('SELECT data FROM embeddings WHERE username = ?', (username,)).fetchall()
        if not rows:
            return None
        return np.stack([np.frombuffer(self.fernet.decrypt(r[0]), dtype=np.float32) for r in rows])

    def delete_user(self, username: str) -> bool:
        with self._tx() as db:
            cur = db.execute('DELETE FROM users WHERE username = ?', (username,))
            db.execute('DELETE FROM attempts WHERE username = ?', (username,))
            return cur.rowcount > 0

    def record_failure(self, username: str) -> None:
        with self._tx() as db:
            db.execute('INSERT INTO attempts VALUES (?, ?)', (username, time.time()))

    def clear_failures(self, username: str) -> None:
        with self._tx() as db:
            db.execute('DELETE FROM attempts WHERE username = ?', (username,))

    def recent_failures(self, username: str, window_seconds: int) -> int:
        with self._tx() as db:
            row = db.execute('SELECT COUNT(*) FROM attempts WHERE username = ? AND ts > ?', (username, time.time() - window_seconds)).fetchone()
        return row[0]
