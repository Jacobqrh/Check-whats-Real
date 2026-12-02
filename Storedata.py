import hashlib
import os
import secrets
import sqlite3
import time
from contextlib import contextmanager
from typing import List, Optional

import numpy as np
from cryptography.fernet import Fernet

DB_PATH = os.getenv("FACE_DB", "faces.db")
KEY_PATH = os.getenv("FACE_KEY_FILE", "secret.key")


def _load_key() -> bytes:
    env_key = os.getenv("FACE_KEY")
    if env_key:
        return env_key.encode()
    if os.path.exists(KEY_PATH):
        with open(KEY_PATH, "rb") as f:
            return f.read()
    key = Fernet.generate_key()
    with open(KEY_PATH, "wb") as f:
        f.write(key)
    os.chmod(KEY_PATH, 0o600)
    return key


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class Store:
    def __init__(self):
        self.fernet = Fernet(_load_key())
        with self._tx() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    username TEXT PRIMARY KEY,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS embeddings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL REFERENCES users(username) ON DELETE CASCADE,
                    data BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS attempts (
                    username TEXT NOT NULL,
                    ts REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS invites (
                    token_hash TEXT PRIMARY KEY,
                    email TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    used INTEGER NOT NULL DEFAULT 0
                );
                """
            )

    @contextmanager
    def _tx(self):
        db = sqlite3.connect(DB_PATH)
        db.execute("PRAGMA foreign_keys = ON")
        try:
            yield db
            db.commit()
        finally:
            db.close()

    def exists(self, username: str) -> bool:
        with self._tx() as db:
            row = db.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone()
        return row is not None

    def add_user(self, username: str, embeddings: List[np.ndarray]) -> bool:
        try:
            with self._tx() as db:
                db.execute("INSERT INTO users VALUES (?, ?)", (username, time.time()))
                for e in embeddings:
                    blob = self.fernet.encrypt(e.astype(np.float32).tobytes())
                    db.execute("INSERT INTO embeddings (username, data) VALUES (?, ?)", (username, blob))
            return True
        except sqlite3.IntegrityError:
            return False

    def get_embeddings(self, username: str) -> Optional[np.ndarray]:
        with self._tx() as db:
            rows = db.execute("SELECT data FROM embeddings WHERE username = ?", (username,)).fetchall()
        if not rows:
            return None
        return np.stack([np.frombuffer(self.fernet.decrypt(r[0]), dtype=np.float32) for r in rows])

    def delete_user(self, username: str) -> bool:
        with self._tx() as db:
            cur = db.execute("DELETE FROM users WHERE username = ?", (username,))
            db.execute("DELETE FROM attempts WHERE username = ?", (username,))
            return cur.rowcount > 0

    def record_failure(self, username: str) -> None:
        with self._tx() as db:
            db.execute("INSERT INTO attempts VALUES (?, ?)", (username, time.time()))

    def clear_failures(self, username: str) -> None:
        with self._tx() as db:
            db.execute("DELETE FROM attempts WHERE username = ?", (username,))

    def recent_failures(self, username: str, window_seconds: int) -> int:
        with self._tx() as db:
            row = db.execute(
                "SELECT COUNT(*) FROM attempts WHERE username = ? AND ts > ?",
                (username, time.time() - window_seconds),
            ).fetchone()
        return row[0]

    def create_invite(self, email: str) -> str:
        token = secrets.token_urlsafe(32)
        with self._tx() as db:
            db.execute(
                "INSERT INTO invites (token_hash, email, created_at) VALUES (?, ?, ?)",
                (_hash(token), email, time.time()),
            )
        return token

    def get_invite_email(self, token: str, ttl_seconds: int) -> Optional[str]:
        with self._tx() as db:
            row = db.execute(
                "SELECT email, created_at, used FROM invites WHERE token_hash = ?", (_hash(token),)
            ).fetchone()
        if row is None or row[2] or time.time() - row[1] > ttl_seconds:
            return None
        return row[0]

    def consume_invite(self, token: str) -> None:
        with self._tx() as db:
            db.execute("UPDATE invites SET used = 1 WHERE token_hash = ?", (_hash(token),))

    def invites_in_window(self, email: str, window_seconds: int) -> int:
        with self._tx() as db:
            row = db.execute(
                "SELECT COUNT(*) FROM invites WHERE email = ? AND created_at > ?",
                (email, time.time() - window_seconds),
            ).fetchone()
        return row[0]
