import os
import re
import secrets
import time
from pathlib import Path
from typing import List
import numpy as np
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from engine import FaceEngine, FaceError, FaceResult
from store import Store
THRESHOLD = float(os.getenv('FACE_THRESHOLD', '0.40'))
ENROLL_CONSISTENCY = 0.3
SAME_PERSON_MIN = 0.25
MIN_YAW_DELTA = 15.0
CHALLENGE_TTL = 30
MAX_FAILS, FAIL_WINDOW = (5, 600)
MAX_IMAGE_BYTES = 5 * 1024 * 1024
ADMIN_TOKEN = os.getenv('ADMIN_TOKEN')
app = FastAPI(title='Face verification')
engine = FaceEngine()
store = Store()
challenges: dict[str, float] = {}

def clean_username(raw: str) -> str:
    name = raw.strip().lower()
    if not re.fullmatch('[a-z0-9_.-]{3,32}', name):
        raise HTTPException(422, 'Username must be 3-32 characters: letters, numbers, . _ -')
    return name

async def read_image(f: UploadFile) -> bytes:
    data = await f.read()
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, 'Image is too large.')
    return data

async def analyze(data: bytes) -> FaceResult:
    return await run_in_threadpool(engine.analyze, data)

@app.post('/api/enroll')
async def enroll(username: str=Form(...), photos: List[UploadFile]=File(...)):
    username = clean_username(username)
    if store.exists(username):
        raise HTTPException(409, 'That username is already enrolled.')
    if not 3 <= len(photos) <= 8:
        raise HTTPException(422, 'Send between 3 and 8 photos.')
    embeddings = []
    for i, photo in enumerate(photos, start=1):
        try:
            result = await analyze(await read_image(photo))
        except FaceError as e:
            raise HTTPException(422, f'Photo {i}: {e}')
        embeddings.append(result.embedding)
    E = np.stack(embeddings)
    if (E @ E.T).min() < ENROLL_CONSISTENCY:
        raise HTTPException(422, "The photos don't look like the same person. Try again.")
    if not store.add_user(username, list(E)):
        raise HTTPException(409, 'That username is already enrolled.')
    return {'enrolled': username, 'photos': len(embeddings)}

@app.get('/api/challenge')
def challenge():
    now = time.time()
    for token in [t for t, issued in challenges.items() if now - issued > CHALLENGE_TTL]:
        del challenges[token]
    token = secrets.token_urlsafe(16)
    challenges[token] = now
    return {'token': token, 'ttl': CHALLENGE_TTL}

@app.post('/api/verify')
async def verify(username: str=Form(...), token: str=Form(...), frames: List[UploadFile]=File(...)):
    username = clean_username(username)
    if store.recent_failures(username, FAIL_WINDOW) >= MAX_FAILS:
        raise HTTPException(429, 'Too many failed attempts. Try again in a few minutes.')
    issued = challenges.pop(token, None)
    if issued is None or time.time() - issued > CHALLENGE_TTL:
        raise HTTPException(400, 'Challenge expired. Start again.')
    enrolled = store.get_embeddings(username)
    if enrolled is None:
        raise HTTPException(404, 'No enrolled face for that username.')
    if not 2 <= len(frames) <= 12:
        raise HTTPException(422, 'Send between 2 and 12 frames.')
    try:
        anchor = await analyze(await read_image(frames[0]))
    except FaceError as e:
        raise HTTPException(422, str(e))
    best_turn, same_person = (0.0, True)
    for f in frames[1:]:
        try:
            r = await analyze(await read_image(f))
        except FaceError:
            continue
        if float(r.embedding @ anchor.embedding) < SAME_PERSON_MIN:
            same_person = False
            break
        best_turn = max(best_turn, abs(r.yaw - anchor.yaw))
    if not same_person:
        store.record_failure(username)
        return {'verified': False, 'reason': 'Different people appeared during the check.'}
    if best_turn < MIN_YAW_DELTA:
        store.record_failure(username)
        return {'verified': False, 'reason': 'Liveness check failed. Turn your head when asked.'}
    score = float(np.max(enrolled @ anchor.embedding))
    verified = score >= THRESHOLD
    if verified:
        store.clear_failures(username)
    else:
        store.record_failure(username)
    return {'verified': verified, 'score': round(score, 3), 'reason': 'Match.' if verified else "Face doesn't match the enrolled user."}

@app.delete('/api/users/{username}')
def delete_user(username: str, x_admin_token: str=Header(default='')):
    if not ADMIN_TOKEN or not secrets.compare_digest(x_admin_token, ADMIN_TOKEN):
        raise HTTPException(403, 'Admin token required.')
    if not store.delete_user(clean_username(username)):
        raise HTTPException(404, 'No such user.')
    return {'deleted': username}
app.mount('/', StaticFiles(directory=Path(__file__).parent.parent / 'frontend', html=True), name='frontend')
