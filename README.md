# Faceprint

**Face verification you can start from an email link.** Open the link, agree to the consent screen, turn your head, and you're verified. No passwords, no stored photos.

Faceprint is a small, self-hosted face verification engine with a guided, step-by-step scan. It confirms that a live person is in front of the camera and that they match the face enrolled for their email.

## What it aims to solve

- **Fake and shared logins.** Tie an account to a real face instead of a password that can be passed around.
- **Photo spoofing.** A still photo can't turn its head in both directions on command.
- **Privacy worries.** Photos are processed in memory and discarded. Only an encrypted numeric faceprint is kept.
- **Heavy onboarding.** No app install and no account system required. An email address and a webcam are enough.

Good fits: school and exam check-ins, clinic or event check-in, small-business staff verification, and prototypes for any app that needs "is this really them?".

## How it works

1. **Email link.** You enter your email and receive a one-time link (expires in 15 minutes, works once).
2. **Consent.** A consent screen explains what is collected, how it's used and what's kept. The server records consent and refuses to analyse any camera frame without it.
3. **Camera.** A permission screen with capture tips.
4. **Guided scan.** Look straight, turn one way, then the other. Each step advances only when the engine measures that head position.
5. **Result.** Processing, then a result with a reference ID and remaining attempts if it failed.

A first visit enrolls the email. Later visits verify it.

Under the hood: InsightFace (`buffalo_l`) detects the face, aligns it, and produces a 512-number ArcFace embedding. Two embeddings are compared by cosine similarity against a threshold.

## Run it

    cd backend
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    uvicorn main:app

Open http://localhost:8000. The first start downloads the face models (about 300 MB).

## Email

Without SMTP settings, links are printed in the server console, which is enough for local testing.

- `SMTP_HOST`, `SMTP_PORT` (587 or 465), `SMTP_USER`, `SMTP_PASS`, `SMTP_FROM`
- `PUBLIC_URL` base URL used in the emailed link (default `http://localhost:8000`)

## Other settings

- `FACE_THRESHOLD` match threshold, default 0.40. Raise it for fewer false accepts.
- `FACE_KEY` encryption key for stored faceprints (otherwise `secret.key` is created on first run)
- `ADMIN_TOKEN` enables `DELETE /api/users/{email}` with header `X-Admin-Token`

## Project layout

- `backend/engine.py` detect, align, embed, plus quality and head-pose measurements
- `backend/store.py` encrypted faceprints, one-time links, consent records, attempt log
- `backend/main.py` API routes and email sending
- `frontend/index.html` the whole user flow

## Security notes

- Faceprints are encrypted at rest. Photos are never written to disk.
- Five failed attempts in ten minutes locks an email temporarily.
- Use HTTPS in any real deployment. Browsers only allow camera access on localhost or HTTPS.
- Tune `FACE_THRESHOLD` on your own data and test across skin tones and lighting before trusting results.

## Limitations

- The liveness check (head turns in both directions) stops photos and simple replays, but not a determined attacker with video or a 3D mask. For high-stakes use, add a dedicated anti-spoofing model.
- It verifies a face against an email's enrolled faceprint. It does not check government IDs.
- This is a student-built project, not a certified identity-verification product.
