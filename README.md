# Speech to Text (Hindi + English, real-time)

**Stack:** FastAPI · faster-whisper (open-source Whisper, self-hosted, multilingual) · PostgreSQL (SQLite fallback) · vanilla JS.

## How it works
1. Browser captures mic audio, converts to 16 kHz PCM, streams it over a WebSocket (`/ws/transcribe`).
2. Server buffers audio and re-transcribes every ~2 s → live partial text appears on screen.
3. On **Stop**, a final pass runs on the full audio and the result is saved to the DB.
4. Dashboard lists history with **Create / Read / Update / Delete** (`/api/transcriptions`).

Language options: *Auto-detect*, *Hindi*, *English*. Script option: *Native* (Devanagari for Hindi) or
*Roman* (Hinglish in Latin letters).

## Run locally
```bash
docker compose up --build          # app on http://localhost:8000 (Postgres included)
# or
pip install -r requirements.txt && uvicorn main:app --reload   # uses SQLite
```
Mic access needs `localhost` or HTTPS.

## API
| Method | Path | Purpose |
|---|---|---|
| GET | /api/transcriptions | list |
| POST | /api/transcriptions | create `{text, language}` |
| PUT | /api/transcriptions/{id} | edit text |
| DELETE | /api/transcriptions/{id} | delete |
| WS | /ws/transcribe | live audio stream |

## Deploy
- **Render / Railway:** New Web Service from this repo (Docker), add a Postgres instance, set `DATABASE_URL`
  and `WHISPER_MODEL=base` (use `small` if you have ≥2 GB RAM).
- **AWS EC2 / any VM:** `docker compose up -d` behind Caddy/Nginx with HTTPS.

Env vars: `DATABASE_URL`, `WHISPER_MODEL` (tiny/base/small/medium), `PORT`.
