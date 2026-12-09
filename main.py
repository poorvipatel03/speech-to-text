"""Speech-to-Text: FastAPI + faster-whisper (open source) + PostgreSQL/SQLite."""
import os, json, asyncio, time
from datetime import datetime
from typing import Optional

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Depends, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime, Float
from sqlalchemy.orm import sessionmaker, declarative_base, Session

# ---------- Database ----------
DB_URL = os.getenv("DATABASE_URL", "sqlite:///./app.db")
if DB_URL.startswith("postgres://"):
    DB_URL = DB_URL.replace("postgres://", "postgresql+psycopg2://", 1)
elif DB_URL.startswith("postgresql://"):
    DB_URL = DB_URL.replace("postgresql://", "postgresql+psycopg2://", 1)

engine = create_engine(DB_URL, connect_args={"check_same_thread": False} if DB_URL.startswith("sqlite") else {})
SessionLocal = sessionmaker(bind=engine, autoflush=False)
Base = declarative_base()


class Transcription(Base):
    __tablename__ = "transcriptions"
    id = Column(Integer, primary_key=True, index=True)
    text = Column(Text, nullable=False)
    language = Column(String(16))
    duration_sec = Column(Float, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)


Base.metadata.create_all(engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def to_dict(t: Transcription):
    return {"id": t.id, "text": t.text, "language": t.language,
            "duration_sec": t.duration_sec, "created_at": t.created_at.isoformat() + "Z"}


# ---------- Speech model (self-hosted, open source) ----------
_model = None
# Roman-script prompt nudges Whisper to write Hinglish in Latin letters
HINGLISH_PROMPT = "Haan, main office ja raha hoon. Meeting kal hai, please confirm kar do."


def get_model():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel
        _model = WhisperModel(os.getenv("WHISPER_MODEL", "small"), device="cpu", compute_type="int8")
    return _model


def transcribe(audio: np.ndarray, language: str, script: str):
    """audio: float32 mono 16kHz. language: 'auto' | 'hi' | 'en'. script: 'native' | 'roman'."""
    if audio.size < 8000:  # < 0.5 s
        return "", None
    lang = None if language == "auto" else language
    prompt = HINGLISH_PROMPT if script == "roman" else None
    segments, info = get_model().transcribe(
        audio, language=lang, initial_prompt=prompt, beam_size=1,
        vad_filter=True, condition_on_previous_text=False)
    return " ".join(s.text.strip() for s in segments).strip(), info.language


# ---------- App ----------
app = FastAPI(title="Speech to Text")


class TextIn(BaseModel):
    text: str
    language: Optional[str] = None


@app.get("/api/transcriptions")
def list_all(db: Session = Depends(get_db)):
    rows = db.query(Transcription).order_by(Transcription.created_at.desc()).all()
    return [to_dict(r) for r in rows]


@app.post("/api/transcriptions", status_code=201)
def create(body: TextIn, db: Session = Depends(get_db)):
    t = Transcription(text=body.text, language=body.language)
    db.add(t); db.commit(); db.refresh(t)
    return to_dict(t)


@app.put("/api/transcriptions/{tid}")
def update(tid: int, body: TextIn, db: Session = Depends(get_db)):
    t = db.get(Transcription, tid)
    if not t:
        raise HTTPException(404, "Not found")
    t.text = body.text
    if body.language:
        t.language = body.language
    db.commit(); db.refresh(t)
    return to_dict(t)


@app.delete("/api/transcriptions/{tid}", status_code=204)
def delete(tid: int, db: Session = Depends(get_db)):
    t = db.get(Transcription, tid)
    if not t:
        raise HTTPException(404, "Not found")
    db.delete(t); db.commit()


@app.websocket("/ws/transcribe")
async def ws_transcribe(ws: WebSocket):
    """Client sends: JSON {"type":"start","language":..,"script":..}, then binary int16 PCM @16kHz,
    then JSON {"type":"stop"}. Server replies with {"type":"partial"|"final", "text":..}."""
    await ws.accept()
    language, script = "auto", "native"
    chunks, total, last_run = [], 0, 0
    PARTIAL_EVERY = 16000 * 2          # re-transcribe every ~2 s of new audio
    WINDOW = 16000 * 25                # partials look at the last 25 s only
    try:
        while True:
            msg = await ws.receive()
            if msg.get("bytes") is not None:
                pcm = np.frombuffer(msg["bytes"], dtype=np.int16).astype(np.float32) / 32768.0
                chunks.append(pcm); total += pcm.size
                if total - last_run >= PARTIAL_EVERY:
                    last_run = total
                    audio = np.concatenate(chunks)[-WINDOW:]
                    text, lang = await asyncio.to_thread(transcribe, audio, language, script)
                    await ws.send_json({"type": "partial", "text": text, "language": lang})
            elif msg.get("text") is not None:
                data = json.loads(msg["text"])
                if data["type"] == "start":
                    language, script = data.get("language", "auto"), data.get("script", "native")
                elif data["type"] == "stop":
                    audio = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
                    text, lang = await asyncio.to_thread(transcribe, audio, language, script)
                    saved = None
                    if text:
                        db = SessionLocal()
                        try:
                            t = Transcription(text=text, language=lang, duration_sec=round(audio.size / 16000, 1))
                            db.add(t); db.commit(); db.refresh(t); saved = to_dict(t)
                        finally:
                            db.close()
                    await ws.send_json({"type": "final", "text": text, "saved": saved})
                    chunks, total, last_run = [], 0, 0
            elif msg.get("type") == "websocket.disconnect":
                break
    except (WebSocketDisconnect, RuntimeError):
        pass


app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def index():
    return FileResponse("static/index.html")
