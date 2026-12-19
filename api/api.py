"""API FastAPI untuk chatbot Javara.

Jalankan dari root proyek:
    uvicorn api.api:app --reload --port 8000
Dokumentasi interaktif (Swagger): http://localhost:8000/docs
"""
from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.generation.answerer import MAX_QUESTION_CHARS, ChatAnswerer
from src.config import CORS_ORIGINS, GEMINI_API_KEY, GEMINI_MODEL
from src.intent.intent_adapter import load_intent_classifier

log = logging.getLogger("javara.api")

# ---- Skema request / response (kontrak dengan frontend) -----------------
class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=MAX_QUESTION_CHARS,
                         description="Pertanyaan pelanggan")
    lang: Literal["id", "en", "all"] | None = Field(
        None, description="Bahasa jawaban. Kosong = dideteksi dari pertanyaan")

class Link(BaseModel):
    type: Literal["maps", "whatsapp"]
    label: str
    url: str

class Source(BaseModel):
    id: str
    type: str | None = None
    distance: float

class ChatResponse(BaseModel):
    answer: str
    links: list[Link]
    refused: bool
    reason: str
    lang: Literal["id", "en", "all"]
    degraded: bool
    sources: list[Source]
    intent: str | None = None
    confidence_score: float = 0.0

# ---- Pabrik aplikasi -----------------------------------------------------
def _serialize_search(bot) -> None:
    """Retrieval menulis cache query ke file JSON; endpoint sync berjalan di banyak thread,
    jadi bagian pencarian diberi kunci. Panggilan Gemini (bagian lambat) tetap paralel."""
    retriever = getattr(bot, "retriever", None)
    if retriever is None:
        return
    lock, original = threading.Lock(), retriever.search

    def locked_search(*args, **kwargs):
        with lock:
            return original(*args, **kwargs)

    retriever.search = locked_search

def create_app(bot=None, classifier=None) -> FastAPI:
    """`bot` hanya diisi saat pengujian (bot palsu). Normalnya dibuat sekali saat server start."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.bot = bot or ChatAnswerer()   
        app.state.classifier = classifier if classifier is not None else load_intent_classifier()
        _serialize_search(app.state.bot)
        yield

    app = FastAPI(title="Javara Chatbot API", version="1.0.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.get("/health")
    def health(request: Request):
        b = request.app.state.bot
        return {
            "status": "ok",
            "llm_model": GEMINI_MODEL,
            "llm_key_set": bool(GEMINI_API_KEY),
            "max_distance": getattr(getattr(b, "retriever", None), "max_distance", None),
            "intent_classifier_loaded": request.app.state.classifier is not None,
        }

    @app.post("/chat", response_model=ChatResponse)
    def chat(req: ChatRequest, request: Request):
        try:
            result = request.app.state.bot.answer(req.message, req.lang)
            
            response_data = result if isinstance(result, dict) else result.model_dump()

            clf = request.app.state.classifier
            if clf is not None:
                pred = clf.predict(req.message)
                response_data["intent"] = pred.get("intent")
                response_data["confidence_score"] = pred.get("confidence", 0.0)
            else:
                response_data["intent"] = None
                response_data["confidence_score"] = 0.0

            return response_data
        except Exception:
            log.exception("chat gagal tak terduga")
            raise HTTPException(status_code=500, detail="Terjadi kesalahan pada server.")

    return app

app = create_app()
