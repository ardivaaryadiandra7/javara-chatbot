"""Orkestrasi langkah 9: retrieve -> gerbang -> prompt -> Gemini -> sanitasi -> tempel tautan."""
from __future__ import annotations

import logging
import re

from src.generation.link_attacher import build_links
from src.generation.llm_client import GeminiClient, LLMError
from src.retrieval.kb_lookup import render_hit
from src.generation.prompt_template import build_system_prompt, build_user_prompt, detect_lang, t
from src.generation.refusal_gate import is_model_refusal, pre_gate, select_context

log = logging.getLogger("javara.chat")

MAX_QUESTION_CHARS = 500
_GREETING_RE = re.compile(
    r"^\s*(halo|hai|hi|hello|hey|selamat\s+(pagi|siang|sore|malam)|assalamualaikum)"
    r"(\s+(javara|kak|min|admin))?[\s!.,]*$", re.I)
_THANKS_RE = re.compile(r"^\s*(terima\s*kasih|makasih|thanks|thank\s*you|thx)\b", re.I)
_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.I)


def sanitize(text: str) -> str:
    """Buang URL yang mungkin diketik model dan markdown tebal; tautan resmi ditempel oleh kode.
    
    Args:
        text: teks respons LLM

    Returns:
        str: teks respons yang telah disanitasi
    """
    text = _URL_RE.sub("", text).replace("**", "").replace("__", "")
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()

def _response(answer, lang, 
              *, refused=False, reason="ok", links=None, hits=None, degraded=False):
    """Bungkus respons ke dict agar frontend mudah menampilkannya.

    Args:
        answer: teks jawaban (str)
        lang: bahasa jawaban ("id" atau "en")
        refused: True bila jawaban ditolak (mis. konteks tidak memadai)
        reason: alasan penolakan (ok | no_hits | too_far | model_refusal | llm_error | retrieval_error | empty_after_sanitize)
        links: list dict tautan (tipe, label, url) yang ditempel oleh kode (mis. Google Maps / WhatsApp)
        hits: list dict dokumen yang dipakai sebagai konteks (kosong bila jawaban ditolak)
        degraded: True bila jawaban dihasilkan fallback rule-based karena LLM gagal 

    Returns:
        dict jawaban dengan kunci: answer, links, refused, reason, lang, degraded
    """
    return {
        "answer": answer,
        "links": links or [],
        "refused": refused,
        "reason": reason,
        "lang": lang,
        "degraded": degraded,
        "sources": [{"id": h["id"], "type": h.get("type"), "distance": round(float(h["distance"]), 4)}
                    for h in (hits or [])],
    }

class ChatAnswerer:
    """Kelas untuk menghasilkan jawaban chat."""
    def __init__(self, retriever=None, llm=None):
        if retriever is None:
            from src.retrieval.retriever import Retriever   # impor di sini agar modul mudah diuji tanpa Chroma
            retriever = Retriever()
        self.retriever = retriever
        self._llm = llm

    @property #@property agar pemanggilan GeminiClient() hanya sekali (lazy init)
    def llm(self):
        """Bangun GeminiClient bila belum ada. Agar pemanggilan LLM bisa diganti di unit test.
        
        Returns:
            GeminiClient
        """
        if self._llm is None:
            self._llm = GeminiClient()
        return self._llm

    def _refuse(self, lang, question, reason, hits):
        """Bungkus respons penolakan agar frontend mudah menampilkannya.

        Args:
            lang: bahasa jawaban ("id" atau "en")
            question: teks pertanyaan
            reason: alasan penolakan (no_hits | too_far | model_refusal | llm_error | retrieval_error | empty_after_sanitize)
            hits: list dict dokumen yang dipakai sebagai konteks (kosong bila jawaban ditolak)

        Returns:
            dict jawaban dengan kunci: answer, links, refused, reason, lang, degraded
        """
        links = build_links(question, [], lang, force_whatsapp=True)
        return _response(t("refusal", lang), lang, refused=True, reason=reason, links=links, hits=hits)
    
    def answer(self, question: str, lang: str | None = None) -> dict:
        """Jawab pertanyaan dengan alur retrieval, gating, LLM, dan sanitasi.

        Args:
            question: teks pertanyaan
            lang: bahasa pertanyaan ("id" atau "en") atau None untuk deteksi otomatis

        Returns:
            dict jawaban dengan kunci: answer, links, refused, reason, lang, degraded
        """
        question = (question or "").strip()[:MAX_QUESTION_CHARS]
        lang = lang if lang in ("id", "en") else detect_lang(question)

        # 1) Cek respons cepat (kosong, sapaan, terima kasih)
        quick_reply = self._check_quick_reply(question, lang)
        if quick_reply:
            return quick_reply

        # 2) Retrieval
        try:
            hits = self.retriever.search(question)
        except Exception:
            log.exception("retrieval gagal")
            links = build_links(question, [], lang, force_whatsapp=True)
            return _response(t("error", lang), lang, refused=True, reason="retrieval_error", links=links)

        # 3) Gerbang penolakan awal
        gate = pre_gate(hits, self.retriever.max_distance)
        if not gate.allowed:
            return self._refuse(lang, question, gate.reason, hits)
        
        ctx = select_context(hits, self.retriever.max_distance)

        # 4) Generasi jawaban via LLM (beserta fallback otomatis)
        return self._generate_with_fallback(question, ctx, lang)

    def _check_quick_reply(self, question: str, lang: str) -> dict | None:
        """Menangani input kosong, sapaan, atau ucapan terima kasih tanpa memanggil RAG.
        
        Args:
            question: teks pertanyaan
            lang: bahasa pertanyaan ("id" atau "en")

        Returns:
            dict jawaban dengan kunci: answer, links, refused, reason, lang, degraded
            atau None bila tidak ada respons cepat
        """
        if not question:
            return _response(t("empty", lang), lang, reason="empty")
        if _GREETING_RE.match(question):
            return _response(t("greeting", lang), lang, reason="greeting")
        if _THANKS_RE.match(question):
            return _response(t("thanks", lang), lang, reason="thanks")
        return None

    def _generate_with_fallback(self, question: str, ctx: list, lang: str) -> dict:
        """Memanggil LLM, memvalidasi hasil, dan beralih ke rule-based jika API gagal.
        
        Args:
            question: teks pertanyaan
            ctx: list dokumen yang dipakai sebagai konteks
            lang: bahasa pertanyaan

        Returns:
            dict jawaban
        """
        try:
            raw = self.llm.generate(build_system_prompt(lang), build_user_prompt(question, ctx, lang))
        except LLMError:
            log.exception("Gemini gagal, beralih ke rule-based")
            return self._handle_llm_fallback(question, ctx, lang)

        if is_model_refusal(raw):
            return self._refuse(lang, question, "model_refusal", ctx)

        clean_answer = sanitize(raw)
        if not clean_answer:
            return self._refuse(lang, question, "empty_after_sanitize", ctx)

        return _response(clean_answer, lang, links=build_links(question, ctx, lang), hits=ctx)

    def _handle_llm_fallback(self, question: str, ctx: list, lang: str) -> dict:
        """Menyusun jawaban cadangan berbasis aturan saat LLM mengalami gangguan.
        
        Args:
            question: teks pertanyaan
            ctx: list dokumen yang dipakai sebagai konteks
            lang: bahasa pertanyaan 
            
        Returns:
            dict jawaban
        """
        fallback = render_hit(ctx[0], lang)
        if not fallback:
            links = build_links(question, [], lang, force_whatsapp=True)
            return _response(
                t("error", lang), lang, refused=True, reason="llm_error",
                links=links, hits=ctx, degraded=True
            )
        return _response(
            fallback, lang, reason="llm_error_rule_based",
            links=build_links(question, ctx, lang), hits=ctx, degraded=True
        )
