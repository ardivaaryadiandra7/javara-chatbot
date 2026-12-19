"""Menggabungkan classifier intent dengan chatbot RAG (ChatAnswerer).

Alur:  pesan -> classifier intent -> salah satu tindakan:
  admin_link : intent minta_admin_wa -> tautan WhatsApp admin (tanpa RAG/LLM)
  complaint  : intent keluhan        -> permintaan maaf + tautan admin (tanpa RAG/LLM)
  refuse     : intent lainnya (keyakinan tinggi) -> penolakan sopan (tanpa RAG/LLM)
  delegate   : selain itu / tidak yakin -> diserahkan ke ChatAnswerer (RAG + gerbang retrieval)

Classifier hanya bertindak bila yakin. Jika ragu, keputusan tetap di tangan gerbang
retrieval yang sudah ada, jadi kesalahan classifier tidak langsung merugikan pengguna.
"""
import logging
import os
import re

from src.utils.contact import load_contact

log = logging.getLogger(__name__)

# Keyakinan minimum agar intent 'lainnya' langsung ditolak, dan agar intent minta_admin_wa/keluhan
# langsung dijawab tanpa RAG. Kalibrasi dengan s10 memakai data kamu.
REFUSE_MIN_CONF = float(os.getenv("INTENT_REFUSE_MIN_CONF", "0.7"))
ROUTE_MIN_CONF = float(os.getenv("INTENT_ROUTE_MIN_CONF", "0.9"))

TEXT = {
    "admin_link": {
        "id": "Tentu! Kamu bisa menghubungi admin Javara lewat WhatsApp di tautan berikut.",
        "en": "Sure! You can contact the Javara admin on WhatsApp using the link below.",
    },
    "complaint": {
        "id": "Mohon maaf atas ketidaknyamanannya. Agar cepat ditangani, silakan hubungi admin Javara "
              "lewat WhatsApp dan sertakan detail pesananmu.",
        "en": "We are sorry for the inconvenience. To get this handled quickly, please contact the Javara "
              "admin on WhatsApp and include your order details.",
    },
    "refuse": {
        "id": "Maaf, aku hanya bisa membantu seputar produk Javara, cara pemesanan, dan lokasi toko. "
              "Ada yang ingin kamu tanyakan tentang itu?",
        "en": "Sorry, I can only help with Javara products, how to order, and the store location. "
              "Is there anything about those you would like to ask?",
    },
}
LABEL_WA = {"id": "Chat WhatsApp Admin", "en": "Chat with Admin on WhatsApp"}
REASON = {"admin_link": "intent_minta_admin_wa", "complaint": "intent_keluhan", "refuse": "intent_lainnya"}

_EN = {"the", "is", "are", "do", "does", "you", "your", "can", "i", "how", "what", "where", "when",
       "which", "have", "has", "a", "of", "to", "for", "with", "and", "in", "on", "my", "me", "please",
       "store", "open", "contact", "order", "there", "any", "it", "this", "that", "would", "like"}
_ID = {"yang", "dan", "di", "ke", "dari", "untuk", "apa", "bagaimana", "dimana", "ada", "bisa", "saya",
       "aku", "kamu", "tidak", "gak", "ga", "mau", "dong", "ya", "nya", "produk", "toko", "pesan",
       "berapa", "kapan", "apakah", "itu", "ini", "dengan", "atau", "jam", "buka", "alamat", "minta",
       "gimana", "mana", "belum", "sudah", "lagi", "juga", "buat", "bikin"}

# ---- Guardrail Regex --------------------------------------------------
# Kata kunci eksplisit jika user memang meminta kontak/admin/WA
_ADMIN_EXPLICIT_RE = re.compile(
    r"\b(wa|whatsapp|admin|cs|customer\s*service|telepon|telp|nomor|no\s*hp|hubungi|kontak|chat|contact)\b",
    re.I,
)
# Pola pertanyaan informasi umum (bukan keluhan)
_INFO_QUESTION_RE = re.compile(
    r"^\s*(apakah|apa\s+itu|bagaimana\s+cara|gimana\s+cara|cara|berapa|kapan|dimana|di\s+mana|what|how|is|are|do|does|can)\b",
    re.I,
)
# Kata negatif yang menandakan masalah nyata / keluhan
_NEGATIVE_COMPLAINT_RE = re.compile(
    r"\b(gagal|error|eror|rusak|basi|kadaluarsa|expired|kecewa|komplain|protes|salah|kurang|hilang|"
    r"belum\s+(masuk|sampai|diterima)|tidak\s+(bisa|sesuai|masuk)|gak\s+(bisa|sesuai|masuk)|"
    r"nggak\s+(bisa|sesuai|masuk)|lambat|lama|batal|refund|retur)\b",
    re.I,
)

def detect_lang(text: str) -> str:
    """Deteksi bahasa pesan (id/en) berdasarkan kata kunci.

    Args:
        text: teks input

    Returns:
        "id" atau "en"
    """
    tokens = re.findall(r"[a-zA-Z']+", text.lower())
    return "en" if sum(t in _EN for t in tokens) > sum(t in _ID for t in tokens) else "id"

class IntentRouter:
    """Router intent: gabungkan classifier intent dengan ChatAnswerer (RAG)."""
    def __init__(self, answerer, intent_clf=None, contact=None,
                 refuse_min_conf=REFUSE_MIN_CONF, route_min_conf=ROUTE_MIN_CONF):
        self.answerer = answerer
        self.intent_clf = intent_clf
        self.contact = load_contact() if contact is None else contact
        self.refuse_min_conf = refuse_min_conf
        self.route_min_conf = route_min_conf

    def classify(self, question: str):
        """Klasifikasi intent dari pertanyaan.

        Args:
            question: teks pertanyaan

        Returns:
            dict prediksi intent (lihat IntentClassifier.predict) 
            atau None bila classifier tidak tersedia
        """
        if self.intent_clf is None or not question:
            return None
        try:
            return self.intent_clf.predict(question)
        except Exception as exc:                                # noqa: BLE001
            log.warning("Classifier intent gagal: %s: %s", type(exc).__name__, exc)
            return None

    def decide(self, pred, question: str = "") -> str:
        """Tentukan tindakan dari prediksi intent.

        Args:
            pred: dict prediksi intent (lihat IntentClassifier.predict) atau None
            question: teks pertanyaan (opsional, untuk guardrail)

        Returns:
            salah satu tindakan: admin_link, complaint, refuse, delegate
        """
        if not pred or pred.get("intent") is None:
            return "delegate"
        intent, conf = pred["intent"], pred.get("confidence", 0.0)
        if intent == "lainnya":
            return "refuse" if conf >= self.refuse_min_conf else "delegate"
        if conf < self.route_min_conf:          # kurang yakin -> serahkan ke RAG
            return "delegate"
        if intent == "minta_admin_wa":
             # Guardrail: hanya arahkan ke WA jika user benar-benar menyebut admin/WA/kontak
            if question and not _ADMIN_EXPLICIT_RE.search(question):
                return "delegate"
            return "admin_link"
        if intent == "keluhan":
            # Guardrail: jika kalimat tanya informasi tanpa kata keluhan/negatif, serahkan ke RAG
            if question and _INFO_QUESTION_RE.search(question) and not _NEGATIVE_COMPLAINT_RE.search(question):
                return "delegate"
            return "complaint"

        return "delegate"                       # tanya_produk / tanya_lokasi -> RAG

    def _deterministic(self, action: str, question: str, lang):
        """Tentukan jawaban deterministik dari tindakan.

        Args:
            action: salah satu tindakan: admin_link, complaint, refuse
            question: teks pertanyaan (opsional, untuk guardrail)
            lang: bahasa pertanyaan (id/en) atau None untuk deteksi otomatis

        Returns:
            dict jawaban deterministik dengan kunci: answer, links, refused, reason, lang, degraded
            atau None bila tidak ada jawaban deterministik
        """
        lang = lang if lang in ("id", "en") else detect_lang(question)
        links, note = [], None
        if action in ("admin_link", "complaint"):
            url = self.contact.get("link_wa_admin")
            if not url:
                log.warning("link_wa_admin tidak tersedia; pesan diserahkan ke ChatAnswerer.")
                return None
            links = [{"type": "whatsapp", "label": LABEL_WA[lang], "url": url}]
            note = self.contact.get("catatan_kontak") or None
        return {"answer": TEXT[action][lang], "links": links, "refused": action == "refuse",
                "reason": REASON[action], "lang": lang, "degraded": False, "sources": [],
                "contact_note": note}

    def answer(self, question: str, lang=None) -> dict:
        """Jawab pertanyaan dengan gabungan classifier intent + ChatAnswerer.

        Args:
            question: teks pertanyaan
            lang: bahasa pertanyaan (id/en) atau None untuk deteksi otomatis

        Returns:
            dict jawaban dengan kunci: answer, links, refused, reason, lang, degraded
        """
        q = (question or "").strip()
        pred = self.classify(q)
        action = self.decide(pred, q)
        res = self._deterministic(action, q, lang) if action != "delegate" else None
        if res is None:
            action = "delegate"
            res = self.answerer.answer(question, lang)
        res["intent"] = {"label": pred["intent"] if pred else None,
                         "confidence": round(float(pred["confidence"]), 4) if pred else None,
                         "action": action}
        return res