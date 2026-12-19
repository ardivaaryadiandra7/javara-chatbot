"""Penempelan tautan Google Maps / WhatsApp oleh kode (bukan oleh Gemini), agar URL tidak pernah karangan."""
from __future__ import annotations

import re

from src.config import MAX_STORES_IN_LINKS
from src.retrieval.kb_lookup import all_rows
from src.generation.prompt_template import t

_MAPS_RE = re.compile(
    r"\b(lokasi|alamat|dimana|di mana|maps|peta|arah|rute|patokan|jam buka|buka jam|"
    r"jam operasional|gerai|kunjung\w*|datang|location|address|where|directions?|route|map|"
    r"opening hours|hours|visit)\b", re.I)
_WA_RE = re.compile(
    r"\b(whatsapp|wa|admin|hubungi\w*|kontak|contact|customer service|cs|telepon|telpon|call|"
    r"chat dengan|reach)\b", re.I)


def _safe_url(url: str | None) -> bool:
    """Deteksi apakah URL aman untuk ditampilkan di frontend (https, tanpa spasi).

    Args:
        url: string URL

    Returns:
        bool: True bila URL aman
    """
    return bool(url) and url.startswith("https://") and not re.search(r"\s", url)


def wants_maps(question: str, hits: list[dict]) -> bool:
    """Deteksi apakah user ingin melihat lokasi / peta / arah.

    Args:
        question: teks pertanyaan
        hits: list dict dokumen hasil pencarian (lihat retriever.search)

    Returns:
        bool: True bila user ingin melihat lokasi / peta / arah
    """
    top_is_location = bool(hits) and hits[0].get("type") == "lokasi"
    return top_is_location or bool(_MAPS_RE.search(question))


def wants_whatsapp(question: str) -> bool:
    """Deteksi apakah user ingin menghubungi admin via WhatsApp.

    Args:
        question: teks pertanyaan

    Returns:
        bool: True bila user ingin menghubungi admin via WhatsApp  
    """
    return bool(_WA_RE.search(question))


def build_links(question: str, hits: list[dict], lang: str, force_whatsapp: bool = False) -> list[dict]:
    """hits = dokumen yang dipakai sebagai konteks (kosong bila jawaban ditolak).
    
    Args:
        question: teks pertanyaan
        hits: list dict dokumen hasil pencarian (lihat retriever.search)
        lang: bahasa ("id" atau "en")
        force_whatsapp: True bila ingin memaksa menampilkan link WhatsApp admin

    Returns:
        list dict tautan (tipe, label, url) untuk ditampilkan di frontend
    """
    stores = all_rows("lokasi")
    if not stores:
        return []
    links: list[dict] = []

    if wants_maps(question, hits):
        ids = [h["id"] for h in hits if h.get("type") == "lokasi" and h.get("id") in stores]
        chosen = [stores[i] for i in dict.fromkeys(ids)] or list(stores.values())
        for row in chosen[:MAX_STORES_IN_LINKS]:
            if _safe_url(row.get("link_maps")):
                links.append({"type": "maps",
                              "label": t("label_maps", lang, nama=row["nama_toko"]),
                              "url": row["link_maps"]})

    if force_whatsapp or wants_whatsapp(question):
        for row in stores.values():
            if _safe_url(row.get("link_wa_admin")):
                links.append({"type": "whatsapp", "label": t("label_wa", lang),
                              "url": row["link_wa_admin"]})
                break   # satu admin cukup; semua toko berbagi kontak yang sama

    return links