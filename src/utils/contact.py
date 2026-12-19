"""Kontak toko (Maps dan WhatsApp) dibaca langsung dari kb_lokasi.csv.

Dipakai untuk jawaban yang tidak melewati RAG (minta admin, keluhan), jadi tidak
bergantung pada hasil retrieval.
"""
import csv

from src.config import KB_FILES

_FIELDS = ("nama_toko", "link_maps", "no_wa_admin", "link_wa_admin", "catatan_kontak")


def load_contact() -> dict:
    try:
        with open(KB_FILES["lokasi"], encoding="utf-8-sig", newline="") as f:
            row = next(csv.DictReader(f))
    except (OSError, StopIteration):
        return {}
    return {k: (row.get(k) or "").strip() for k in _FIELDS}