"""Akses baris KB langsung dari CSV (untuk tautan dan jawaban fallback rule-based).

Memakai CSV sebagai sumber kebenaran sehingga link_maps / link_wa_admin tidak bergantung pada
metadata yang tersimpan di Chroma. Bila kb_loader.py sudah punya fungsi serupa, boleh diganti.
"""
from __future__ import annotations

import csv
from functools import lru_cache

from src.config import KB_FILES
from src.schema import SCHEMAS

@lru_cache(maxsize=None) # lru_cache untuk menghindari membaca CSV berulang kali. 
def _load(kind: str) -> dict[str, dict]:
    """Muat semua baris KB dari CSV ke dict.

    Args:
        kind: salah satu tipe dokumen: lokasi, produk, faq

    Returns:
        dict dengan kunci: id dokumen, nilai: dict baris KB
    """
    id_col = SCHEMAS[kind]["id_col"]
    with open(KB_FILES[kind], encoding="utf-8-sig", newline="") as f:
        return {r[id_col]: r for r in csv.DictReader(f) if r.get(id_col)}

def all_rows(kind: str) -> dict[str, dict]:
    """Ambil semua baris KB dari CSV.

    Args:
        kind: salah satu tipe dokumen: lokasi, produk, faq

    Returns:
        dict dengan kunci: id dokumen, nilai: dict baris KB
    """
    return _load(kind)

def get_row(kind: str, doc_id: str | None) -> dict | None:
    """Ambil baris KB dari CSV berdasarkan id dokumen.

    Args:
        kind: salah satu tipe dokumen: lokasi, produk, faq
        doc_id: id dokumen

    Returns:
        dict baris KB atau None bila tidak ditemukan
    """
    return _load(kind).get(doc_id) if doc_id else None

def _rupiah(value: str) -> str:
    """Format angka menjadi string Rupiah (Rp 1.000.000).

    Args:
        value: angka (str) atau None

    Returns:
        string Rupiah atau str(value) bila gagal
    """
    try:
        return "Rp " + f"{int(float(value)):,}".replace(",", ".")
    except (TypeError, ValueError):
        return str(value)

def _pick(row: dict, field: str, lang: str) -> str:
    """Ambil kolom bahasa Inggris (field_en) bila lang=en dan kolomnya terisi.
    
    Args:
        row: dict baris KB
        field: nama kolom
        lang: bahasa

    Returns:
        string nilai kolom
    """
    if lang == "en":
        v = (row.get(f"{field}_en") or "").strip()
        if v:
            return v
    return (row.get(field) or "").strip()

def render_hit(hit: dict, lang: str) -> str | None:
    """Jawaban rule-based dari satu hit. Dipakai saat Gemini tidak dapat diakses.
    
    Args:
        hit: dict dokumen hasil pencarian (lihat retriever.search)
        lang: bahasa

    Returns:
        string jawaban atau None bila tidak ditemukan
    """
    kind = hit.get("type")
    meta = hit.get("metadata") or {}
    if kind not in SCHEMAS:
        return None
    id_col = SCHEMAS[kind]["id_col"]
    row = get_row(kind, hit.get("id")) or get_row(kind, meta.get(id_col))
    if not row:
        return None

    if kind == "lokasi":
        if lang == "en":
            return (f"{row['nama_toko']}\nAddress: {row['alamat']}\nOpening hours: {row['jam_buka_en']}\n"
                    f"Directions: {row['patokan_arah_en']}")
        return (f"{row['nama_toko']}\nAlamat: {row['alamat']}\nJam buka: {row['jam_buka']}\n"
                f"Petunjuk arah: {row['patokan_arah']}")
    if kind == "faq":
        return _pick(row, "jawaban", lang)
    if kind == "produk":
        nama = row.get("nama_en") if lang == "en" else row.get("nama")
        lines = [f"{nama} - {_rupiah(row['harga'])} ({row['berat']})", _pick(row, "deskripsi", lang)]
        if row.get("catatan_harga"):
            lines.append(row["catatan_harga"])
        return "\n".join(l for l in lines if l)
    return None