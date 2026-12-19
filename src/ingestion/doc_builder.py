"""TUGAS: mengubah baris KB menjadi dokumen (teks + metadata).

1 baris = 1 dokumen. Teks inilah yang di-embed; metadata dipakai untuk filter,
sitasi sumber, dan tautan (Maps/WhatsApp) di respons.
"""

from src.utils.text_utils import clean_text, format_rupiah

def _c(row, col) -> str:
    """Ambil kolom dari baris, bersihkan teksnya.

    Args:
        row: baris (pandas Series)
        col: nama kolom

    Returns:
        teks bersih (str)
    """
    return clean_text(row[col])

def _meta(d: dict) -> dict:
    """Chroma hanya menerima str/int/float/bool; hapus nilai kosong.
    
    Args:
        d: dict metadata

    Returns:
        dict metadata dengan nilai kosong dihapus
    """
    out = {}
    for k, v in d.items():
        if v is None or v == "":
            continue
        out[k] = v if isinstance(v, (int, float, bool)) else str(v)
    return out

def build_produk_doc(row) -> dict:
    """Bangun dokumen dari baris produk.

    Args:
        row: baris produk (pandas Series)

    Returns:
        dict dokumen dengan kunci: id, type, text, metadata
    """
    nama, nama_en = _c(row, "nama"), _c(row, "nama_en")
    judul = nama if nama.lower() == nama_en.lower() else f"{nama} ({nama_en})"
    harga = int(float(row["harga"]))
    text = "\n".join([
        judul,
        f"Kategori: {_c(row, 'kategori_id')} ({_c(row, 'kategori')})",
        f"Deskripsi: {_c(row, 'deskripsi')}",
        f"Description: {_c(row, 'deskripsi_en')}",
        f"Bahan: {_c(row, 'bahan')}",
        f"Kegunaan: {_c(row, 'kegunaan')}",
        f"Asal: {_c(row, 'daerah_asal')} | Berat: {_c(row, 'berat')} | Harga: {format_rupiah(harga)}",
    ])
    # catatan_harga sengaja TIDAK dimasukkan: identik di semua baris (jadi aturan prompt)
    return {"id": _c(row, "product_id"), "type": "produk", "text": text,
            "metadata": _meta({"type": "produk", "product_id": _c(row, "product_id"),
                               "nama": nama, "nama_en": nama_en, "kategori": _c(row, "kategori"),
                               "kategori_id": _c(row, "kategori_id"), "harga": harga,
                               "daerah_asal": _c(row, "daerah_asal"), "berat": _c(row, "berat"),
                               "source": _c(row, "source")})}

def build_faq_doc(row) -> dict:
    """Bangun dokumen dari baris FAQ.

    Args:
        row: baris FAQ (pandas Series)

    Returns:
        dict dokumen dengan kunci: id, type, text, metadata
    """
    topik = _c(row, "topik").replace("_", " ")
    text = "\n".join([
        f"Topik: {topik}",
        f"Pertanyaan: {_c(row, 'pertanyaan')}",
        f"Question: {_c(row, 'pertanyaan_en')}",
        f"Jawaban: {_c(row, 'jawaban')}",
        f"Answer: {_c(row, 'jawaban_en')}",
    ])
    return {"id": _c(row, "faq_id"), "type": "faq", "text": text,
            "metadata": _meta({"type": "faq", "faq_id": _c(row, "faq_id"),
                               "topik": _c(row, "topik"), "pertanyaan": _c(row, "pertanyaan"),
                               "source": _c(row, "source")})}

def build_lokasi_doc(row) -> dict:
    """Bangun dokumen dari baris lokasi.

    Args:
        row: baris lokasi (pandas Series)

    Returns:
        dict dokumen dengan kunci: id, type, text, metadata
    """
    text = "\n".join([
        _c(row, "nama_toko"),
        f"Alamat: {_c(row, 'alamat')}",
        f"Link Google Maps: {_c(row, 'link_maps')}", 
        f"Jam buka: {_c(row, 'jam_buka')}",
        f"Opening hours: {_c(row, 'jam_buka_en')}",
        f"Petunjuk arah: {_c(row, 'patokan_arah')}",
        f"Directions: {_c(row, 'patokan_arah_en')}",
        f"Kontak WhatsApp admin: {_c(row, 'no_wa_admin')}",
    ])
    return {"id": _c(row, "store_id"), "type": "lokasi", "text": text,
            "metadata": _meta({"type": "lokasi", "store_id": _c(row, "store_id"),
                               "nama_toko": _c(row, "nama_toko"), "link_maps": _c(row, "link_maps"),
                               "no_wa_admin": _c(row, "no_wa_admin"),
                               "link_wa_admin": _c(row, "link_wa_admin"),
                               "catatan_kontak": _c(row, "catatan_kontak"),
                               "source": _c(row, "source")})}

# Daftar builder dokumen
BUILDERS = {"produk": build_produk_doc, 
            "faq": build_faq_doc, 
            "lokasi": build_lokasi_doc}

def build_all(frames: dict) -> list:
    """Bangun semua dokumen dari semua frame KB.

    Args:
        frames: dict nama_frame -> pandas DataFrame

    Returns:
        list dokumen (dict) dengan kunci: id, type, text, metadata
    """
    docs = []
    for name in ("produk", "faq", "lokasi"):
        if name in frames:
            docs += [BUILDERS[name](r) for _, r in frames[name].iterrows()]
    ids = [d["id"] for d in docs]
    if len(ids) != len(set(ids)):
        raise ValueError("Ada id dokumen yang kembar antar file KB.")
    return docs