"""TUGAS 1: Validasi knowledge base.

Tujuan: menemukan masalah data SEBELUM embedding (embedding berbayar/berkuota dan
kesalahan data akan terbawa ke jawaban chatbot).
Hasil: reports/kb_validation.txt. Exit code 1 bila ada ERROR.

Jalankan dari folder rag_chatbot:  python -m scripts.s01_validate_kb
"""
import re
import sys

import pandas as pd

from src.config import KB_FILES, REPORT_DIR
from src.ingestion.kb_loader import load_csv
from src.schema import SCHEMAS

issues = []   # (level, sumber, pesan)

def add(level, src, msg):
    """Tambahkan pesan ke issues.
    
    Args:
        level: "ERROR" | "WARN" | "INFO"
        src: nama file / sumber
        msg: pesan

    Returns:
        None
    """
    issues.append((level, src, msg))

def rows_label(df, mask, id_col, limit=8):
    """Buat label baris yang bermasalah untuk pesan.

    Args:
        df: DataFrame
        mask: boolean Series untuk baris yang bermasalah
        id_col: nama kolom id unik
        limit: jumlah id yang ditampilkan (lebih dari ini akan dipotong)

    Returns:
        str: daftar id yang bermasalah, dipotong bila terlalu panjang
    """
    ids = df.loc[mask, id_col].tolist()
    more = f" (+{len(ids) - limit} lainnya)" if len(ids) > limit else ""
    return ", ".join(ids[:limit]) + more

def check_common(name, df, sch):
    """Periksa hal-hal umum untuk semua file KB.

    Args:
        name: nama file / sumber
        df: DataFrame
        sch: skema (dari SCHEMAS)

    Returns:
        bool: True bila lolos pemeriksaan umum, False bila ada ERROR
    """
    idc = sch["id_col"]
    # kolom
    missing = [c for c in sch["columns"] if c not in df.columns]
    extra = [c for c in df.columns if c not in sch["columns"]]
    
    if missing:
        add("ERROR", name, f"Kolom wajib tidak ada: {missing}")
        return False
    if extra:
        add("WARN", name, f"Kolom tambahan (diabaikan): {extra}")
    if df.empty:
        add("ERROR", name, "File tidak berisi baris data.")
        return False
    # kosong
    for col in sch["nonempty"]:
        empty = df[col].str.strip() == ""
        if empty.any():
            add("ERROR", name, f"Kolom '{col}' kosong pada: {rows_label(df, empty, idc)}")
    # id unik dan prefix
    dup = df[idc].duplicated(keep=False)
    if dup.any():
        add("ERROR", name, f"{idc} duplikat: {sorted(set(df.loc[dup, idc]))}")
    bad_prefix = ~df[idc].str.startswith(sch["id_prefix"])
    if bad_prefix.any():
        add("WARN", name, f"{idc} tidak berawalan '{sch['id_prefix']}': {rows_label(df, bad_prefix, idc)}")
    # spasi berlebih
    for col in sch["columns"]:
        s = df[col]
        messy = (s != s.str.strip()) | s.str.contains(r"\s{2,}|\n", regex=True)
        if messy.any():
            add("INFO", name, f"Kolom '{col}': {int(messy.sum())} sel punya spasi/baris baru berlebih "
                              f"(akan dirapikan di langkah 2)")
    # perkiraan panjang dokumen (batas embedding 2048 token ~ 6000+ karakter)
    total = df[[c for c in sch["columns"] if c in df.columns]].apply(lambda r: sum(len(x) for x in r), axis=1)
    if (total > 6000).any():
        add("WARN", name, f"Teks sangat panjang (>6000 karakter): {rows_label(df, total > 6000, idc)}")
    add("INFO", name, f"{len(df)} baris, panjang teks per baris min/rata-rata/maks = "
                      f"{int(total.min())}/{int(total.mean())}/{int(total.max())} karakter")
    return True

def check_produk(df):
    """Periksa hal-hal khusus untuk file produk.

    Args:
        df: DataFrame produk

    Returns:
        None
    """
    h = pd.to_numeric(df["harga"], errors="coerce")
    bad = h.isna() | (h <= 0)
    if bad.any():
        add("ERROR", "produk", f"'harga' bukan angka positif pada: {rows_label(df, bad, 'product_id')}")
    # pemetaan kategori <-> kategori_id harus 1:1
    a = df.groupby("kategori")["kategori_id"].nunique()
    b = df.groupby("kategori_id")["kategori"].nunique()
    if (a > 1).any() or (b > 1).any():
        add("ERROR", "produk", "Pemetaan kategori <-> kategori_id tidak 1:1: "
                               f"{list(a[a > 1].index) + list(b[b > 1].index)}")
    dn = df["nama"].str.lower().str.strip().duplicated(keep=False)
    if dn.any():
        add("WARN", "produk", f"Nama produk kembar: {rows_label(df, dn, 'product_id')}")
    bad_w = ~df["berat"].str.strip().str.match(r"^\d+([.,]\d+)?\s?(g|kg|ml|l|gr)$", case=False)
    if bad_w.any():
        add("WARN", "produk", f"Format 'berat' tidak lazim: {rows_label(df, bad_w, 'product_id')}")
    add("INFO", "produk", "Jumlah per kategori: " + ", ".join(f"{k}={v}" for k, v in df["kategori"].value_counts().items()))

def check_faq(df):
    """Periksa hal-hal khusus untuk file FAQ.

    Args:
        df: DataFrame FAQ

    Returns:
        None
    """
    q = df["pertanyaan"].str.lower().str.strip()
    dq = q.duplicated(keep=False)
    if dq.any():
        add("WARN", "faq", f"Pertanyaan kembar: {rows_label(df, dq, 'faq_id')}")
    add("INFO", "faq", "Topik: " + ", ".join(f"{k}={v}" for k, v in df["topik"].value_counts().items()))

def check_lokasi(df):
    """Periksa hal-hal khusus untuk file lokasi.

    Args:
        df: DataFrame lokasi

    Returns:
        None
    """
    bad = ~df["link_maps"].str.startswith("http")
    if bad.any():
        add("ERROR", "lokasi", f"'link_maps' bukan URL: {rows_label(df, bad, 'store_id')}")
    bad = ~df["link_wa_admin"].str.startswith("https://wa.me/")
    if bad.any():
        add("WARN", "lokasi", f"'link_wa_admin' tidak berawalan https://wa.me/: {rows_label(df, bad, 'store_id')}")
    bad = ~df["no_wa_admin"].str.match(r"^62\d{8,13}$")
    if bad.any():
        add("WARN", "lokasi", f"'no_wa_admin' bukan format 62xxxxxxxxxx: {rows_label(df, bad, 'store_id')}")
    mismatch = [r.store_id for r in df.itertuples() if r.no_wa_admin not in r.link_wa_admin]
    if mismatch:
        add("WARN", "lokasi", f"Nomor di 'link_wa_admin' tidak sama dengan 'no_wa_admin': {mismatch}")
    sample = df["catatan_kontak"].str.contains(r"contoh|dummy|uji coba", case=False, regex=True)
    if sample.any():
        add("WARN", "lokasi", "Nomor WhatsApp masih CONTOH (lihat catatan_kontak). "
                              "Ganti dengan nomor yang benar sebelum demo.")

loaded = {}
for name, path in KB_FILES.items():
    if not path.exists():
        add("ERROR", name, f"File tidak ditemukan: {path}")
        continue
    df = load_csv(path)
    if check_common(name, df, SCHEMAS[name]):
        {"produk": check_produk, "faq": check_faq, "lokasi": check_lokasi}[name](df)
        loaded[name] = df

# id harus unik juga ANTAR file (id dipakai sebagai id dokumen di Chroma)
all_ids = pd.concat([df[SCHEMAS[n]["id_col"]] for n, df in loaded.items()]) if loaded else pd.Series(dtype=str)
if all_ids.duplicated().any():
    add("ERROR", "semua", f"Id bentrok antar file: {sorted(set(all_ids[all_ids.duplicated()]))}")

order = {"ERROR": 0, "WARN": 1, "INFO": 2}
lines = [f"[{lv}] ({src}) {msg}" for lv, src, msg in sorted(issues, key=lambda x: order[x[0]])]
n_err = sum(1 for i in issues if i[0] == "ERROR")
n_warn = sum(1 for i in issues if i[0] == "WARN")
lines.append(f"\nRingkasan: {n_err} ERROR, {n_warn} WARN")
lines.append("HASIL: " + ("GAGAL - perbaiki ERROR lalu jalankan ulang." if n_err else "LOLOS - lanjut ke s02."))
text = "\n".join(lines)
print(text)
(REPORT_DIR / "kb_validation.txt").write_text(text, encoding="utf-8")
sys.exit(1 if n_err else 0)