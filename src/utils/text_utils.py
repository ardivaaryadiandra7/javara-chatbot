"""TUGAS (langkah 2): normalisasi teks ringan."""
import re
import unicodedata

_WS = re.compile(r"[ \t\u00a0]+")

def clean_text(value) -> str:
    """Rapikan spasi dan baris baru. Isi kalimat tidak diubah."""
    s = unicodedata.normalize("NFKC", str(value))
    s = s.replace("\r", " ").replace("\n", " ")
    return _WS.sub(" ", s).strip()

def format_rupiah(value) -> str:
    """24000 -> 'Rp24.000'. Hanya angka yang diformat, bukan teks lain."""
    return "Rp" + f"{int(float(value)):,}".replace(",", ".")