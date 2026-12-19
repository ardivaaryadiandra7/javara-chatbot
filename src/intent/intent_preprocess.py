"""Preprocessing teks untuk classifier intent.

SALINAN dari intent_tfidf_lr/preprocess.py. Harus IDENTIK dengan versi yang dipakai saat
melatih model. Jika kamu mengubah kamus slang atau aturan di proyek pelatihan, salin ulang
file itu ke sini, lalu latih ulang dan salin ulang model-nya.
"""
import re
import unicodedata

SLANG = {
    "blm": "belum", "udh": "sudah", "udah": "sudah", "sdh": "sudah",
    "gmn": "bagaimana", "gimana": "bagaimana", "gmna": "bagaimana",
    "gw": "saya", "gue": "saya", "aku": "saya",
    "ga": "tidak", "gak": "tidak", "nggak": "tidak", "ngga": "tidak",
    "gk": "tidak", "tdk": "tidak",
    "yg": "yang", "dgn": "dengan", "utk": "untuk", "krn": "karena",
    "jgn": "jangan", "dmn": "di mana", "dimana": "di mana", "brp": "berapa",
    "bs": "bisa", "bsa": "bisa", "dr": "dari", "tp": "tapi",
    "pesenan": "pesanan", "nyampe": "sampai", "sampe": "sampai", "smpe": "sampai",
    "makasih": "terima kasih", "thx": "terima kasih", "wa": "whatsapp",
    "min": "admin",   # di konteks toko online, "min" = admin
}

_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_REPEAT = re.compile(r"(.)\1{2,}")                # "nooooo" -> "noo"
_KEEP = re.compile(r"[^a-z0-9?\s]")                # simpan huruf, angka, spasi, '?'
_QMARK = re.compile(r"\?+")                        # "???" -> " ? "
_SPACES = re.compile(r"\s+")

def normalize_text(text) -> str:
    """Bersihkan satu pesan. Mengembalikan string kosong jika input tidak valid.
    
    Args:
        text: teks input (str atau None)
        
    Returns:   
        teks bersih (str)
    """
    if text is None or (isinstance(text, float) and text != text):  # None / NaN
        return ""
    t = unicodedata.normalize("NFKC", str(text)).lower()
    t = _URL.sub(" ", t)
    t = _MENTION.sub(" ", t)
    t = _REPEAT.sub(r"\1\1", t)
    t = _KEEP.sub(" ", t)
    t = _QMARK.sub(" ? ", t)                       # pisahkan "?" agar slang tetap terbaca
    tokens = [SLANG.get(tok, tok) for tok in t.split()]
    return _SPACES.sub(" ", " ".join(tokens)).strip()
