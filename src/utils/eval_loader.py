"""TUGAS (langkah 7): membaca file evaluasi (CSV/JSON) dengan deteksi kolom otomatis.

Nama kolom file evaluasi bisa berbeda-beda, jadi skrip mencoba nama umum lebih dulu,
lalu mendeteksi kolom id dokumen dari ISI-nya (nilai yang cocok dengan id di KB).
Kolom hasil deteksi selalu dicetak agar bisa diperiksa; ganti lewat --query-col /
--expected-col bila salah.
"""
import json
import re
from pathlib import Path

import pandas as pd

QUERY_CANDIDATES = ["query", "pertanyaan", "question", "user_query", "text", "q"]
EXPECTED_CANDIDATES = ["expected_ids", "expected_id", "relevant_ids", "relevant_id", "gold_ids",
                       "gold_id", "expected_doc_ids", "expected_doc_id", "doc_ids", "doc_id",
                       "target_id", "answer_id", "expected"]
LANG_CANDIDATES = ["lang", "bahasa", "language"]
_SPLIT = re.compile(r"[;|,]")


def read_eval_file(path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".json":
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(raw, dict):
            lists = [v for v in raw.values() if isinstance(v, list) and v and isinstance(v[0], dict)]
            if not lists:
                raise ValueError(f"Struktur JSON tidak dikenali di {path.name}: harap berupa daftar objek.")
            raw = lists[0]
        return pd.DataFrame(raw)
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def parse_ids(value) -> list:
    """'prd-001' | 'prd-001;prd-002' | "['prd-001']" | ['prd-001'] -> list id."""
    if isinstance(value, (list, tuple)):
        items = value
    else:
        s = str(value).strip()
        if not s:
            return []
        if s.startswith("["):
            try:
                items = json.loads(s.replace("'", '"'))
            except Exception:
                items = _SPLIT.split(s.strip("[]"))
        else:
            items = _SPLIT.split(s)
    return [str(i).strip().strip("'\"") for i in items if str(i).strip()]


def pick_columns(df, valid_ids, query_col=None, expected_col=None, need_expected=True):
    cols = list(df.columns)
    for given, label in ((query_col, "--query-col"), (expected_col, "--expected-col")):
        if given is not None and given not in cols:
            raise ValueError(f"Kolom '{given}' ({label}) tidak ada. Kolom tersedia: {cols}")
    if need_expected and expected_col is None:
        expected_col = next((c for c in EXPECTED_CANDIDATES if c in cols), None)
        if expected_col is None:                      # deteksi dari isi kolom
            best, best_frac = None, 0.0
            for c in cols:
                ok = [bool(p) and all(i in valid_ids for i in p) for p in map(parse_ids, df[c])]
                frac = sum(ok) / len(ok)
                if frac > best_frac:
                    best, best_frac = c, frac
            if best_frac >= 0.8:
                expected_col = best
        if expected_col is None:
            raise ValueError(f"Kolom id dokumen yang diharapkan tidak ditemukan. Kolom tersedia: {cols}. "
                             f"Gunakan --expected-col NAMA_KOLOM.")
    if query_col is None:
        query_col = next((c for c in QUERY_CANDIDATES if c in cols), None)
    if query_col is None:                              # kolom teks terpanjang
        others = [c for c in cols if c != expected_col]
        query_col = max(others, key=lambda c: df[c].astype(str).str.len().mean())
    lang_col = next((c for c in LANG_CANDIDATES if c in cols), None)
    return query_col, expected_col, lang_col


def find_eval_file(stem: str, eval_dir: Path):
    for ext in (".csv", ".json"):
        p = eval_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None