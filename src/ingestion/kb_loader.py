""" 
Membaca file KB. 
Semua kolom dibaca sebagai teks agar 
id dan nomor WhatsApp tidak rusak.
"""
from pathlib import Path
import pandas as pd

def load_csv(path: Path) -> pd.DataFrame:
    """Baca file CSV KB.

    Args:
        path: jalur file CSV
        
    Returns:
        DataFrame pandas dengan semua kolom sebagai teks
    """
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    return df