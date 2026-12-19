"""TUGAS 2: Normalisasi + bangun dokumen (langkah 2-4).

Tujuan: mengubah tiap baris KB menjadi dokumen siap embed (teks + metadata).
Hasil: artifacts/docs.jsonl dan reports/docs_preview.txt (untuk ditinjau manual)

Jalankan:  python -m scripts.s02_build_docs
"""
import json
import sys

import pandas as pd

from src.config import DOCS_PATH, KB_FILES, REPORT_DIR
from src.ingestion.doc_builder import build_all
from src.ingestion.kb_loader import load_csv

missing = [n for n, p in KB_FILES.items() if not p.exists()]
if missing:
    sys.exit(f"File KB tidak ditemukan: {missing}. Jalankan s01 dulu.")

frames = {name: load_csv(path) for name, path in KB_FILES.items()}
docs = build_all(frames)

with open(DOCS_PATH, "w", encoding="utf-8") as f:
    for d in docs:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")

df = pd.DataFrame({"type": [d["type"] for d in docs], "chars": [len(d["text"]) for d in docs]})
print(f"Total dokumen: {len(docs)}")
print(df.groupby("type")["chars"].agg(["count", "min", "mean", "max"]).round(0).astype(int).to_string())

preview = []
for d in docs:
    preview.append(f"=== {d['id']} ({d['type']}) ===\n{d['text']}\n--- metadata: {d['metadata']}\n")
(REPORT_DIR / "docs_preview.txt").write_text("\n".join(preview), encoding="utf-8")

print("\nContoh satu dokumen per tipe:")
seen = set()
for d in docs:
    if d["type"] not in seen:
        seen.add(d["type"])
        print(f"\n[{d['id']}]\n{d['text']}")
print(f"\nTersimpan: {DOCS_PATH}\nTinjau semua dokumen di reports/docs_preview.txt")