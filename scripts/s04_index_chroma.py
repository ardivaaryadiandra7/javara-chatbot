"""TUGAS 4: Indexing ke ChromaDB.

Tujuan: menyimpan dokumen + vektor + metadata ke koleksi Chroma (jarak cosine).
- Aman dijalankan ulang (upsert); dokumen yang sudah dihapus dari KB ikut dibuang.
- Koleksi dibangun ulang otomatis jika model/dimensi embedding berubah, atau dengan --rebuild.
Hasil: folder chroma_db/ dan artifacts/index_manifest.json

Jalankan:  python -m scripts.s04_index_chroma [--rebuild]
"""
import argparse
import json
import sys

import chromadb
import numpy as np

from src.config import (CHROMA_DIR, COLLECTION_NAME, DOCS_PATH, EMBEDDINGS_PATH,
                        INDEX_MANIFEST_PATH)

"""
Ambil dokumen + embedding + fingerprint embedder
"""
ap = argparse.ArgumentParser()
ap.add_argument("--rebuild", action="store_true", help="hapus koleksi lalu bangun ulang")
args = ap.parse_args()

if not (DOCS_PATH.exists() and EMBEDDINGS_PATH.exists()):
    sys.exit("docs.jsonl / embeddings.npz belum ada. Jalankan s02 dan s03 dulu.")

"""
Dapatkan dokumen, embedding, dan fingerprint embedder dari file artifacts/embeddings.npz
"""
docs = [json.loads(line) for line in DOCS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
data = np.load(EMBEDDINGS_PATH, allow_pickle=False)
ids = [d["id"] for d in docs]
if list(data["ids"]) != ids:
    sys.exit("Urutan/isi id di embeddings.npz tidak cocok dengan docs.jsonl. Jalankan ulang s03.")
vectors = data["vectors"]
fingerprint = str(data["fingerprint"])

"""
Cek manifest indeks: jika fingerprint embedder berubah, indeks harus dibangun ulang.
"""
rebuild = args.rebuild
if INDEX_MANIFEST_PATH.exists():
    old = json.loads(INDEX_MANIFEST_PATH.read_text())
    if old.get("fingerprint") != fingerprint:
        print(f"Embedding berubah ({old.get('fingerprint')} -> {fingerprint}): koleksi dibangun ulang.")
        rebuild = True

client = chromadb.PersistentClient(path=str(CHROMA_DIR))
if rebuild:
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:                                   # koleksi belum ada
        pass
try:   # chromadb versi baru
    col = client.get_or_create_collection(COLLECTION_NAME, configuration={"hnsw": {"space": "cosine"}})
except Exception:  # versi lama
    col = client.get_or_create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})

"""
Upsert dokumen ke koleksi
"""
B = 100
for i in range(0, len(docs), B):
    s = slice(i, i + B)
    col.upsert(ids=ids[s], embeddings=vectors[s].tolist(),
               documents=[d["text"] for d in docs[s]], metadatas=[d["metadata"] for d in docs[s]])

"""
stale = dokumen yang sudah dihapus dari KB ikut dibuang dari koleksi
"""
stale = sorted(set(col.get(include=[])["ids"]) - set(ids))
if stale:
    col.delete(ids=stale)
    print(f"Dokumen usang dihapus dari indeks: {stale}")

"""
Verifikasi 
"""
n = col.count()
print(f"\nJumlah dokumen di Chroma: {n} (KB: {len(docs)})  -> {'OK' if n == len(docs) else 'TIDAK SAMA!'}")
types = {}
for m in col.get(include=["metadatas"])["metadatas"]:
    types[m["type"]] = types.get(m["type"], 0) + 1
print("Per tipe:", types)

# 1) setiap dokumen harus menemukan dirinya sendiri di peringkat 1
res = col.query(query_embeddings=vectors.tolist(), n_results=1, include=["distances"])
self_ok = sum(1 for i, r in zip(ids, res["ids"]) if r[0] == i)
print(f"Uji diri sendiri (top-1): {self_ok}/{len(ids)}")

# 2) jarak yang dilaporkan harus jarak cosine (1 - dot untuk vektor ternormalisasi)
if len(ids) >= 2:
    r = col.query(query_embeddings=[vectors[0].tolist()], n_results=len(ids), include=["distances"])
    got = dict(zip(r["ids"][0], r["distances"][0]))[ids[1]]
    expected = 1.0 - float(np.dot(vectors[0], vectors[1]))
    print(f"Cek metrik cosine: Chroma={got:.4f} vs hitungan={expected:.4f} -> "
          f"{'OK' if abs(got - expected) < 1e-3 else 'TIDAK COCOK (periksa pengaturan jarak koleksi)'}")

INDEX_MANIFEST_PATH.write_text(json.dumps({"collection": COLLECTION_NAME, "fingerprint": fingerprint,
                                           "n_docs": n, "types": types}, indent=2), encoding="utf-8")
print(f"\nIndeks tersimpan di {CHROMA_DIR}")
print("Berikutnya: uji retrieval (langkah 7).")