"""TUGAS 5: Uji cepat retrieval (langkah 7, bagian 1).

Tujuan: melihat langsung dokumen apa yang ditemukan untuk beberapa pertanyaan,
termasuk pertanyaan yang sengaja menguji bahasa, alias, dan maksud.

Jalankan:
    python -m scripts.s05_smoke_retrieval
    python -m scripts.s05_smoke_retrieval --q "ada gula semut?" --k 5
    python -m scripts.s05_smoke_retrieval --q "alamat toko" --types lokasi,faq
"""
import argparse

from src.retrieval.retriever import Retriever

DEFAULT_QUERIES = [
    "ada gula semut?",                 # alias Indonesia
    "organic red rice",                # nama EN, nama Indonesia berbeda
    "mie sehat untuk anak",            # lewat 'kegunaan'
    "rekomendasi hadiah",              # maksud
    "oleh-oleh khas Bali",             # daerah asal
    "alamat toko javara",              # lokasi
    "bagaimana cara memesan?",         # FAQ
    "siapa presiden indonesia",        # di luar konteks
]

ap = argparse.ArgumentParser()
ap.add_argument("--q", help="satu pertanyaan (kosongkan untuk memakai daftar bawaan)")
ap.add_argument("--k", type=int, default=3)
ap.add_argument("--types", help="batasi tipe dokumen, pisahkan koma: produk,faq,lokasi")
args = ap.parse_args()

rt = Retriever()
types = args.types.split(",") if args.types else None

def label(h):
    m = h["metadata"]
    return m.get("nama") or m.get("pertanyaan") or m.get("nama_toko") or h["id"]

for q in ([args.q] if args.q else DEFAULT_QUERIES):
    hits = rt.search(q, top_k=args.k, types=types)
    gate = "DIJAWAB" if rt.is_answerable(hits) else "DITOLAK (jarak > ambang)"
    print(f"\n> {q}    [{gate}, ambang={rt.max_distance}]")
    for r, h in enumerate(hits, 1):
        print(f"  {r}. {h['distance']:.3f}  {h['id']:<12} {h['type']:<7} {label(h)[:60]}")