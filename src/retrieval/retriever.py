"""TUGAS (langkah 7): Retriever - mencari dokumen paling relevan di ChromaDB.

Dipakai oleh skrip evaluasi sekarang, dan oleh endpoint /chat nanti.
`distance` adalah jarak cosine (0 = identik, makin besar makin tidak mirip).
"""
import json

import chromadb

from src.config import (CHROMA_DIR, COLLECTION_NAME, INDEX_MANIFEST_PATH,
                        RETRIEVAL_MAX_DISTANCE, RETRIEVAL_TOP_K)
from src.ingestion.embedder import get_embedder
from src.retrieval.query_embed import embed_queries_cached

class Retriever:
    """Pencarian dokumen di ChromaDB berbasis embedding."""
    def __init__(self, embedder=None, top_k: int = RETRIEVAL_TOP_K,
                 max_distance: float = RETRIEVAL_MAX_DISTANCE):
        self.embedder = embedder or get_embedder()
        self.top_k, self.max_distance = top_k, max_distance
        if INDEX_MANIFEST_PATH.exists():
            fp = json.loads(INDEX_MANIFEST_PATH.read_text()).get("fingerprint")
            if fp != self.embedder.fingerprint:
                raise RuntimeError(f"Model embedding di .env ({self.embedder.fingerprint}) berbeda "
                                   f"dengan yang dipakai membangun indeks ({fp}). Jalankan ulang s03 dan s04.")
        self.col = chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection(COLLECTION_NAME)

    def search_vector(self, vec, top_k=None, types=None) -> list:
        """Cari dokumen paling relevan dari vektor embedding.

        Args:
            vec: vektor embedding 1D (iterable)
            top_k: jumlah dokumen teratas yang dikembalikan (default RETRIEVAL_TOP_K)
            types: filter tipe dokumen (list) atau None untuk semua tipe

        Returns:
            list dict dokumen dengan kunci: id, type, distance, text, metadata
        """
        where = {"type": {"$in": list(types)}} if types else None
        res = self.col.query(query_embeddings=[list(map(float, vec))], n_results=top_k or self.top_k,
                             where=where, include=["documents", "metadatas", "distances"])
        return [{"id": i, "type": m.get("type"), "distance": float(d), "text": t, "metadata": m}
                for i, d, t, m in zip(res["ids"][0], res["distances"][0],
                                      res["documents"][0], res["metadatas"][0])]

    def search(self, query: str, top_k=None, types=None) -> list:
        """Cari dokumen paling relevan dari teks pertanyaan.

        Args:
            query: teks pertanyaan
            top_k: jumlah dokumen teratas yang dikembalikan (default RETRIEVAL_TOP_K)
            types: filter tipe dokumen (list) atau None untuk semua tipe

        Returns:
            list dict dokumen dengan kunci: id, type, distance, text, metadata
        """
        vec = embed_queries_cached(self.embedder, [query])[0]
        return self.search_vector(vec, top_k=top_k, types=types)

    def is_answerable(self, hits: list) -> bool:
        """Gerbang penolakan: True jika dokumen teratas cukup dekat.
        
        Args:
            hits: list dict dokumen hasil pencarian (lihat search/search_vector)
            
        Returns:
            bool: True jika dokumen teratas cukup dekat
        """
        return bool(hits) and hits[0]["distance"] <= self.max_distance