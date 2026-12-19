"""Gerbang penolakan: (1) sebelum LLM berdasarkan jarak, (2) sesudah LLM berdasarkan token penolakan."""
from __future__ import annotations

from dataclasses import dataclass

from src.config import CONTEXT_MARGIN, CONTEXT_TOP_N
from src.generation.prompt_template import REFUSAL_TOKEN

@dataclass(frozen=True) #dataclass untuk memudahkan log/debug
class GateDecision:
    allowed: bool
    reason: str                    # ok | no_hits | too_far
    best_distance: float | None

def pre_gate(hits: list[dict], max_distance: float) -> GateDecision:
    """Sama dengan Retriever.is_answerable, tetapi mengembalikan alasan untuk log/debug.
    Chroma mengurutkan hasil dari jarak terkecil, jadi hits[0] adalah yang terdekat.
    
    Args:
        hits: list dict dokumen hasil pencarian (lihat retriever.search)
        max_distance: ambang jarak untuk diterima

    Returns:
        GateDecision: keputusan gerbang beserta alasan
    """
    if not hits:
        return GateDecision(False, "no_hits", None)
    best = float(hits[0]["distance"])
    if best > max_distance:
        return GateDecision(False, "too_far", best)
    return GateDecision(True, "ok", best)

def select_context(hits: list[dict], max_distance: float,
                   top_n: int = CONTEXT_TOP_N, margin: float = CONTEXT_MARGIN) -> list[dict]:
    """Ambil hit yang cukup dekat saja. Margin kecil memberi ruang bagi dokumen pendamping
    (mis. produk + FAQ) yang sedikit melewati ambang gerbang.
    
    Args:
        hits: list dict dokumen hasil pencarian (lihat retriever.search)
        max_distance: ambang jarak untuk diterima
        top_n: jumlah dokumen teratas yang dikembalikan
        margin: tambahan jarak untuk dokumen pendamping
        
    Returns:
        list dict dokumen yang cukup dekat (jarak <= max_distance + margin)
        """
    limit = max_distance + margin
    return [h for h in hits if float(h["distance"]) <= limit][:top_n]

def is_model_refusal(text: str) -> bool:
    """Deteksi respons penolakan dari LLM. Bisa dipakai untuk log/debug atau gerbang pasca-LLM.

    Args:
        text: teks respons LLM

    Returns:
        bool: True bila respons mengandung token penolakan
    """
    return REFUSAL_TOKEN in text