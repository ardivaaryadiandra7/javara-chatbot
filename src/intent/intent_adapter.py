"""Classifier intent: memuat model langsung dari models/tfidf_lr.joblib.

Tidak bergantung pada folder proyek pelatihan. Yang dibutuhkan:
  - models/tfidf_lr.joblib      (hasil s06_train_final di proyek intent_tfidf_lr)
  - src/intent_preprocess.py    (salinan preprocess.py dari proyek pelatihan)
  - scikit-learn dan joblib terpasang (sebaiknya versi sama dengan saat melatih)
Jika model tidak ada atau gagal dimuat, load_intent_classifier() mengembalikan None dan
chatbot tetap berjalan tanpa classifier.
"""
import os
import sys
from pathlib import Path

import joblib
from sentence_transformers import SentenceTransformer

from src.config import BASE_DIR
from src.intent.intent_preprocess import normalize_text

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

INTENT_MODEL_PATH = Path(os.getenv("INTENT_MODEL_PATH", str(BASE_DIR / "models" / "tfidf_lr.joblib")))
INTENT_CONFIDENCE_THRESHOLD = float(os.getenv("INTENT_CONFIDENCE_THRESHOLD", "0.6"))
EMBEDDER_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

class IntentClassifier:
    """Klasifikasi intent berbasis TF-IDF + Logistic Regression (scikit-learn)."""
    def __init__(self, model_path=f"models/{INTENT_MODEL_PATH}", threshold: float = INTENT_CONFIDENCE_THRESHOLD, embedder_name: str = EMBEDDER_MODEL_NAME,):
        bundle = joblib.load(model_path)
        model_name = bundle.get("embedder_name", embedder_name) if isinstance(bundle, dict) else embedder_name
        self.embedder = SentenceTransformer(embedder_name) 
        self.pipe = bundle["model"] if isinstance(bundle, dict) else bundle
        self.threshold = threshold
        trained_with = bundle.get("sklearn_version") if isinstance(bundle, dict) else None
        if trained_with:
            import sklearn
            if trained_with != sklearn.__version__:
                print(f"[peringatan] Model dilatih dengan scikit-learn {trained_with}, "
                      f"yang terpasang {sklearn.__version__}. Bila hasilnya aneh, samakan versinya.")

    def predict(self, text: str, top_k: int = 3) -> dict:
        """Prediksi intent dari teks.

        Args:
            text: teks input
            top_k: jumlah intent teratas yang dikembalikan

        Returns:
            dict dengan kunci: intent, confidence, fallback, top, text_clean
        """
        clean = normalize_text(text)
        if not clean:
            return {"intent": None, "confidence": 0.0, "fallback": True, "top": [], "text_clean": ""}
        embedding = self.embedder.encode([clean])
        proba = self.pipe.predict_proba(embedding)[0]
        classes = self.pipe.classes_
        order = proba.argsort()[::-1][:top_k]
        top = [{"intent": str(classes[i]), "prob": round(float(proba[i]), 4)} for i in order]
        return {"intent": top[0]["intent"], "confidence": top[0]["prob"],
                "fallback": top[0]["prob"] < self.threshold, "top": top, "text_clean": clean}

def load_intent_classifier():
    """Muat model intent dari INTENT_MODEL_PATH.

    Returns:
        instance IntentClassifier atau None bila gagal dimuat
    """
    if not INTENT_MODEL_PATH.exists():
        print(f"[info] Model intent tidak ditemukan di {INTENT_MODEL_PATH}. "
              f"Chatbot berjalan tanpa classifier.")
        return None
    try:
        return IntentClassifier(INTENT_MODEL_PATH)
    except Exception as exc:                                    # noqa: BLE001
        print(f"[peringatan] Gagal memuat model intent: {type(exc).__name__}: {exc}")
        return None