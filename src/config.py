import os
from pathlib import Path
from dotenv import load_dotenv

def load_dotenv(path):
    """Load simple KEY=VALUE entries without requiring python-dotenv."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return

    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if value[:1] == value[-1:] and value[:1] in ("'", '"'):
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)

BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")

# ---- Lokasi file --------------------------------------------------------
KB_DIR = BASE_DIR / "data" / "kb"
KB_FILES = {
    "produk": KB_DIR / "kb_produk.csv",
    "faq": KB_DIR / "kb_faq.csv",
    "lokasi": KB_DIR / "kb_lokasi.csv",
}
ARTIFACT_DIR = BASE_DIR / "artifacts"
REPORT_DIR = BASE_DIR / "reports"
CHROMA_DIR = BASE_DIR / "chroma_db"

DOCS_PATH = ARTIFACT_DIR / "docs.jsonl"                  # hasil langkah 2-4
EMBEDDINGS_PATH = ARTIFACT_DIR / "embeddings.npz"        # hasil langkah 5
EMBED_CACHE_PATH = ARTIFACT_DIR / "embedding_cache.json" # cache agar tidak panggil API ulang
INDEX_MANIFEST_PATH = ARTIFACT_DIR / "index_manifest.json"
COLLECTION_NAME = "javara_kb"

# ---- Embedding ----------------------------------------------------------
EMBEDDER = os.getenv("EMBEDDER", "gemini").lower()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "768"))
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "16"))
EMBED_SLEEP_SEC = float(os.getenv("EMBED_SLEEP_SEC", "1.0"))

for _d in (ARTIFACT_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---- Retrieval dan evaluasi (langkah 7-8) -------------------------------
EVAL_DIR = BASE_DIR / "data" / "eval"
QUERY_CACHE_PATH = ARTIFACT_DIR / "query_cache.json"
THRESHOLD_PATH = ARTIFACT_DIR / "retrieval_threshold.json"
RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "4"))
# NILAI SEMENTARA sampai dikalibrasi dengan s07_calibrate_threshold
RETRIEVAL_MAX_DISTANCE = float(os.getenv("RETRIEVAL_MAX_DISTANCE", "0.5"))

# ---- Generasi jawaban (langkah 9) ---------------------------------------
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "").strip() or "gemini-3.5-flash-lite"
GEMINI_TEMPERATURE = float(os.getenv("GEMINI_TEMPERATURE", "0.2"))
GEMINI_MAX_OUTPUT_TOKENS = int(os.getenv("GEMINI_MAX_OUTPUT_TOKENS", "1024"))
GEMINI_THINKING_BUDGET = int(os.getenv("GEMINI_THINKING_BUDGET", "0"))  # 0 = matikan thinking; -1 = jangan kirim
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))
LLM_TIMEOUT_SEC = float(os.getenv("LLM_TIMEOUT_SEC", "30"))
CONTEXT_TOP_N = int(os.getenv("CONTEXT_TOP_N", "3"))         # maks dokumen yang dikirim ke Gemini
CONTEXT_MARGIN = float(os.getenv("CONTEXT_MARGIN", "0.05"))  # toleransi di atas RETRIEVAL_MAX_DISTANCE
MAX_STORES_IN_LINKS = int(os.getenv("MAX_STORES_IN_LINKS", "3"))

CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]