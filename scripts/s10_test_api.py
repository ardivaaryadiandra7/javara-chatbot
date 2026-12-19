"""Uji API tanpa Chroma/Gemini (memakai bot palsu).   python scripts/s10_test_api.py
Butuh: pip install httpx   (dipakai TestClient)"""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402
from api.api import create_app  # noqa: E402

class FakeBot:
    retriever = SimpleNamespace(max_distance=0.362, search=lambda q, **k: [])

    def answer(self, q, lang=None):
        if q == "boom":
            raise RuntimeError("rahasia internal")
        return {"answer": f"echo: {q}", "refused": False, "reason": "ok", "lang": lang or "id",
                "degraded": False,
                "links": [{"type": "maps", "label": "Buka", "url": "https://maps.google.com/?q=a"}],
                "sources": [{"id": "prd-001", "type": "produk", "distance": 0.2}]}

def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        sys.exit(1)

with TestClient(create_app(bot=FakeBot())) as c:
    r = c.get("/health")
    check("GET /health", r.status_code == 200 and r.json()["status"] == "ok")
    r = c.post("/chat", json={"message": "halo"})
    check("POST /chat ok + skema", r.status_code == 200 and r.json()["links"][0]["type"] == "maps")
    r = c.post("/chat", json={"message": "hi", "lang": "en"})
    check("lang diteruskan", r.json()["lang"] == "en")
    check("message kosong -> 422", c.post("/chat", json={"message": ""}).status_code == 422)
    check("tanpa message -> 422", c.post("/chat", json={}).status_code == 422)
    check("lang tak valid -> 422", c.post("/chat", json={"message": "a", "lang": "fr"}).status_code == 422)
    check("terlalu panjang -> 422", c.post("/chat", json={"message": "a" * 501}).status_code == 422)
    r = c.post("/chat", json={"message": "boom"})
    check("error tak terduga -> 500 tanpa bocor detail",
          r.status_code == 500 and "rahasia" not in r.text)
    r = c.options("/chat", headers={"Origin": "http://localhost:5173",
                                    "Access-Control-Request-Method": "POST",
                                    "Access-Control-Request-Headers": "content-type"})
    check("CORS preflight", r.status_code == 200 and "access-control-allow-origin" in r.headers)
print("\nSemua pengujian API lulus")