"""Evaluasi penggabungan classifier intent + chatbot (tanpa memanggil Gemini).

Bagian A (classifier saja): memilih ambang INTENT_REFUSE_MIN_CONF.
  - salah_tolak : pertanyaan SAH yang akan ditolak lebih dini (harus kecil)
  - tolak_dini  : pertanyaan DI LUAR KONTEKS yang ditolak lebih dini (makin besar makin baik)
Bagian B (router lengkap, mode --no-llm): ke mana tiap pertanyaan diarahkan.

Hasil: reports/intent_routing_eval.csv

Jalankan:  python scripts/s09_eval_intent_routing.py [--refuse-min-conf 0.7]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.generation.answerer import ChatAnswerer  # noqa: E402
from src.config import DOCS_PATH, EVAL_DIR, REPORT_DIR  # noqa: E402
from src.utils.eval_loader import find_eval_file, pick_columns, read_eval_file  # noqa: E402
from src.intent.intent_adapter import load_intent_classifier  # noqa: E402
from src.intent.intent_router import REFUSE_MIN_CONF, ROUTE_MIN_CONF, IntentRouter  # noqa: E402
from src.generation.llm_client import LLMError  # noqa: E402

class _NoLLM:
    def generate(self, system, user):
        raise LLMError("tanpa LLM")

ap = argparse.ArgumentParser()
ap.add_argument("--refuse-min-conf", type=float, default=REFUSE_MIN_CONF)
ap.add_argument("--route-min-conf", type=float, default=ROUTE_MIN_CONF)
args = ap.parse_args()

clf = load_intent_classifier()
if clf is None:
    sys.exit("Classifier intent belum tersedia. Latih dulu di proyek intent_tfidf_lr (s01-s06).")

valid_ids = {json.loads(l)["id"] for l in DOCS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()}
GROUPS = {"sah (eval_retrieval)": "eval_retrieval",
          "luar_konteks": "eval_out_of_context",
          "tak_terjawab": "eval_unanswerable"}
queries = {}
for name, stem in GROUPS.items():
    f = find_eval_file(stem, EVAL_DIR)
    if not f:
        print(f"[info] {stem} tidak ditemukan, dilewati.")
        continue
    df = read_eval_file(f)
    qcol, _, _ = pick_columns(df, valid_ids, need_expected=False)
    queries[name] = df[qcol].astype(str).tolist()
    print(f"{name}: {len(queries[name])} pertanyaan (kolom '{qcol}')")

# ---- Bagian A: classifier saja ------------------------------------------
preds = {g: [clf.predict(q) for q in qs] for g, qs in queries.items()}
print("\n== A1. Intent hasil prediksi per kelompok ==")
rows = [{"kelompok": g, "intent": p["intent"]} for g, ps in preds.items() for p in ps]
print(pd.crosstab(pd.DataFrame(rows)["kelompok"], pd.DataFrame(rows)["intent"]).to_string())

THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

def threshold_table(title, intents, note):
    print(f"\n== {title} ==")
    print(f"{'ambang':>7} | " + " | ".join(f"{g:>20}" for g in queries))
    for t in THRESHOLDS:
        cells = []
        for g, ps in preds.items():
            rate = sum(p["intent"] in intents and p["confidence"] >= t for p in ps) / len(ps)
            cells.append(f"{rate:>19.0%} ")
        print(f"{t:>7.1f} | " + " | ".join(cells))
    print(f"  -> {note}")

threshold_table("A2. Penolakan dini: intent 'lainnya' dengan keyakinan >= ambang", {"lainnya"},
                "kolom 'sah' = salah tolak (harus kecil); 'luar_konteks' = tolak dini (besar lebih baik)")
threshold_table("A3. Rute langsung: intent minta_admin_wa/keluhan dengan keyakinan >= ambang",
                {"minta_admin_wa", "keluhan"},
                "kolom 'sah' = pertanyaan sah yang salah diarahkan ke admin (harus kecil)")
print("\nKeyakinan rata-rata classifier per kelompok: " + ", ".join(
    f"{g}={sum(p['confidence'] for p in ps) / len(ps):.2f}" for g, ps in preds.items()))
print("Bila keyakinan umumnya rendah (misal < 0,5), router hampir selalu menyerahkan ke RAG; "
      "itu aman, tapi classifier tidak banyak membantu (lihat catatan kalibrasi).")

# ---- Bagian B: router lengkap ---------------------------------------------
bot = IntentRouter(ChatAnswerer(llm=_NoLLM()), clf, refuse_min_conf=args.refuse_min_conf,
                   route_min_conf=args.route_min_conf)
out = []
for g, qs in queries.items():
    for q in qs:
        r = bot.answer(q)
        it = r["intent"]
        out.append({"kelompok": g, "pertanyaan": q, "intent": it["label"], "keyakinan": it["confidence"],
                    "tindakan": it["action"], "ditolak": r["refused"], "alasan": r["reason"],
                    "jumlah_tautan": len(r["links"])})
res = pd.DataFrame(out)
res.to_csv(REPORT_DIR / "intent_routing_eval.csv", index=False)

print(f"\n== B1. Tindakan router (tolak dini >= {args.refuse_min_conf}, rute langsung >= {args.route_min_conf}) ==")
print(pd.crosstab(res["kelompok"], res["tindakan"]).to_string())
print("\n== B2. Persentase ditolak (oleh lapisan mana pun) ==")
print((res.groupby("kelompok")["ditolak"].mean() * 100).round(0).astype(int).astype(str).add("%").to_string())

first = next(iter(queries))
mis = res[(res["kelompok"] == first) & (res["tindakan"] != "delegate")]
print(f"\n== B3. Pertanyaan SAH yang salah diarahkan (tidak lewat RAG): {len(mis)} ==")
for r in mis.head(15).itertuples():
    print(f"  - {r.pertanyaan!r} -> intent={r.intent} ({r.keyakinan}) tindakan={r.tindakan}")
print(f"\nTersimpan: {REPORT_DIR / 'intent_routing_eval.csv'}")