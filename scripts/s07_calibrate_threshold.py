"""TUGAS 7: Kalibrasi ambang penolakan (langkah 8).

Tujuan: menentukan jarak maksimum top-1 agar pertanyaan di luar konteks ditolak,
sementara pertanyaan yang sah tetap dijawab.
  - positif  : pertanyaan eval_retrieval yang dokumen benarnya muncul di top-k
  - negatif 1: eval_out_of_context   (sama sekali bukan urusan Javara)
  - negatif 2: eval_unanswerable     (terlihat relevan tetapi datanya tidak ada)
Hasil: artifacts/retrieval_threshold.json dan saran nilai untuk .env

Jalankan:  python -m scripts.s07_calibrate_threshold [--k 4]
"""
import argparse
import json

import numpy as np

from src.config import DOCS_PATH, EVAL_DIR, RETRIEVAL_TOP_K, THRESHOLD_PATH
from src.utils.eval_loader import find_eval_file, parse_ids, pick_columns, read_eval_file
from src.retrieval.query_embed import embed_queries_cached
from src.retrieval.retriever import Retriever

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, default=RETRIEVAL_TOP_K)
args = ap.parse_args()

docs = [json.loads(l) for l in DOCS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
valid_ids = {d["id"] for d in docs}
rt = Retriever(top_k=max(10, args.k))


def search_all(df, qcol):
    vecs = embed_queries_cached(rt.embedder, df[qcol].tolist())
    out = []
    for v in vecs:
        out.append(rt.search_vector(v, top_k=max(10, args.k)))
    return out


# ---- positif -------------------------------------------------------------
pos = np.array([])
p = find_eval_file("eval_retrieval", EVAL_DIR)
if p:
    df = read_eval_file(p)
    qcol, ecol, _ = pick_columns(df, valid_ids)
    df["_exp"] = df[ecol].map(parse_ids)
    all_hits = search_all(df, qcol)
    ds = []
    for exp, hits in zip(df["_exp"], all_hits):
        ranked = [h["id"] for h in hits[:args.k]]
        if any(e in ranked for e in exp):          # hanya yang retrieval-nya benar
            ds.append(hits[0]["distance"])
    pos = np.array(ds)
    print(f"Positif (eval_retrieval, benar di top-{args.k}): {len(pos)} dari {len(df)} pertanyaan")
else:
    raise SystemExit("eval_retrieval tidak ditemukan; tidak ada data positif untuk dikalibrasi.")


def load_negative(stem):
    f = find_eval_file(stem, EVAL_DIR)
    if not f:
        print(f"[info] {stem} tidak ditemukan, dilewati.")
        return np.array([])
    d = read_eval_file(f)
    q, _, _ = pick_columns(d, valid_ids, need_expected=False)
    arr = np.array([h[0]["distance"] for h in search_all(d, q)])
    print(f"Negatif ({stem}): {len(arr)} pertanyaan (kolom pertanyaan='{q}')")
    return arr


ooc = load_negative("eval_out_of_context")
una = load_negative("eval_unanswerable")


def pct(a):
    return "-" if len(a) == 0 else "  ".join(f"p{q}={np.percentile(a, q):.3f}" for q in (0, 25, 50, 75, 100))


print("\n== Sebaran jarak top-1 (kecil = mirip) ==")
print(f"positif        : {pct(pos)}")
print(f"out_of_context : {pct(ooc)}")
print(f"unanswerable   : {pct(una)}")

# histogram teks
allv = np.concatenate([a for a in (pos, ooc, una) if len(a)])
bins = np.linspace(allv.min(), allv.max() + 1e-9, 11)
print("\nHistogram (10 bin):")
print(f"{'rentang':<14}{'positif':>8}{'OOC':>6}{'unans':>7}")
for lo, hi in zip(bins[:-1], bins[1:]):
    c = [int(((a >= lo) & (a < hi)).sum()) if len(a) else 0 for a in (pos, ooc, una)]
    print(f"{lo:.3f}-{hi:.3f}  {c[0]:>6}{c[1]:>6}{c[2]:>7}   {'#' * c[0]}|{'o' * c[1]}|{'u' * c[2]}")

# ---- cari ambang ---------------------------------------------------------
u = np.unique(allv)
cands = np.concatenate([[u[0] - 1e-3], (u[:-1] + u[1:]) / 2, [u[-1] + 1e-3]])


def rates(t):
    return {"accept_pos": float((pos <= t).mean()),
            "reject_ooc": float((ooc > t).mean()) if len(ooc) else None,
            "reject_unans": float((una > t).mean()) if len(una) else None}


def best(keys):
    scored = []
    for t in cands:
        r = rates(t)
        vals = [r[k] for k in keys if r[k] is not None]
        scored.append((np.mean(vals), t))
    top = max(s for s, _ in scored)
    ties = [t for s, t in scored if abs(s - top) < 1e-9]
    return float(np.median(ties)), float(top)


if not len(ooc) and not len(una):
    raise SystemExit("Tidak ada data negatif (eval_out_of_context / eval_unanswerable); kalibrasi tidak mungkin.")
main_keys = ["accept_pos", "reject_ooc"] if len(ooc) else ["accept_pos", "reject_unans"]
if not len(ooc):
    print("[peringatan] eval_out_of_context tidak ada; ambang UTAMA dihitung dari unanswerable saja.")
t_main, s_main = best(main_keys)
t_strict, s_strict = best(["accept_pos", "reject_ooc", "reject_unans"])

print("\n== Hasil kalibrasi ==")
for name, t, s in (("UTAMA (positif vs " + ("out_of_context" if len(ooc) else "unanswerable") + ")", t_main, s_main),
                   ("KETAT (+ unanswerable)", t_strict, s_strict)):
    r = rates(t)
    f = lambda x: "-" if x is None else f"{x:.0%}"
    print(f"{name}: ambang={t:.3f} | skor={s:.3f} | dijawab(positif)={f(r['accept_pos'])} | "
          f"ditolak(OOC)={f(r['reject_ooc'])} | ditolak(unanswerable)={f(r['reject_unans'])}")

if min(len(pos), len(ooc) or 999) < 15:
    print("\n[catatan] Jumlah pertanyaan sedikit; anggap ambang ini indikatif, bukan pasti.")
if s_main < 0.85:
    print("[peringatan] Sebaran positif dan negatif banyak tumpang tindih; gerbang jarak saja belum "
          "cukup. Andalkan juga intent classifier dan aturan di prompt.")
if len(una) and len(ooc) and rates(t_main)["reject_unans"] < 0.5:
    print("[catatan] Pertanyaan 'unanswerable' memang sulit dipisah lewat jarak (terlihat relevan). "
          "Tangani lewat aturan prompt: 'jawab hanya dari konteks, jika tidak ada katakan tidak tahu'.")

THRESHOLD_PATH.write_text(json.dumps({"k": args.k, "threshold_main": round(t_main, 4),
                                      "threshold_strict": round(t_strict, 4),
                                      "n_pos": len(pos), "n_ooc": len(ooc), "n_unans": len(una)}, indent=2),
                          encoding="utf-8")
print(f"\nSaran: isi .env dengan  RETRIEVAL_MAX_DISTANCE={t_main:.3f}   (tersimpan di {THRESHOLD_PATH})")