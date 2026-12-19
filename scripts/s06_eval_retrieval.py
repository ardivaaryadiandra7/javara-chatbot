"""TUGAS 6: Evaluasi retrieval (langkah 7, bagian 2).

Tujuan: mengukur apakah dokumen yang benar muncul di peringkat atas.
Metrik:
  hit@1, hit@3, hit@k : dokumen yang diharapkan ada di top-1 / top-3 / top-k
  MRR                 : rata-rata 1/peringkat dokumen benar pertama (maks 10 teratas)
Hasil: reports/retrieval_eval.csv, reports/retrieval_summary.json

Jalankan:  python -m scripts.s06_eval_retrieval [--k 4] [--file path] [--query-col X --expected-col Y]
"""
import argparse
import json

import pandas as pd

from src.config import DOCS_PATH, EVAL_DIR, REPORT_DIR, RETRIEVAL_TOP_K
from src.utils.eval_loader import find_eval_file, parse_ids, pick_columns, read_eval_file
from src.retrieval.query_embed import embed_queries_cached
from src.retrieval.retriever import Retriever

ap = argparse.ArgumentParser()
ap.add_argument("--file")
ap.add_argument("--k", type=int, default=RETRIEVAL_TOP_K)
ap.add_argument("--query-col")
ap.add_argument("--expected-col")
args = ap.parse_args()

"""Ambil dokumen + tipe dokumen dari KB"""
docs = [json.loads(l) for l in DOCS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
id_type = {d["id"]: d["type"] for d in docs}

path = args.file or find_eval_file("eval_retrieval", EVAL_DIR)
if not path:
    raise SystemExit(f"eval_retrieval.csv/.json tidak ditemukan di {EVAL_DIR}")
df = read_eval_file(path)
qcol, ecol, lcol = pick_columns(df, set(id_type), args.query_col, args.expected_col)
print(f"File: {path} | {len(df)} baris | kolom pertanyaan='{qcol}', kolom id harapan='{ecol}', bahasa='{lcol}'")

"""Parse kolom id harapan menjadi list, buang baris tanpa id harapan"""
df["_exp"] = df[ecol].map(parse_ids)
unknown = sorted({i for ids in df["_exp"] for i in ids if i not in id_type})
if unknown:
    print(f"[peringatan] {len(unknown)} id harapan tidak ada di KB (file eval mungkin usang): {unknown[:8]}")
empty = df["_exp"].map(len) == 0
if empty.any():
    print(f"[peringatan] {int(empty.sum())} baris tanpa id harapan dilewati.")
df = df[~empty].reset_index(drop=True)


"""Embed pertanyaan, panggil retriever, hitung metrik"""
rt = Retriever(top_k=max(10, args.k))
vecs = embed_queries_cached(rt.embedder, df[qcol].tolist())

rows = []
for i, r in df.iterrows():
    hits = rt.search_vector(vecs[i], top_k=max(10, args.k))
    ranked = [h["id"] for h in hits]
    ranks = [ranked.index(e) + 1 for e in r["_exp"] if e in ranked]
    first = min(ranks) if ranks else None
    rows.append({"query": r[qcol], "lang": r[lcol] if lcol else "", "expected": ";".join(r["_exp"]),
                 "exp_type": id_type.get(r["_exp"][0], "?"), "first_rank": first,
                 "top1_id": ranked[0], "top1_distance": round(hits[0]["distance"], 4),
                 "top3": ";".join(ranked[:3])})
res = pd.DataFrame(rows)
res["hit1"] = res["first_rank"].eq(1)
res["hit3"] = res["first_rank"].le(3).fillna(False)
res["hitk"] = res["first_rank"].le(args.k).fillna(False)
res["rr"] = res["first_rank"].map(lambda x: 1 / x if pd.notna(x) else 0.0)

"""Ringkasan metrik"""
def summarize(g):
    return pd.Series({"n": len(g), "hit@1": g.hit1.mean(), "hit@3": g.hit3.mean(),
                      f"hit@{args.k}": g.hitk.mean(), "MRR": g.rr.mean()})

overall = summarize(res)
print("\n== Ringkasan ==")
print(overall.round(3).to_string())

def summarize_by(col):
    return pd.DataFrame({key: summarize(g) for key, g in res.groupby(col)}).T

print("\n== Per tipe dokumen yang diharapkan ==")
print(summarize_by("exp_type").round(3).to_string())
if lcol:
    print("\n== Per bahasa ==")
    print(summarize_by("lang").round(3).to_string())

"""Fail: pertanyaan yang dokumen harapannya tidak masuk top-k"""
fail = res[~res.hitk]
print(f"\n== Gagal masuk top-{args.k}: {len(fail)} pertanyaan ==")
for r in fail.head(15).itertuples():
    print(f"  - {r.query!r}\n      harapan={r.expected} | top3={r.top3}")

res.drop(columns=["rr"]).to_csv(REPORT_DIR / "retrieval_eval.csv", index=False)
(REPORT_DIR / "retrieval_summary.json").write_text(
    json.dumps({"file": str(path), "k": args.k, **{k: round(float(v), 4) for k, v in overall.items()}}, indent=2),
    encoding="utf-8")
print(f"\nTersimpan di {REPORT_DIR}")