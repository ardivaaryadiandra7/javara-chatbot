# EDA Dataset Intent v2, Knowledge Base RAG, dan Set Evaluasi

Tanggal pembuatan: 4 Desember 2026  
Tim: A26-CS108 (UMKM Javara) - Divisi Data Science untuk AI Engineer

## 1. Ringkasan Dataset Intent (`intent_dataset_v2.csv`)

- Total baris: **500** pesan (tepat 100 baris per intent x 5 intent).
- Komposisi bahasa: Indonesia **375** (75.0%), Inggris **125** (25.0%) - masuk target 20-30%.
- Komposisi split stratified (70/15/15): `train` **350**, `val` **75**, `test` **75**.
- Sumber data utama (tanpa data sekunder ulasan e-commerce): `buatan_tim` = 414, `parafrase_llm` = 75, `faq_javara` = 11.
- Gaya bahasa: mayoritas santai dan slang ala chat WA/medsos (singkatan, typo ringan, ekspresi emosional) dicampur sebagian kalimat formal agar model tahan pada variasi input nyata.
- Privasi & kebersihan: nol PII (nama pribadi, nomor HP asli, alamat pribadi), nol em dash.

### Distribusi Kelas per Split dan Bahasa

| Intent | Total | Train | Val | Test | ID | EN | Rata-rata Kata | Median Kata | Min-Maks Kata | Rata-rata Karakter |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tanya_produk` | 100 | 70 | 15 | 15 | 75 | 25 | 9.39 | 9.0 | 6-13 | 53.0 |
| `tanya_lokasi` | 100 | 70 | 16 | 14 | 75 | 25 | 9.22 | 9.0 | 5-12 | 50.0 |
| `minta_admin_wa` | 100 | 71 | 14 | 15 | 75 | 25 | 7.72 | 7.5 | 3-13 | 42.9 |
| `keluhan` | 100 | 69 | 15 | 16 | 75 | 25 | 9.63 | 10.0 | 3-14 | 55.9 |
| `lainnya` | 100 | 70 | 15 | 15 | 75 | 25 | 8.16 | 8.0 | 4-13 | 48.0 |

### Cakupan 8 Topik pada Kelas `keluhan` (100 baris)

| Topik Keluhan | Jumlah Baris |
|---|---:|
| `kualitas_kedaluwarsa` | 13 |
| `layanan_toko` | 13 |
| `pengiriman` | 13 |
| `produk_rusak` | 13 |
| `produk_salah_kurang` | 12 |
| `refund` | 12 |
| `respons_admin` | 12 |
| `voucher_pembayaran` | 12 |

### Pemeriksaan Anti-Leakage & Sanity Check Baseline

- Duplikat persis (normalized): **0**.
- Kemiripan maksimum TF-IDF cosine (`val`/`test` vs `train`): **0.5048**.
- Kemiripan maksimum Jaccard token (`val`/`test` vs `train`): **0.5**.
- Pasangan lintas split dengan cosine >= 0.75: **0**.
- Sanity check 2 model cepat (hanya verifikasi keterpisahan data; training final & tuning dikerjakan AI Engineer):
  - `TF-IDF + LogisticRegression`: Val Acc **0.8533** (Macro-F1 **0.8515**), Test Acc **0.8** (Macro-F1 **0.801**).
  - `TF-IDF + LinearSVC`: Val Acc **0.8267** (Macro-F1 **0.8212**), Test Acc **0.7733** (Macro-F1 **0.771**).

## 2. Ringkasan Knowledge Base RAG

- **Produk (`kb_produk.json` & `.csv`)**: **40** produk sinkron dengan filter katalog website branch `azmi` (8 kategori), nol kolom stok, lengkap kolom `bahan`, `kegunaan`, `deskripsi` (2-3 kalimat natural), `nama_en`, `deskripsi_en`, `harga` (dengan catatan harga simulasi), dan `source`.
- Distribusi kategori KB Produk: Coffee & Tea (6), Healthy Snacks (6), Herbs & Spices (6), Natural Sweeteners (6), Noodles & Pasta (3), Oils & Condiments (2), Rice & Grains (6), Sauces & Sambal (5).
- **FAQ (`kb_faq.json` & `.csv`)**: **12** entri (ID + EN) mencakup pemesanan, metode pickup/delivery, voucher, kontak admin, konfirmasi email, penyimpanan, dan eskalasi keluhan.
- **Lokasi Toko (`kb_lokasi.json` & `.csv`)**: 1 flagship store (`Javara Culture Kemang`) lengkap alamat, jam buka, patokan arah, link Google Maps, dan catatan placeholder WhatsApp.

## 3. Ringkasan Set Evaluasi

- `eval_retrieval`: **30** pertanyaan (produk, FAQ, lokasi) lengkap `expected_type` & `expected_ids`.
- `eval_out_of_context`: **15** pertanyaan di luar topik termasuk 3 uji prompt injection (ID & EN).
- `eval_unanswerable`: **10** pertanyaan relevan Javara yang datanya memang tidak ada di KB (cek stok real-time, ongkir ekspedisi, resi, cabang lain, klaim medis, harga grosir B2B, lowongan, cicilan bank, tanggal kedaluwarsa batch fisik, ekspor).
