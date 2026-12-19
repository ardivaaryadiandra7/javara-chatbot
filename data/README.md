# Paket Handoff Data untuk AI Engineer (Versi 2)

Folder ini berisi seluruh kebutuhan data yang diminta di `Draft Kebutuhan Data` untuk pembangunan classifier intent dan chatbot RAG UMKM Javara (Tim A26-CS108, branch `azmi`).

## Daftar File

### A. Dataset Intent (Prioritas 1)
- `intent_dataset_v2.csv`: 500 baris pesan pelanggan (`id`, `text`, `intent`, `lang`, `source`, `split`).
  - 5 label intent: `tanya_produk`, `tanya_lokasi`, `minta_admin_wa`, `keluhan`, `lainnya` (masing-masing 100 baris).
  - Bahasa: 375 Indonesia (75%), 125 Inggris (25%).
  - Split stratified 70/15/15: `train` 350, `val` 75, `test` 75 (0 duplikat, 0 leakage antar split, 0 PII).
  - Seluruh 5 kasus batas yang disepakati di dokumen sudah mengikuti label persis (`Cara refund gimana?` -> `keluhan`, `Lokasi toko susah ditemukan, bagaimana arahnya?` -> `tanya_lokasi`, `Toko kalian tutup padahal jam buka` -> `keluhan`, `Chat admin dong` -> `minta_admin_wa`, `Pesanan saya sudah sampai belum?` -> `keluhan`).

### B. Knowledge Base RAG (Prioritas 1)
- `kb_produk.json` dan `kb_produk.csv`: 40 produk yang disamakan dengan katalog website di branch `azmi` (`product_id`, `nama`, `kategori`, `kategori_id`, `deskripsi`, `bahan`, `kegunaan`, `harga`, `catatan_harga`, `nama_en`, `deskripsi_en`, `daerah_asal`, `berat`, `source`). Tidak menyertakan kolom stok.
- `kb_faq.json` dan `kb_faq.csv`: 12 pertanyaan umum (ID dan EN) seputar pemesanan, pickup/delivery, voucher, kontak admin, konfirmasi email, dan eskalasi keluhan.
- `kb_lokasi.json` dan `kb_lokasi.csv`: detail Javara Culture Kemang (alamat, jam buka, patokan arah, link Google Maps, kontak WhatsApp contoh).

### C. Set Evaluasi (Prioritas 2)
- `eval_retrieval.csv` dan `eval_retrieval.json`: 30 pertanyaan lengkap dengan `expected_type` dan `expected_ids`.
- `eval_out_of_context.csv` dan `eval_out_of_context.json`: 15 pertanyaan di luar konteks (politik, resep umum, coding, prompt injection, cuaca, dll.).
- `eval_unanswerable.csv` dan `eval_unanswerable.json`: 10 pertanyaan yang terlihat relevan dengan Javara tetapi datanya tidak ada di KB.
- `eval_set_all.json`: gabungan seluruh 55 pertanyaan evaluasi dalam satu file JSON.

### D. EDA dan Reproduksi
- `EDA_INTENT_AND_KB.md`: laporan EDA (distribusi kelas, split, bahasa, panjang teks, topik keluhan, cek anti-leakage, dan baseline sanity check).
- `../scripts/build_ai_handoff.py`: skrip Python untuk membangun ulang dan memvalidasi seluruh file di atas.

## Sumber Data dan Lisensi (Main Quest #4)
- Seluruh 500 pesan di `intent_dataset_v2.csv` adalah data primer buatan tim A26-CS108 (`buatan_tim`, `parafrase_llm`, dan turunan `faq_javara`) khusus untuk proyek Capstone Asah 2026. Tidak menggunakan ulasan e-commerce pihak ketiga agar bebas noise domain dan bebas kendala lisensi.
- Informasi lokasi flagship store dan sebagian produk inti merujuk pada informasi publik `javara.co.id`; katalog tambahan, harga simulasi, dan data uji lainnya adalah data simulasi tim A26-CS108.
- Seluruh file di folder ini tidak mengandung data pribadi asli (PII) dan ditujukan hanya untuk keperluan akademik Capstone Asah 2026.

## Jawaban atas Bagian 5 (Yang Dibutuhkan dari DS)
1. **Data teks pelanggan yang sudah dimiliki:** 500 pesan intent berlabel 5 kelas (`intent_dataset_v2.csv`), 240 log aktivitas simulasi (termasuk 66 pencarian dan 16 pertanyaan chatbot di `data-science/data/clean/`), serta 55 pertanyaan set evaluasi.
2. **Rencana perolehan data intent:** Menggunakan data primer buatan tim + parafrase bergaya percakapan santai/slang WA dan medsos (campur formal dan 25% bahasa Inggris) tanpa data sekunder ulasan e-commerce supaya gaya bahasanya sesuai chatbot toko dan bersih dari noise.
3. **Hasil EDA:** Tersedia lengkap di `EDA_INTENT_AND_KB.md` (distribusi kelas seimbang 100/intent, split stratified 70/15/15, 25% EN, statistik panjang kata/karakter per kelas, cakupan 8 topik keluhan, dan verifikasi nol leakage).
