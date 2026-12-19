# Javara RAG & Intent Chatbot

Chatbot layanan informasi produk dan lokasi toko Javara berbasis Retrieval-Augmented Generation (RAG) dan klasifikasi *intent*.

> **Catatan:** Repository ini sudah menyertakan model terlatih (`models/`), artefak pendukung (`artifacts/`), dan database vektor (`chroma_db/`), sehingga aplikasi dapat langsung dijalankan tanpa perlu menjalankan ulang script preprocessing maupun training (`s01`–`s07`).

---

## 1. Persiapan Environment & Instalasi Library

1. **Clone repository** dan masuk ke folder proyek:
   ```bash
   git clone <URL_REPO_GITHUB>
   cd rag_chatbot
   ```

2. **Buat virtual environment (`venv`):**
   * **Windows:**
     ```powershell
     python -m venv .venv
     ```
   * **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     ```

3. **Aktifkan virtual environment (`venv`):**
   * **Windows (PowerShell):**
     ```powershell
     .venv\Scripts\Activate.ps1
     ```
     *(Jika muncul error `running scripts is disabled on this system`, jalankan perintah berikut terlebih dahulu, lalu ulangi aktivasi di atas:)*
     ```powershell
     Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
     ```
   * **Windows (Command Prompt / CMD):**
     ```cmd
     .venv\Scripts\activate.bat
     ```
     
   * **macOS / Linux:**
     ```bash
     source .venv/bin/activate
     ```

    * **Powershell:**
    ```cmd
    .venv\Scripts\Activate.ps1
    ```
   *(Pastikan muncul tanda `(.venv)` di awal baris terminal sebelum melanjutkan ke langkah berikutnya).*

4. **Install semua library dari `requirements.txt`:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

5. **Konfigurasi Environment Variables (`.env`):**
   Salin file `.env.example` menjadi `.env`, lalu isi `GEMINI_API_KEY` Anda:
   ```bash
   cp .env.example .env
   ```
   *(Jika belum memiliki API key, chatbot tetap bisa diuji secara lokal menggunakan mode `--no-llm`).*

---

## 2. Menjalankan Chatbot via Terminal (CLI)

Gunakan script `scripts/s08_chat_cli.py` untuk berinteraksi langsung melalui terminal:

* **Mode interaktif normal (RAG + Intent + Gemini):**
  ```bash
  python scripts/s08_chat_cli.py
  ```

* **Mode pengujian tanpa Gemini API (menggunakan fallback rule-based):**
  ```bash
  python scripts/s08_chat_cli.py --no-llm
  ```

* **Menanyakan satu pertanyaan langsung dengan detail debug (`--verbose`):**
  ```bash
  python scripts/s08_chat_cli.py -v -q "Apa saja produk Javara?"
  ```

* **Opsi argumen lainnya:**
  * `--lang id` atau `--lang en` : Paksa bahasa respons.
  * `--no-intent` : Nonaktifkan *intent classifier* (hanya menggunakan jalur RAG).

---

## 3. Menjalankan Server API (FastAPI)

Untuk menghubungkan chatbot ke frontend atau aplikasi lain, jalankan server Uvicorn dari folder utama proyek (`rag_chatbot/`):

```bash
uvicorn api.api:app --reload --port 8000
```

Setelah server berjalan:
* **Base URL API:** `http://127.0.0.1:8000`
* **Dokumentasi Interaktif (Swagger UI):** `http://127.0.0.1:8000/docs` — dapat digunakan untuk mengecek skema `ChatRequest`/`ChatResponse` dan menguji endpoint `GET /health` serta `POST /chat` langsung dari browser.
*(Catatan : Supaya model bisa menyesuaikan bahasa, gunakan "lang" : "all" pada endpoint /chat).*
---

## 4. Struktur Folder Utama

* `api/` — Endpoint FastAPI untuk integrasi frontend.
* `artifacts/` — Weight dan komponen pendukung embedding/vectorizer.
* `chroma_db/` — Database vektor ChromaDB yang sudah terindeks.
* `data/` — Data knowledge base dan evaluasi.
* `models/` — Model *intent classifier* terlatih (`.joblib`).
* `reports/` — Laporan dari setiap pengujian.
* `scripts/s08_chat_cli.py` — Antarmuka pengujian chatbot berbasis terminal.
* `src/` — Modul inti RAG, *intent router*, dan generator jawaban.
* `requirements.txt` — Daftar library Python beserta versinya.
