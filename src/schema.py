"""Definisi kolom tiap file KB (dipakai validasi dan pembuat dokumen)."""

SCHEMAS = {
    "produk": {
        "id_col": "product_id",
        "id_prefix": "prd-",
        "columns": ["product_id", "nama", "kategori", "kategori_id", "deskripsi", "bahan",
                    "kegunaan", "harga", "catatan_harga", "nama_en", "deskripsi_en",
                    "daerah_asal", "berat", "source"],
        # kolom yang TIDAK boleh kosong
        "nonempty": ["product_id", "nama", "kategori", "kategori_id", "deskripsi", "bahan",
                     "kegunaan", "harga", "nama_en", "deskripsi_en", "daerah_asal", "berat"],
    },
    "faq": {
        "id_col": "faq_id",
        "id_prefix": "faq-",
        "columns": ["faq_id", "topik", "pertanyaan", "jawaban", "pertanyaan_en",
                    "jawaban_en", "source"],
        "nonempty": ["faq_id", "topik", "pertanyaan", "jawaban", "pertanyaan_en", "jawaban_en"],
    },
    "lokasi": {
        "id_col": "store_id",
        "id_prefix": "store-",
        "columns": ["store_id", "nama_toko", "alamat", "jam_buka", "jam_buka_en",
                    "patokan_arah", "patokan_arah_en", "link_maps", "no_wa_admin",
                    "link_wa_admin", "catatan_kontak", "source"],
        "nonempty": ["store_id", "nama_toko", "alamat", "jam_buka", "jam_buka_en",
                     "patokan_arah", "patokan_arah_en", "link_maps", "no_wa_admin",
                     "link_wa_admin"],
    },
}