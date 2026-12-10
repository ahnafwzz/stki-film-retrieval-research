# CineMatch: RAG untuk Identifikasi Film dari Deskripsi Alur Cerita (Research Repository)

Repositori ini berisi tahapan riset komputasi dan eksperimen untuk **CineMatch**, sebuah purwarupa sistem **Retrieval-Augmented Generation (RAG)** yang mengidentifikasi judul film berdasarkan deskripsi alur cerita atau potongan ingatan adegan dalam bahasa alami (*tip-of-the-tongue*).

Proyek ini merupakan pemenuhan Tugas Akhir Mata Kuliah STKI. Komponen **Retrieval** memakai penelusuran leksikal berbasis **Vector Space Model (VSM)** dengan pembobotan **TF-IDF** dan **Cosine Similarity** pada sinopsis film. Komponen **Augmentation dan Generation** menyusun jawaban ekstraktif yang terikat pada katalog (kalimat bukti dari sinopsis beserta sumbernya) dan menolak menjawab bila skor kecocokan terlalu rendah. Pembangkitan jawaban dengan LLM bersifat opsional (diuji dengan Ollama `qwen2.5:1.5b`), mengikuti materi praktikum RAG.

> Repositori ini khusus untuk eksperimen dan dokumentasi riset. Kode aplikasi web (Streamlit) berada pada repositori terpisah, `cinematch-streamlit-app`.

## Status Pengerjaan

| Tahap | Kegiatan | Status |
|-------|----------|--------|
| 1 | Inisiasi proyek, dataset, dan EDA | ✅ Selesai |
| 2 | Modul `preprocess.py` (S1 sampai S4) | ✅ Selesai |
| 3 | 30 film target dan 30 kueri uji | ✅ Selesai |
| 4 | TF-IDF, cosine similarity, dan ranking | ✅ Selesai |
| 5 | Evaluasi Retrieval S1 sampai S4 (Hit@1/3/5/10 dan MRR) | ✅ Selesai |
| 6 | Augmentation, jawaban, dan gerbang penolakan (`src/rag.py`) | ✅ Selesai |
| 7 | Evaluasi RAG (kueri luar katalog, penolakan) dan analisis kegagalan | ⏳ Belum |
| 8 | Aplikasi Streamlit (repo produk), ekspor model, dan laporan akhir | ⏳ Belum |

Rincian per tahap ada di [weekly_log.md](weekly_log.md).

## Tujuan Eksperimen

CineMatch menjawab masalah *tip-of-the-tongue* pada pencarian film: pengguna mengingat alur cerita secara samar dengan kata-katanya sendiri tetapi lupa judul, sehingga pencarian berbasis judul atau nama aktor gagal. Sistem ini mencocokkan deskripsi bebas tersebut dengan sinopsis film, dan penelitian ini menguji tahap *preprocessing* mana yang paling menjaga keberhasilan pencarian ketika kueri ditulis secara fokus maupun santai/berisik.

1. Membandingkan empat skenario *text preprocessing* (S1: teks mentah dengan tokenisasi dasar `\b\w+\b` dan huruf besar/kecil dibedakan, sampai S4: stemming penuh) terhadap keberhasilan pencarian.
2. Mengevaluasi sistem dengan **Hit Rate@5** dan **Mean Reciprocal Rank (MRR)** pada 30 kueri uji (15 kueri fokus dan 15 kueri berisik).
3. Menganalisis batasan model leksikal, khususnya frekuensi kegagalan akibat *vocabulary mismatch*.
4. Menguji alur RAG (jawaban ekstraktif beserta sumber dan aturan penolakan) pada kueri di dalam maupun di luar katalog.

## Hasil Ringkas (Tahap 5: Evaluasi Retrieval)

30 kueri uji (15 fokus, 15 berisik) pada 500 film:

| Skenario | Hit Rate@5 | Hit Rate@1 | MRR |
|----------|------------|------------|-----|
| S1 (teks mentah) | 0,6000 | 0,4667 | 0,5266 |
| S2 (+ pembersihan) | 0,7000 | 0,5667 | 0,6296 |
| S3 (+ stopword removal) | 0,7667 | 0,6333 | 0,7017 |
| S4 (+ stemming) | 0,7667 | 0,6000 | 0,6733 |

- Perbandingan utama S1 vs S4 signifikan (Wilcoxon p = 0,0038; p Holm = 0,0152). S3 vs S4 tidak berbeda signifikan, jadi stemming tidak memberi tambahan yang berarti.
- Pada S3, Hit@5 dan Hit@10 sama (0,7667), sehingga k = 5 dipakai sebagai jumlah sinopsis konteks pada tahap augmentasi.
- Kriteria keberhasilan proposal terpenuhi: Hit Rate@5 S4 = 0,7667 (target minimal 0,70).
- Rincian ada di [weekly_log.md](weekly_log.md) dan `notebooks/04_evaluasi.ipynb`.

## Pipeline RAG (Tahap 6)

Kueri masuk ke mesin retrieval S3 (Top-5), lalu melewati gerbang 3 zona berdasarkan skor Top-1:

| Skor Top-1 | Perlakuan |
|------------|-----------|
| < 0,13 | Ditolak otomatis |
| 0,13 sampai < 0,20 | LLM memilih dari 3 kandidat, lalu diverifikasi 1-lawan-1 |
| >= 0,20 | LLM memilih dari 3 kandidat, diterima tanpa verifikasi |

- Tiga mode jawaban: `extractive` (tanpa LLM, kalimat bukti dari sinopsis), `rag` (Ollama `qwen2.5:1.5b`), dan `llm_only` (pembanding tanpa retrieval).
- Ambang ditentukan dari 12 kueri latihan terpisah (`dataset/queries_latihan.csv`), bukan dari kueri uji, lalu dikunci.
- Kalibrasi pada kueri latihan: 4 dari 6 kueri dalam katalog dijawab tepat dan 6 dari 6 kueri luar katalog ditolak. Waktu respons mode `rag` sekitar 12 detik per kueri, sehingga target 2 detik hanya berlaku untuk jalur tanpa LLM.
- Evaluasi pada kueri uji dan kueri luar katalog dilakukan di Tahap 7.

## Keterbatasan

- Subset 500 baris pertama bukan sampel acak, dan hanya ada 30 kueri uji, sehingga hasil tidak digeneralisasi ke seluruh dataset TMDB.
- Draf kueri uji dibantu AI, sehingga bisa lebih dekat ke gaya sinopsis daripada ingatan manusia.
- Perbandingan kueri fokus vs berisik hanya deskriptif: panjang kueri ikut berbeda, sehingga efek *noise* dan panjang tidak dapat dipisahkan.
- Skenario terbaik dipilih dari kueri yang sama dengan evaluasi, sehingga angkanya cenderung sedikit optimistis.
- Ambang penolakan (0,13 dan 0,20) berasal dari hanya 12 kueri latihan, dan LLM lokal yang dipakai berukuran kecil (`qwen2.5:1.5b`).

## Dataset

- **Sumber:** *TMDB 5000 Movie Dataset* di Kaggle (data asli berasal dari The Movie Database). Periksa ketentuan lisensi pada halaman dataset.
- **Subset:** 500 baris pertama sesuai urutan asli file (bukan sampel acak), dengan dua kolom: `title` dan `overview`.
- **File:** `dataset/movies_clean.csv`.

## Struktur Repositori

Tanda ✅ berarti sudah ada, ⏳ berarti direncanakan pada tahap berikutnya.

```text
stki-film-retrieval-research/
├── dataset/
│   ├── movies_clean.csv          ✅ 500 sinopsis film (subset TMDB)
│   ├── queries.csv               ✅ 30 kueri uji dan film targetnya
│   ├── queries_latihan.csv       ✅ 12 kueri latihan untuk menentukan ambang penolakan
│   └── queries_luar_katalog.csv  ⏳ Kueri di luar katalog, dikunci sebelum dijalankan (Tahap 7)
├── notebooks/
│   ├── 01_eda.ipynb              ✅ Exploratory Data Analysis
│   ├── 02_preprocessing.ipynb    ✅ Uji tahapan preprocessing
│   ├── 03_tfidf_cosine.ipynb     ✅ TF-IDF dan cosine similarity
│   ├── 04_evaluasi.ipynb         ✅ Hit Rate@5, MRR, dan evaluasi S1-S4
│   └── 05_rag_pipeline.ipynb     ✅ Pipeline RAG, gerbang penolakan, dan kalibrasi
├── src/
│   ├── preprocess.py             ✅ Fungsi pembersihan teks
│   ├── search.py                 ✅ Mesin pencarian TF-IDF & Cosine Similarity
│   └── rag.py                    ✅ Augmentation, jawaban, dan gerbang penolakan
├── models/
│   ├── tfidf_vectorizer.pkl      ⏳ Vectorizer skenario terbaik (Tahap 8)
│   └── tfidf_matrix.pkl          ⏳ Matriks dokumen skenario terbaik (Tahap 8)
├── results/
│   ├── fig_distribusi_panjang_sinopsis.png  ✅ Hasil EDA
│   ├── fig_perbandingan_skenario.png        ✅ Grafik Hit Rate@5 dan MRR S1-S4
│   ├── peringkat_mentah.csv                 ✅ Peringkat mentah 30 kueri x 4 skenario
│   ├── hasil_skenario.csv                   ✅ Ringkasan metrik S1 sampai S4
│   ├── hit_at_k.csv                         ✅ Hit@1/3/5/10 per skenario
│   ├── kalibrasi_rag_dev.csv                ✅ Kalibrasi RAG pada 12 kueri latihan
│   ├── uji_signifikansi.csv                 ✅ Wilcoxon (RR, koreksi Holm) & McNemar (Hit@5)
│   └── analisis_kegagalan.csv               ⏳ Penyebab kueri gagal (Tahap 7)
├── weekly_log.md                 ✅ Catatan progres per tahap
├── requirements.txt              ✅ Dependensi
├── .gitignore                    ✅
└── README.md                     ✅
```

## Cara Menjalankan

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Mode `rag` dan `llm_only` bersifat opsional dan memerlukan Ollama aktif dengan model `qwen2.5:1.5b` (`ollama pull qwen2.5:1.5b`). Tanpa Ollama, sel terkait di notebook 05 dilewati dan mode `extractive` tetap berjalan.

Buka notebook dari folder `notebooks/`. Notebook membaca data lewat path relatif `../dataset/movies_clean.csv`, jadi folder kerjanya harus `notebooks/`.

## Landasan Riset

1. **Holle dkk. (2026)**: membandingkan TF-IDF, Word2Vec, dan FastText dengan cosine similarity pada sinopsis film TMDb. TF-IDF memberi hasil terbaik dan tercepat. Dipakai sebagai pembenaran baseline dan acuan konfigurasi.
2. **Febrian & Permana (2026)**: sistem rekomendasi film berbasis konten (TF-IDF + cosine) pada sinopsis, dengan catatan kegagalan pada kata kunci ambigu. Dipakai sebagai contoh penerapan dan bahan analisis kegagalan.
3. **Alfian dkk. (2026)**: deteksi kemiripan judul pendek dengan TF-IDF + cosine, termasuk uji ablasi dengan dan tanpa stemming. Dipakai sebagai acuan rancangan perbandingan skenario preprocessing.
4. **Materi praktikum RAG (P10-P11)** dari dosen pengampu: acuan rancangan alur RAG, jawaban ekstraktif dengan sumber, dan perilaku menolak menjawab. Kode tidak disalin, hanya dipakai sebagai acuan desain.

Daftar pustaka lengkap ditulis pada laporan akhir (Tahap 8).
