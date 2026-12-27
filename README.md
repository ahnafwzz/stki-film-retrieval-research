# CineMatch: RAG untuk Identifikasi Film dari Deskripsi Alur Cerita (Research Repository)

Repositori ini berisi tahapan riset komputasi dan eksperimen untuk **CineMatch**, sebuah purwarupa sistem **Retrieval-Augmented Generation (RAG)** yang mengidentifikasi judul film berdasarkan deskripsi alur cerita atau potongan ingatan adegan dalam bahasa alami (*tip-of-the-tongue*).

Proyek ini merupakan pemenuhan Tugas Akhir Mata Kuliah STKI. Komponen **Retrieval** memakai penelusuran leksikal berbasis **Vector Space Model (VSM)** dengan pembobotan **TF-IDF** dan **Cosine Similarity** pada sinopsis film. Komponen **Augmentation dan Generation** menyusun jawaban ekstraktif yang terikat pada katalog (kalimat bukti dari sinopsis beserta sumbernya) dan menolak menjawab bila skor kecocokan terlalu rendah. Pembangkitan jawaban dengan LLM bersifat opsional (diuji dengan Ollama `qwen2.5:1.5b`), mengikuti materi praktikum RAG.

> Repositori ini khusus untuk eksperimen dan dokumentasi riset. Produk aplikasi tugas akhir berada pada repositori produk terpisah: [telisik-ir](https://github.com/ahnafwzz/telisik-ir).

**Penulis:** Ahnaf Fawwaz Arjanta (A11.2024.15835), Teknik Informatika, Universitas Dian Nuswantoro.

## Status Pengerjaan

| Tahap | Kegiatan | Status |
|-------|----------|--------|
| 1 | Inisiasi proyek, dataset, dan EDA | ✅ Selesai |
| 2 | Modul `preprocess.py` (S1 sampai S4) | ✅ Selesai |
| 3 | 30 film target dan 30 kueri uji | ✅ Selesai |
| 4 | TF-IDF, cosine similarity, dan ranking | ✅ Selesai |
| 5 | Evaluasi Retrieval S1 sampai S4 (Hit@1/3/5/10 dan MRR) | ✅ Selesai |
| 6 | Augmentation, jawaban, dan gerbang penolakan (`src/rag.py`) | ✅ Selesai |
| 7 | Evaluasi RAG (30 kueri uji + 20 luar katalog), audit grounding, analisis kegagalan, eksplorasi dense/hybrid, simulasi manfaat pengguna, & seleksi fitur | ✅ Selesai |
| 8 | Ekspor model dan penyempurnaan berdasarkan catatan dosen | ✅ Selesai |
| 9 | Pengembangan pribadi aplikasi Streamlit (tampilan pencarian dan dukungan bahasa Indonesia) | ✅ Selesai |

Rincian per tahap ada di [weekly_log.md](weekly_log.md).

## Tujuan Eksperimen

CineMatch menjawab masalah *tip-of-the-tongue* pada pencarian film: pengguna mengingat alur cerita secara samar dengan kata-katanya sendiri tetapi lupa judul, sehingga pencarian berbasis judul atau nama aktor gagal. Sistem ini mencocokkan deskripsi bebas tersebut dengan sinopsis film, dan penelitian ini menguji tahap *preprocessing* mana yang paling menjaga keberhasilan pencarian ketika kueri ditulis secara fokus maupun santai/berisik.

1. Membandingkan empat skenario *text preprocessing* (S1: teks mentah dengan tokenisasi dasar `\b\w+\b` dan huruf besar/kecil dibedakan, sampai S4: stemming penuh) terhadap keberhasilan pencarian.
2. Mengevaluasi sistem dengan **Hit Rate@5** dan **Mean Reciprocal Rank (MRR)** pada 30 kueri uji (15 kueri fokus dan 15 kueri berisik).
3. Menganalisis batasan model leksikal, khususnya frekuensi kegagalan akibat *vocabulary mismatch*.
4. Menguji alur RAG (jawaban ekstraktif beserta sumber dan aturan penolakan) pada kueri di dalam maupun di luar katalog.
5. Mengukur manfaat dari sisi pengguna (proporsi target ditemukan pada percobaan pertama dan jumlah kandidat yang dibuka) serta menguji seleksi fitur pada TF-IDF.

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
- Hasil evaluasi pada 30 kueri uji dan 20 kueri luar katalog dirangkum pada bagian Tahap 7 di bawah. Satu perbaikan bug parser `_bersihkan()` di `src/rag.py` dilakukan sebelum eksekusi ulang penuh, tanpa mengubah ambang, *prompt*, maupun logika gerbang (SHA-256 `src/rag.py` final: `21de710d...2ac2`, rincian di [weekly_log.md](weekly_log.md)).

## Hasil Evaluasi RAG & Eksplorasi Dense/Hybrid (Tahap 7)

Evaluasi dilakukan pada **30 kueri uji dalam katalog** (`dataset/queries.csv`: 15 fokus, 15 berisik) dan **20 kueri luar katalog** (`dataset/queries_luar_katalog.csv`: 5 film nyata mudah, 5 film nyata sulit yang film saudaranya ada di katalog, 10 alur fiktif; terverifikasi 0 irisan judul katalog dan 0 salinan 3-gram) menggunakan `qwen2.5:1.5b` (`temperature=0.0`).

| Kondisi | Dalam Katalog Tepat (30) | Ditolak Keliru (30) | Salah Jawab (30) | Luar Katalog Ditolak Benar (20) | Latensi Median (50 kueri) |
|---------|--------------------------|---------------------|------------------|---------------------------------|---------------------------|
| `extractive` | 14/30 (46,7%) | 9/30 (30,0%) | 7/30 (23,3%) | 11/20 (55,0%) | 20,91 ms |
| `rag_gray` (utama) | 6/30 (20,0%) | 23/30 (76,7%) | 1/30 (3,3%) | 18/20 (90,0%) | 10,39 dtk |
| `llm_only` | 3/30 (10,0%) | 0/30 (0,0%) | 27/30 (90,0%) | 0/20 (0,0%) | 6,05 dtk |
| `rag_always` (ablasi) | 2/30 (6,7%) | 28/30 (93,3%) | 0/30 (0,0%) | 20/20 (100,0%) | 14,18 dtk |
| `rag_never` (ablasi) | 13/30 (43,3%) | 9/30 (30,0%) | 8/30 (26,7%) | 11/20 (55,0%) | 6,17 dtk |

- **Trade-off *over-refusal* vs penolakan luar katalog:** `rag_gray` menolak **18/20** kueri luar katalog (mudah 4/5, sulit 4/5, fiktif 10/10) dan mencapai presisi saat menjawab dalam katalog **6/7 (85,7%)**, tetapi menolak keliru **23/30** kueri dalam katalog. Secara mekanisme 9 kasus ditolak gerbang skor `0,13` dan 14 kasus ditolak verifikasi LLM, namun akar masalahnya: 8 berpangkal di retrieval (target di luar Top-3), 6 karena ambang `0,13` terlalu ketat (target peringkat 1 atau 2 dengan skor di bawah ambang), dan 9 karena kegagalan LLM. Dua kueri luar katalog (`OQ02`, `OQ08`) lolos zona tinggi `>= 0,20` tanpa verifikasi. Ablasi `rag_never` menaikkan ketepatan menjadi **13/30** dengan mengorbankan penolakan luar katalog (11/20), sedangkan `llm_only` gagal total pada luar katalog (0/20 ditolak; 0/10 cocok `film_asli`).
- **Audit Grounding (`rag_gray`, 9 jawaban diterima):** secara otomatis konsistensi `cited_rank` dan kutipan `evidence` ekstraktif sama-sama **9/9 (100%)**, tetapi audit manual penjelasan generatif (satu penilai) hanya meloloskan **2/9 (22,2%)** karena 6/9 mengalami *query-copying hallucination*, 1/9 distorsi terjemahan/terpotong, dan 7/9 tidak mematuhi bahasa Indonesia (6 Inggris, 1 Mandarin).
- **Analisis Kegagalan (`rag_gray`, 26 kasus gagal):** `(f) kegagalan_llm` **10/26 (38,5%)**, `(g) lainnya` **7/26 (26,9%)** [5 tertolak ambang `0,13` + 2 kebocoran luar katalog `>= 0,20`], `(a) vocabulary_mismatch` **6/26 (23,1%)**, `(e) target_luar_top3` **2/26 (7,7%)**, `(b) sinopsis_pendek_lt20` **1/26 (3,8%)**, sedangkan `(c)` dan `(d)` 0/26.
- **Latensi:** hanya `extractive` (median 20,91 ms; rata-rata 26,11 ms) yang memenuhi target < 2 detik; `rag_gray` sekitar 497× lebih lambat di CPU lokal.

### Eksperimen Eksploratif Retrieval-Only: TF-IDF vs Dense vs Hybrid

Perbandingan terpisah pada 30 kueri uji menggunakan *dense embedding* lokal `all-minilm` (via Ollama `/api/embed`, tanpa PyTorch). Bagian ini bersifat **eksploratif (*retrieval-only*)** dan tidak dihubungkan ke gerbang 3 zona `src/rag.py` karena ambang `0,13`/`0,20` khusus untuk skala skor TF-IDF.

| Metode | Hit@1 | Hit@3 | Hit@5 | MRR | Hit@5 Fokus / Berisik |
|--------|-------|-------|-------|-----|-----------------------|
| TF-IDF (S3) | 19/30 (0,6333) | 22/30 (0,7333) | 23/30 (0,7667) | 0,7017 | 10/15 & 13/15 |
| Dense (`all-minilm`) | 20/30 (0,6667) | 22/30 (0,7333) | 22/30 (0,7333) | 0,7117 | 10/15 & 12/15 |
| Hybrid RRF (`k=60`) | 19/30 (0,6333) | **25/30 (0,8333)** | **28/30 (0,9333)** | 0,7426 | 13/15 & 15/15 |
| Hybrid Linear (`0,5/0,5`) | **21/30 (0,7000)** | 24/30 (0,8000) | 26/30 (0,8667) | **0,7710** | 11/15 & 15/15 |

Pada Hit@5, Hybrid RRF menaikkan 5 kueri dibanding TF-IDF dan tidak menurunkan satu pun, tetapi McNemar exact memberi p = 0,0625 sehingga belum signifikan pada N = 30 (Hybrid Linear: 3 naik, 0 turun, p = 0,25; Dense: 4 naik, 5 turun, p = 1,0).

Rincian lengkap ada di [weekly_log.md](weekly_log.md) dan `notebooks/06_evaluasi_rag.ipynb`.

## Analisis Lanjutan: Manfaat Pengguna dan Seleksi Fitur (Tahap 7)

Dikerjakan di `notebooks/07_analisis_lanjutan.ipynb` tanpa mengubah `src/` dan tanpa Ollama.

**Simulasi manfaat pengguna (30 kueri uji).** Pengguna diasumsikan membaca daftar dari atas dan berhenti saat menemukan judul target, paling banyak sampai kandidat ke-5. Angka dalam kurung siku adalah interval Wilson 95%.

| Metode | Percobaan pertama | Dalam Top-5 | Target di posisi 2-5 | Tidak ditemukan | Kandidat dibuka (jika ditemukan) |
|--------|-------------------|-------------|----------------------|-----------------|----------------------------------|
| TF-IDF (S3) | 19/30 (63,3%) [46-78%] | 23/30 (76,7%) [59-88%] | 4 | 7 | 1,26 |
| Dense (`all-minilm`) | 20/30 (66,7%) [49-81%] | 22/30 (73,3%) [56-86%] | 2 | 8 | 1,14 |
| Hybrid RRF (`k=60`) | 19/30 (63,3%) [46-78%] | 28/30 (93,3%) [79-98%] | 9 | 2 | 1,71 |
| Hybrid Linear (`0,5/0,5`) | 21/30 (70,0%) [52-83%] | 26/30 (86,7%) [70-95%] | 5 | 4 | 1,42 |

- Pada Hybrid RRF seluruh tambahan keberhasilan (+5) berasal dari posisi 2 sampai 5, bukan posisi pertama; Hybrid Linear menaikkan posisi pertama (+2) dan posisi 2 sampai 5 (+1). Pada kedua varian, 5 sampai 9 target hanya muncul di posisi 2 sampai 5, jadi nilai produk ada pada menampilkan beberapa kandidat yang bisa dibandingkan pengguna.
- Pada 3 dari 5 kueri film saudara (`nyata_sulit`), mode `extractive` menjawab film saudara atau film lain (*Avatar*, *Frozen*, *Land of the Lost*), sehingga petunjuk pembeda seperti tahun rilis dan ringkasan alur diperlukan.
- Angka ini batas atas karena pengguna diasumsikan langsung mengenali judul target; pengukuran dengan pengguna nyata menjadi saran pengembangan.

**Seleksi fitur pada TF-IDF S3 (30 kueri uji).**

| Konfigurasi | Jumlah fitur | Hit@1 | Hit@5 | MRR |
|-------------|--------------|-------|-------|-----|
| baseline (`min_df=1`) | 5.988 | 19 | 23 | 0,7017 |
| `min_df=2` | 2.323 | 13 | 20 | 0,5561 |
| `min_df=3` | 1.326 | 10 | 17 | 0,4591 |
| `max_df=0.5` / `0.2` | 5.988 | 19 | 23 | 0,7017 |
| `max_df=0.1` | 5.983 | 19 | 23 | 0,6935 |
| `max_df=0.05` | 5.950 | 18 | 23 | 0,6737 |
| `max_df=0.02` | 5.789 | 19 | 21 | 0,6599 |
| pembanding: `sublinear_tf` | 5.988 | 19 | 23 | 0,7055 |
| pembanding: bigram (1,2) | 20.756 | 18 | 22 | 0,6662 |

- Memangkas kata langka merugikan karena kata yang jarang muncul justru pembeda film (IDF tinggi). Membuang kata umum tidak membantu karena stopword sudah dibuang di S3. Tidak ada konfigurasi yang mengungguli baseline, jadi S3 dengan `min_df=1` dipertahankan.

## Tindak Lanjut Catatan Dosen atas Proposal Awal

| Catatan | Tindak lanjut | Status |
|---------|---------------|--------|
| Kekurangan produk: satu deskripsi bisa cocok dengan beberapa film, pengguna perlu petunjuk pembeda | Sistem riset sudah mengembalikan Top-5 dengan skor, kata cocok, dan kalimat bukti. Analisis Tahap 7 menunjukkan target sering ada di posisi 2-5 dan film saudara mudah tertukar. Metadata tahun rilis disiapkan pada Tahap 8. | Sebagian; tahun rilis dan ringkasan alur ditampilkan di tiap kandidat pada aplikasi produk ([telisik-ir](https://github.com/ahnafwzz/telisik-ir)) |
| Kekurangan riset: 500 baris pertama dan kueri dari satu penyusun | Tetap dicatat sebagai keterbatasan. Ditambahkan 20 kueri luar katalog, interval kepercayaan Wilson, dan uji signifikansi untuk membaca angka secara hati-hati. | Dicatat sebagai keterbatasan; kueri dari peserta lain belum dikumpulkan |
| Saran penerapan: uji dengan peserta selain penyusun kueri, tampilkan beberapa kandidat beserta tahun dan ringkasan alur | Kandidat beserta tahun dan ringkasan alur ditampilkan pada aplikasi produk. Uji dengan peserta selain penyusun kueri belum dilakukan. | Pada aplikasi produk; uji dengan peserta menjadi saran pengembangan |
| Cara mengukur manfaat: proporsi pengguna yang mengenali judul pada percobaan pertama dan jumlah kandidat yang dibuka | Disimulasikan pada `notebooks/07_analisis_lanjutan.ipynb` (batas atas). Belum diukur dengan peserta nyata. | Hanya simulasi (batas atas); pengukuran dengan peserta nyata menjadi saran pengembangan |

## Ekspor Model dan Metadata (Tahap 8)

- Model skenario S3 diekspor dengan `python src/ekspor_model.py` ke `models/tfidf_vectorizer.pkl` dan `models/tfidf_matrix.pkl` (5.988 fitur, matriks 500 x 5.988). Skrip itu memuat ulang berkas hasil ekspor dan memastikan hasilnya sama dengan evaluasi Tahap 5 (Hit@5 23/30, MRR 0,7017). Berkas `.pkl` dibuat dengan scikit-learn 1.9.1; jalankan ulang skrip jika versimu berbeda.
- Tahun rilis dibuat dengan `python src/buat_metadata.py` dari kolom `release_date` pada `tmdb_5000_movies.csv` ke `dataset/movies_meta.csv`, sehingga `dataset/movies_clean.csv` yang terkunci SHA-256 tidak berubah. 500 judul cocok seluruhnya dan tidak ada tahun kosong.
- Aplikasi produk tugas akhir berada di repositori terpisah, [telisik-ir](https://github.com/ahnafwzz/telisik-ir), dan dirancang memakai model serta metadata dari repositori ini.
- Uji pengguna dengan peserta selain penyusun kueri belum dilakukan dan menjadi saran pengembangan. Manfaat bagi pengguna saat ini hanya diukur lewat simulasi (batas atas) pada `notebooks/07_analisis_lanjutan.ipynb`.

## Aplikasi Streamlit Pribadi (Tahap 9)

Aplikasi di `app/streamlit_app.py` memakai mesin TF-IDF skenario S3 dari `src/search.py`. Aplikasi ini terpisah dari aplikasi produk tugas akhir di `telisik-ir`.

- Tampilan gelap dengan grid kartu film, filter tahun rilis, dan detail film.
- Pencarian utama memakai bahasa Inggris, dengan saran ejaan "Mungkin maksudmu".
- Bahasa Indonesia adalah fitur tambahan: kueri diterjemahkan otomatis (Google, cadangan MyMemory). Fitur ini belum dievaluasi, jadi angka evaluasi hanya berlaku untuk kueri bahasa Inggris.
- Sudah online di Streamlit Community Cloud: [cinematch-ahnaf.streamlit.app](https://cinematch-ahnaf.streamlit.app)

## Keterbatasan

- Subset 500 baris pertama bukan sampel acak, dan hanya ada 30 kueri uji, sehingga hasil tidak digeneralisasi ke seluruh dataset TMDB.
- Draf kueri uji dibantu AI, sehingga bisa lebih dekat ke gaya sinopsis daripada ingatan manusia.
- Perbandingan kueri fokus vs berisik hanya deskriptif: panjang kueri ikut berbeda, sehingga efek *noise* dan panjang tidak dapat dipisahkan.
- Skenario terbaik dipilih dari kueri yang sama dengan evaluasi, sehingga angkanya cenderung sedikit optimistis.
- Ambang penolakan (0,13 dan 0,20) berasal dari hanya 12 kueri latihan, dan LLM lokal yang dipakai berukuran kecil (`qwen2.5:1.5b`).
- Audit manual *grounding* (9 jawaban) dan pelabelan kegagalan (26 kasus) dilakukan oleh satu penilai tanpa uji kesepakatan antarpenilai.
- Jumlah kueri luar katalog relatif kecil (20 kueri: 5 nyata mudah, 5 nyata sulit, 10 fiktif), sehingga persentase perlu dibaca bersama jumlah kasusnya.
- Simulasi manfaat mengasumsikan pengguna selalu mengenali judul target begitu melihatnya (batas atas), dan belum ada uji dengan pengguna nyata.
- Perbandingan *dense* (`all-minilm`) dan *hybrid* bersifat eksploratif: angkanya dilihat pada 30 kueri yang sama, pada tahap *retrieval-only*, dan belum dikalibrasi ulang ke gerbang penolakan RAG.
- `src/rag.py` pada Tahap 7 berbeda dari tag `tahap-6` hanya pada perbaikan bug parser (bukan ambang, *prompt*, atau logika gerbang), sehingga SHA-256-nya berubah.
- SHA-256 pada `eval_metadata_tahap7.json` untuk `movies_clean.csv` dan `queries_luar_katalog.csv` dihitung pada berkas dengan akhir baris Windows (CRLF). Pada clone dengan akhir baris LF (Linux, macOS, atau Git tanpa konversi), hash kedua berkas itu berbeda meski isinya sama, jadi verifikasi harus dengan akhir baris yang sama.
- Latensi diukur pada satu mesin (CPU lokal) dan sangat bergantung pada ukuran model dan pemanasan.

## Dataset

- **Sumber:** *TMDB 5000 Movie Dataset* di Kaggle (data asli berasal dari The Movie Database). Periksa ketentuan lisensi pada halaman dataset.
- **Subset:** 500 baris pertama sesuai urutan asli file (bukan sampel acak), dengan dua kolom: `title` dan `overview`.
- **File:** `dataset/movies_clean.csv`.

## Struktur Repositori

Tanda ✅ berarti sudah ada.

```text
stki-film-retrieval-research/
├── .streamlit/
│   └── config.toml               ✅ Tema aplikasi
├── app/
│   ├── streamlit_app.py          ✅ Aplikasi Streamlit (Tahap 9)
│   └── requirements.txt          ✅ Dependensi aplikasi
├── dataset/
│   ├── movies_clean.csv          ✅ 500 sinopsis film (subset TMDB)
│   ├── queries.csv               ✅ 30 kueri uji dan film targetnya
│   ├── queries_latihan.csv       ✅ 12 kueri latihan untuk menentukan ambang penolakan
│   ├── queries_luar_katalog.csv  ✅ 20 kueri luar katalog (dikunci SHA-256 sebelum evaluasi)
│   └── movies_meta.csv           ✅ Tahun rilis 500 film (title, tahun) untuk produk
├── notebooks/
│   ├── 01_eda.ipynb               ✅ Exploratory Data Analysis
│   ├── 02_preprocessing.ipynb     ✅ Uji tahapan preprocessing
│   ├── 03_tfidf_cosine.ipynb      ✅ TF-IDF dan cosine similarity
│   ├── 04_evaluasi.ipynb          ✅ Hit Rate@5, MRR, dan evaluasi S1-S4
│   ├── 05_rag_pipeline.ipynb      ✅ Pipeline RAG, gerbang penolakan, kalibrasi, & uji regresi parser
│   ├── 06_evaluasi_rag.ipynb      ✅ Evaluasi resmi RAG, luar katalog, kegagalan, & eksplorasi dense/hybrid
│   └── 07_analisis_lanjutan.ipynb ✅ Simulasi manfaat pengguna & seleksi fitur TF-IDF
├── src/
│   ├── preprocess.py             ✅ Fungsi pembersihan teks
│   ├── search.py                 ✅ Mesin pencarian TF-IDF & Cosine Similarity
│   ├── rag.py                    ✅ Augmentation, jawaban, dan gerbang penolakan
│   ├── ekspor_model.py           ✅ Ekspor model S3 dan verifikasi terhadap evaluasi Tahap 5
│   └── buat_metadata.py          ✅ Membuat movies_meta.csv dari tmdb_5000_movies.csv
├── models/
│   ├── tfidf_vectorizer.pkl      ✅ Vectorizer skenario S3 (hasil ekspor Tahap 8)
│   └── tfidf_matrix.pkl          ✅ Matriks dokumen skenario S3 (hasil ekspor Tahap 8)
├── results/
│   ├── fig_distribusi_panjang_sinopsis.png  ✅ Hasil EDA
│   ├── fig_perbandingan_skenario.png        ✅ Grafik Hit Rate@5 dan MRR S1-S4
│   ├── peringkat_mentah.csv                 ✅ Peringkat mentah 30 kueri x 4 skenario
│   ├── hasil_skenario.csv                   ✅ Ringkasan metrik S1 sampai S4
│   ├── hit_at_k.csv                         ✅ Hit@1/3/5/10 per skenario
│   ├── kalibrasi_rag_dev.csv                ✅ Kalibrasi RAG pada 12 kueri latihan
│   ├── uji_signifikansi.csv                 ✅ Wilcoxon (RR, koreksi Holm) & McNemar (Hit@5)
│   ├── analisis_kegagalan.csv               ✅ Kategorisasi 26 kasus gagal rag_gray (a-g + bukti)
│   ├── audit_grounding_manual.csv           ✅ Audit grounding otomatis & manual (9 jawaban rag_gray)
│   ├── eval_metadata_tahap7.json            ✅ Metadata lingkungan, versi Ollama, & SHA-256 Tahap 7
│   ├── eval_tahap7_dalam_katalog.csv        ✅ Hasil per kueri (30 kueri x 5 kondisi)
│   ├── eval_tahap7_luar_katalog.csv         ✅ Hasil per kueri luar katalog (20 kueri x 5 kondisi)
│   ├── ringkasan_evaluasi_dalam_katalog.csv ✅ Rekap metrik 30 kueri dalam katalog
│   ├── ringkasan_evaluasi_luar_katalog.csv  ✅ Rekap metrik 20 kueri luar katalog
│   ├── ringkasan_latensi_rag.csv            ✅ Median & rata-rata latensi (50 kueri/kondisi)
│   ├── eksplorasi_dense_hybrid.csv          ✅ Ringkasan eksploratif TF-IDF vs Dense vs Hybrid
│   ├── eksplorasi_dense_hybrid_detail.csv   ✅ Peringkat per kueri eksploratif TF-IDF vs Dense vs Hybrid
│   ├── cache_embed_all_minilm.npz           ✅ Cache embedding all-minilm (500 sinopsis + 30 kueri) agar tidak perlu hitung ulang
│   ├── simulasi_manfaat.csv                 ✅ Simulasi percobaan pertama & kandidat dibuka (TF-IDF, Dense, Hybrid)
│   └── seleksi_fitur_tfidf.csv              ✅ Ablasi seleksi fitur (min_df, max_df) pada TF-IDF S3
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

Mode `rag` dan `llm_only` bersifat opsional dan memerlukan Ollama aktif dengan model `qwen2.5:1.5b` (`ollama pull qwen2.5:1.5b`). Untuk eksperimen eksploratif *dense/hybrid* di Bagian 7–8 `notebooks/06_evaluasi_rag.ipynb`, unduh juga model embedding `all-minilm` (`ollama pull all-minilm`). Tanpa Ollama, mode `extractive` tetap berjalan penuh.

Buka notebook dari folder `notebooks/`. Notebook membaca data lewat path relatif `../dataset/movies_clean.csv`, jadi folder kerjanya harus `notebooks/`.

Eksperimen Tahap 7 dijalankan pada Python 3.15.0b4, Windows 11, dan Ollama 0.40.22 (`results/eval_metadata_tahap7.json`). Notebook `06_evaluasi_rag.ipynb` bersifat *resume*: kueri yang sudah ada di `results/eval_tahap7_*.csv` dilewati, sehingga menjalankannya ulang tidak memanggil LLM lagi. Untuk eksekusi ulang penuh, hapus berkas `eval_tahap7_*.csv` lebih dulu (angka LLM dapat sedikit berbeda antar mesin dan versi Ollama, dan latensi pasti berbeda). Perhatikan bahwa Bagian 1 menimpa `eval_metadata_tahap7.json` dengan commit dan tag yang aktif saat itu. Notebook `07_analisis_lanjutan.ipynb` tidak membutuhkan Ollama.

Untuk Tahap 8, jalankan dari root repositori: `python src/buat_metadata.py` (butuh `dataset/tmdb_5000_movies.csv`) dan `python src/ekspor_model.py`.

Untuk aplikasi Streamlit (Tahap 9), jalankan dari root repositori:

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

## Landasan Riset

1. **Holle dkk. (2026)**: membandingkan TF-IDF, Word2Vec, dan FastText dengan cosine similarity pada sinopsis film TMDb. TF-IDF memberi hasil terbaik dan tercepat. Dipakai sebagai pembenaran baseline dan acuan konfigurasi.
2. **Febrian & Permana (2026)**: sistem rekomendasi film berbasis konten (TF-IDF + cosine) pada sinopsis, dengan catatan kegagalan pada kata kunci ambigu. Dipakai sebagai contoh penerapan dan bahan analisis kegagalan.
3. **Alfian dkk. (2026)**: deteksi kemiripan judul pendek dengan TF-IDF + cosine, termasuk uji ablasi dengan dan tanpa stemming. Dipakai sebagai acuan rancangan perbandingan skenario preprocessing.
4. **Materi praktikum RAG (P10-P11)** dari dosen pengampu: acuan rancangan alur RAG, jawaban ekstraktif dengan sumber, dan perilaku menolak menjawab. Kode tidak disalin, hanya dipakai sebagai acuan desain.

Daftar pustaka lengkap ada pada laporan akhir.
