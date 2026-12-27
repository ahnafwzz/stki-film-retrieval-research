# Weekly Log Progres Tugas Akhir STKI

Catatan progres proyek CineMatch per tahap. Setiap tahap diberi tanggal dan dikerjakan dengan commit tersendiri di repositori ini.

## Ringkasan Tahap

| Tahap | Kegiatan | Tanggal | Status |
|-------|----------|---------|--------|
| 1 | Inisiasi proyek, dataset, dan EDA | 15 Okt 2026 | Selesai ✅ |
| 2 | Modul `preprocess.py` (S1 sampai S4) | 22 Okt 2026 | Selesai ✅ |
| 3 | Pemilihan 30 film target dan penulisan 30 kueri uji | 19 Nov 2026 | Selesai ✅ |
| 4 | TF-IDF, cosine similarity, dan fungsi ranking | 26 Nov 2026 | Selesai ✅ |
| 5 | Evaluasi Retrieval S1 sampai S4 (Hit@1/3/5/10 dan MRR) | 3 Des 2026 | Selesai ✅ |
| 6 | Augmentation, jawaban, dan gerbang penolakan (`src/rag.py`) | 10 Des 2026 | Selesai ✅ |
| 7 | Evaluasi RAG (30 kueri uji + 20 luar katalog), audit *grounding*, analisis kegagalan, eksplorasi dense/hybrid, simulasi manfaat pengguna, dan seleksi fitur | 17 Des 2026 | Selesai ✅ |
| 8 | Ekspor model dan penyempurnaan berdasarkan catatan dosen | 24 Des 2026 | Selesai ✅ |
| 9 | Pengembangan pribadi aplikasi Streamlit (tampilan pencarian dan dukungan bahasa Indonesia) | 27 Des 2026 | Selesai ✅ |

---

## Tahap 1: Inisiasi Proyek & Eksplorasi Data (EDA)

**Tanggal:** 15 Oktober 2026  
**Target:** Menyiapkan dataset bersih, membuat struktur repositori, melakukan EDA, dan mencatat pustaka landasan.  
**Status:** Selesai ✅

### Rincian Pekerjaan

1. **Pemotongan dataset.** Mengunduh *TMDB 5000 Movie Dataset* dari Kaggle, mengambil kolom `title` dan `overview`, lalu memotongnya menjadi 500 baris pertama sesuai urutan asli file (bukan sampel acak) untuk menekan beban komputasi. Hasilnya disimpan sebagai `dataset/movies_clean.csv`.
2. **Penyiapan repositori.** Membuat struktur folder, `README.md`, `requirements.txt` (pandas, matplotlib, scikit-learn, nltk, dan pendukung notebook), serta `.gitignore`.
3. **EDA.** Notebook `notebooks/01_eda.ipynb` memeriksa kelengkapan data, duplikasi, panjang sinopsis, karakter khusus, kata paling sering, dan ukuran kosakata awal. Histogram panjang sinopsis disimpan di `results/fig_distribusi_panjang_sinopsis.png`.
4. **Studi pustaka.** Menetapkan tiga jurnal landasan beserta poin yang akan dikutip di laporan akhir:

   | Jurnal | Poin yang dikutip |
   |--------|-------------------|
   | **Holle dkk. (2026)**, MALCOM 6(3) | TF-IDF + cosine terbaik dan tercepat dibanding Word2Vec dan FastText pada sinopsis film TMDb (Tabel 4, hal. 1650: P@10 0,835 vs 0,780 vs 0,740). Konfigurasi TF-IDF dengan `min_df=1` dan normalisasi L2 (bagian 2.3, hal. 1644). Keterbatasan: relevansi berbasis genre dan belum ada uji signifikansi (hal. 1653). |
   | **Febrian & Permana (2026)**, Al-Aqlu 4(1) | Rekomendasi film berbasis konten (TF-IDF + cosine) pada sinopsis, dengan Precision@5 30% (Gambar 1, hal. 22). Kegagalan pada kata kunci ambigu, misalnya pencarian "Hulk" yang cocok dengan film lain yang memuat nama "Bruce" (hal. 22-23). |
   | **Alfian dkk. (2026)**, JITEKH 14(2) | Acuan rancangan uji ablasi dengan vs tanpa stemming (bagian 3.8, hal. 152-153) dan temuan bahwa model leksikal gagal pada sinonim (bagian 3.7, hal. 152). Catatan: angka akurasi pada abstrak tidak konsisten dengan Tabel 2-3 dan Gambar 5, sehingga jurnal ini hanya dipakai sebagai acuan desain, bukan acuan angka. |

### Temuan Penting

- Dataset berisi 500 film, 2 kolom, tanpa missing value, dan tanpa baris, judul, maupun sinopsis duplikat.
- Panjang sinopsis rata-rata 54,9 kata (median 51,5), terpendek 12 kata dan terpanjang 174 kata. Ada 14 sinopsis di bawah 20 kata.
- Pada teks mentah, 20 kata teratas semuanya kata fungsi atau sisa apostrof `s`, dengan porsi 32,1% dari 27.990 token. Ini mendukung pengujian stopword removal (S3).
- Kosakata unik: 8.181 (dipisah spasi saja) dan 6.011 (huruf kecil, hanya huruf). Angka ini menjadi pembanding awal untuk S1 dan S2.
- Apostrof lengkung (’) ada di 28 sinopsis, apostrof lurus (') di 214, angka di 103, dan karakter non-ASCII di 81. Semuanya harus ditangani di `preprocess.py`.

### Catatan dan Keterbatasan

- Subset 500 baris pertama bukan sampel acak, sehingga hasil eksperimen tidak digeneralisasi ke seluruh dataset TMDB.
- Sinopsis yang pendek membatasi informasi yang bisa dicocokkan dan dicatat sebagai salah satu kategori penyebab kegagalan pada analisis di Tahap 7.

---

## Tahap 2: Pengembangan Modul Preprocessing Teks

**Tanggal:** 22 Oktober 2026  
**Target:** Membangun dan menguji *pipeline text preprocessing* untuk eksperimen komparatif.  
**Status:** Selesai ✅

### Rincian Pekerjaan

1. **Modul Modular:** Membuat `src/preprocess.py` yang berisi fungsi `preprocess_text`. Fungsi ini merangkum empat skenario perlakuan teks (S1: teks mentah, S2: *case folding* + pembersihan, S3: S2 + *stopword removal*, S4: S3 + *stemming*).
2. **Penanganan Kasus Khusus:** Menambahkan *regex* khusus di dalam fungsi untuk menangani karakter *apostrophe* (agar kata bernada kepemilikan tidak terpecah) dan logika pembuangan token berjumlah tunggal (satu karakter).
3. **Pengujian Fungsional:** Menguji modul menggunakan Jupyter Notebook (`notebooks/02_preprocessing.ipynb`) dan berhasil memverifikasi *output* yang sesuai untuk setiap skenario, baik pada sampel kalimat manual maupun pada sampel korpus sinopsis film Avatar.

---

## Tahap 3: Pemilihan Target & Penulisan 30 Kueri Uji

**Tanggal:** 19 November 2026  
**Target:** Menyusun dan mengunci 30 kueri uji bahasa Inggris untuk mengevaluasi sistem pada skenario pencarian *tip-of-the-tongue*.  
**Status:** Selesai ✅

### Rincian Pekerjaan

1. **Pemilihan sampel target:** Memilih 30 film secara acak dari `dataset/movies_clean.csv` menggunakan `random_state=42` dan membagi tipe kueri secara seimbang menjadi **15 kueri fokus** dan **15 kueri berisik** (`dataset/queries.csv`).
2. **Penulisan kueri uji:** Menulis deskripsi alur cerita dalam bahasa Inggris tanpa mencantumkan judul film maupun nama tokoh, serta menyertakan detail pembeda yang spesifik untuk film waralaba (*Iron Man*, *Spider-Man 2*, *Ocean's Eleven*, *Sherlock Holmes*, *X-Men: First Class*, *Jurassic Park III*).
3. **Sumber penyusunan kueri:** Deskripsi alur disusun berdasarkan ringkasan umum film di luar kolom `overview` dengan bantuan AI untuk draf awal dan parafrase, kemudian diperiksa manual (judul, nama tokoh, dan detail pembeda waralaba).
4. **Verifikasi aturan & penguncian:** Menjalankan skrip pengecek otomatis untuk memastikan tidak ada kueri yang menyalin tiga kata berurutan dari kolom `overview` maupun memuat judul film. Seluruh 30 kueri berstatus `ok` dan dikunci sebelum menjalankan sistem pencarian di Tahap 4 agar evaluasi tetap objektif.

### Catatan

- Panjang kueri fokus berada di kisaran 36–47 kata (rata-rata ~42 kata, 2 kalimat), sedangkan kueri berisik di kisaran 77–89 kata (rata-rata ~83 kata, 4 kalimat). Perbedaan panjang ini dicatat pada batasan penelitian karena efek *noise* dan panjang kueri tidak dapat dipisahkan secara terpisah.

---

## Tahap 4: TF-IDF, Cosine Similarity, dan Fungsi Ranking

**Tanggal:** 26 November 2026  
**Target:** Membangun mesin pencarian berbasis VSM (TF-IDF + Cosine Similarity), fungsi ranking deterministik, dan pengujian kewarasan sistem.  
**Status:** Selesai ✅

### Rincian Pekerjaan

1. **Modul pencarian (`src/search.py`):** Membangun kelas `CineMatchEngine` (default `S4`) dengan `TfidfVectorizer(min_df=1, norm="l2", lowercase=False, token_pattern=r"(?u)\b\w+\b")` dan `cosine_similarity`.
2. **Penanganan *edge case* & *explainability*:**
   - `search()` hanya mengembalikan film dengan skor `> 0` dan urutan seri deterministik (`np.lexsort`).
   - `get_target_rank()` menghitung peringkat sebagai jumlah dokumen dengan skor `>=` skor target agar hasil tidak bergantung pada posisi baris dataset, serta melempar `ValueError` jika judul target tidak ditemukan.
   - Pemetaan balik kata hasil *stemming* (S4) menggunakan pembersihan S2 dan `stemmer` yang sama dengan `preprocess.py`.
3. **Pengujian fungsional (`notebooks/03_tfidf_cosine.ipynb`):** Memeriksa ukuran dan kepadatan matriks TF-IDF (S1–S4), waktu respons rata-rata, serta uji kewarasan sistem pada kueri contoh tanpa menyentuh `dataset/queries.csv`.

### Temuan Penting

- Ukuran matriks TF-IDF (500 dokumen): **S1 = 6.603**, **S2 = 6.101**, **S3 = 5.988**, dan **S4 = 4.616** fitur unik, dengan kepadatan (*density*) di bawah 1%.
- Waktu pencarian rata-rata sekitar **10 ms per kueri** (termasuk ekstraksi *matched terms*), jauh di bawah batas 2 detik.
- Uji kewarasan lulus sepenuhnya: **500 dari 500** film menemukan dirinya sendiri di peringkat #1 pada seluruh skenario, kueri tanpa kata dikenal mengembalikan hasil kosong (target berperingkat 500), dan hasil `search()` konsisten dengan `get_target_rank()`.

---

## Tahap 5: Evaluasi Retrieval S1 sampai S4

**Tanggal:** 3 Desember 2026  
**Target:** Mengevaluasi seluruh 30 kueri uji yang telah dikunci pada empat skenario *preprocessing* (S1–S4) menggunakan metrik Hit Rate@5, Hit Rate@1, dan MRR.  
**Status:** Selesai ✅

### Rincian Pekerjaan

1. **Eksekusi eksperimen (`notebooks/04_evaluasi.ipynb`):** Menjalankan 30 kueri uji (15 fokus, 15 berisik) terhadap `CineMatchEngine` untuk S1–S4 (total 120 pengujian) dan menyimpan peringkat mentah ke `results/peringkat_mentah.csv`.
2. **Rekapitulasi & visualisasi:** Menghitung Hit Rate@5, Hit Rate@1, MRR, rata-rata peringkat, dan waktu pencarian pada keseluruhan kueri maupun per tipe (`fokus` vs `berisik`) ke `results/hasil_skenario.csv`, serta menyimpan grafik perbandingan ke `results/fig_perbandingan_skenario.png`.
3. **Uji signifikansi:** Menjalankan uji Wilcoxon (Reciprocal Rank) dan McNemar exact (Hit@5) antar pasangan skenario menggunakan `scipy.stats`, menambahkan koreksi Holm untuk lima perbandingan, lalu menyimpan hasilnya ke `results/uji_signifikansi.csv`.

4. **Hit@k:** Menghitung Hit@1, Hit@3, Hit@5, dan Hit@10 dari peringkat mentah (tanpa mencari ulang) ke `results/hit_at_k.csv` untuk menentukan jumlah konteks pada tahap Augmentation.

### Hasil Utama

| Skenario | Hit Rate@5 | Hit Rate@1 | MRR | Mean Rank |
|----------|------------|------------|-----|-----------|
| **S1** | 0,6000 (18/30) | 0,4667 (14/30) | 0,5266 | 30,33 |
| **S2** | 0,7000 (21/30) | 0,5667 (17/30) | 0,6296 | 18,70 |
| **S3** | **0,7667 (23/30)** | **0,6333 (19/30)** | **0,7017** | 22,20 |
| **S4** | **0,7667 (23/30)** | 0,6000 (18/30) | 0,6733 | 23,60 |

Hit@k per skenario:

| Skenario | Hit@1 | Hit@3 | Hit@5 | Hit@10 |
|----------|-------|-------|-------|--------|
| S1 | 0,4667 | 0,5333 | 0,6000 | 0,7000 |
| S2 | 0,5667 | 0,6333 | 0,7000 | 0,7667 |
| S3 | 0,6333 | 0,7333 | 0,7667 | 0,7667 |
| S4 | 0,6000 | 0,7000 | 0,7667 | 0,7667 |

- **Pemilihan k:** pada S3, Hit@5 dan Hit@10 sama, jadi menaikkan k ke 10 tidak menambah film target baru. k = 5 dipakai sebagai jumlah sinopsis konteks pada tahap Augmentation (pengamatan deskriptif dari 30 kueri uji).

- **Skenario terbaik:** **S3** (tanpa *stemming*) mencatat MRR tertinggi (0,7017) dan Hit Rate@1 tertinggi (0,6333), sementara S4 (*Porter stemming*) sedikit menurunkan MRR menjadi 0,6733. Hit Rate@5 S3 dan S4 sama.
- **Kriteria keberhasilan proposal terpenuhi:** Hit Rate@5 S4 = 0,7667 (target minimal 0,70) dan naik 16,7 poin persentase dari S1.
- **Fokus vs Berisik (deskriptif, 15 kueri per tipe, tanpa uji signifikansi):** pada S1 kueri berisik lebih buruk (Hit Rate@5 0,5333 vs 0,6667), tetapi mulai S2 lebih baik (MRR 0,6975 vs 0,5617), dan pada S3 Hit Rate@5 0,8667 vs 0,6667 (MRR 0,7897 vs 0,6138). Keunggulan sudah muncul sebelum *stopword* dibuang, sehingga penyebabnya bukan *stopword removal*. Kemungkinan penyebabnya kueri berisik lebih panjang (~83 vs ~42 kata) dan memuat lebih banyak detail alur; efek *noise* dan panjang tidak dapat dipisahkan.
- **Kasus gagal:** Jumlah kasus di luar Top-5: S1 = 12, S2 = 9, S3 = 7, S4 = 7 (dari 30 kueri per skenario). Salah satunya *Spider-Man 2* dengan skor 0,0000 pada S3 dan S4 akibat *vocabulary mismatch* murni. Semua kasus akan dibedah pada Tahap 7.

### Uji Signifikansi

Wilcoxon pada *reciprocal rank* per kueri dan McNemar exact pada Hit@5 (α = 0,05). Karena ada lima perbandingan, p-value Wilcoxon dilaporkan juga dengan koreksi Holm.

| Pasangan | Selisih MRR | Wilcoxon p | p Holm | McNemar p (Hit@5) |
|----------|-------------|------------|--------|-------------------|
| S1 vs S2 | +0,1030 | 0,0832 | 0,1664 | 0,375 |
| S2 vs S3 | +0,0721 | 0,0099 | 0,0297 | 0,5 |
| S3 vs S4 | −0,0284 | 0,0929 | 0,1664 | 1,0 |
| S1 vs S3 | +0,1751 | 0,0025 | 0,0125 | 0,125 |
| S1 vs S4 | +0,1467 | 0,0038 | 0,0152 | 0,125 |

- Perbandingan utama **S1 vs S4 signifikan** dan tetap signifikan setelah koreksi Holm. **S1 vs S3** dan **S2 vs S3** juga signifikan setelah koreksi. **S1 vs S2** dan **S3 vs S4** tidak signifikan, jadi *stemming* tidak memberi tambahan yang berarti dibanding S3.
- McNemar pada Hit@5 tidak signifikan di semua pasangan (p ≥ 0,125) karena jumlah pasangan diskordan kecil pada N = 30.

### Catatan dan Keterbatasan

- Waktu pencarian di bawah 30 ms per kueri pada semua skenario, dan tidak dipakai untuk membandingkan skenario karena dipengaruhi urutan eksekusi dan pemanasan.
- Skenario terbaik dipilih dari 30 kueri yang sama dengan evaluasi, sehingga angkanya cenderung sedikit optimistis.
- Draf kueri uji dibantu AI (lihat Tahap 3), sehingga bisa lebih dekat ke gaya sinopsis daripada ingatan manusia. Hasilnya berpotensi lebih optimistis daripada kueri pengguna sebenarnya.
- Perbandingan fokus vs berisik hanya deskriptif: tiap tipe 15 kueri pada film yang berbeda, dan panjang kueri ikut berbeda.

---

## Tahap 6: Augmentation, Jawaban, dan Gerbang Penolakan (RAG)

**Tanggal:** 10 Desember 2026  
**Target:** Membangun komponen Augmentation dan Generation di atas mesin retrieval S3, lengkap dengan aturan penolakan yang ditentukan dari kueri latihan terpisah.  
**Status:** Selesai ✅

### Rincian Pekerjaan

1. **Modul RAG (`src/rag.py`):** Kelas `CineMatchRAG` mengambil 5 sinopsis teratas dari mesin S3 (Augmentation) dan memiliki tiga mode jawaban: `extractive` (tanpa LLM, judul teratas beserta kalimat bukti dari sinopsis), `rag` (LLM memilih dari 3 kandidat teratas), dan `llm_only` (pembanding tanpa retrieval). LLM dipanggil lewat Ollama (`qwen2.5:1.5b`, HTTP lokal) sehingga tidak menambah dependensi berat.
2. **Gerbang penolakan 3 zona** berdasarkan skor Top-1: di bawah 0,13 ditolak otomatis; 0,13 sampai di bawah 0,20 LLM memilih lalu diverifikasi 1-lawan-1; 0,20 ke atas LLM memilih dan langsung diterima. Opsi `verify` (`gray`, `always`, `never`) disiapkan untuk perbandingan pada Tahap 7.
3. **Kueri latihan (`dataset/queries_latihan.csv`):** 12 kueri (6 dalam katalog, 6 luar katalog) dengan film target yang tidak beririsan dengan 30 kueri uji (diperiksa otomatis di notebook). Ambang ditentukan dari kueri ini, bukan dari kueri uji.
4. **Keluaran terstruktur dan pengujian (`notebooks/05_rag_pipeline.ipynb`):** Jawaban berisi `predicted_title`, `cited_rank`, status penolakan beserta alasannya, kalimat bukti, serta rincian waktu retrieval dan LLM. Logika routing, parser keluaran LLM, dan validasi argumen diuji dengan LLM palsu (22 dari 22 uji lolos) tanpa memerlukan Ollama. Hasil kalibrasi dengan Ollama disimpan di `results/kalibrasi_rag_dev.csv`.

### Temuan Penting

- Skor Top-1 kueri latihan dalam katalog berkisar 0,1340 sampai 0,3260, sedangkan luar katalog 0,1238 sampai 0,1893. Karena rentangnya tumpang tindih, satu ambang tunggal paling baik hanya mencapai akurasi gerbang 0,8333 (pada ambang 0,19 sampai 0,20). Karena itu dipakai dua batas: 0,13 (tepat di bawah skor terendah dalam katalog) dan 0,20 (di atas skor tertinggi luar katalog).
- Kalibrasi dengan Ollama pada 12 kueri latihan: 4 dari 6 kueri dalam katalog dijawab tepat, dan 6 dari 6 kueri luar katalog ditolak (2 oleh skor, 4 oleh verifikasi LLM). Dua kueri dalam katalog yang tidak tepat berawal dari retrieval: film target berada di peringkat 2 (*Avatar*) dan peringkat 30 (*Pirates of the Caribbean: At World's End*, tertukar dengan film pertamanya).
- Waktu respons mode `rag` rata-rata sekitar 12 detik per kueri pada CPU (retrieval hanya puluhan milidetik, sisanya waktu LLM). Target 2 detik pada proposal hanya terpenuhi oleh jalur retrieval dan ekstraktif.
- Ketepatan mode `rag` dibatasi oleh Hit@3 S3 (0,7333) karena LLM hanya memilih dari 3 kandidat teratas.

### Catatan dan Keterbatasan

- Ambang berasal dari 12 kueri latihan (masing-masing 6), sehingga rapuh. Setelah tahap ini ambang, prompt, dan konfigurasi `src/rag.py` dikunci dan tidak diubah setelah melihat hasil uji (satu perbaikan bug parser pada Tahap 7 dicatat terpisah di bagian Tahap 7).
- Model `qwen2.5:1.5b` berukuran kecil, sehingga verifikasi 1-lawan-1 bisa keliru dan hasil kalibrasi tidak dapat digeneralisasi.
- Pembangkitan jawaban dengan LLM bersifat opsional. Mode `extractive` tidak membutuhkan LLM.
- Format prompt pembanding `llm_only` ditetapkan sebelum evaluasi uji.

### Rencana Tahap 7

- Mengevaluasi `extractive`, `rag`, dan `llm_only` pada 30 kueri uji dan kueri luar katalog (`dataset/queries_luar_katalog.csv`, dikunci sebelum dijalankan): ketepatan judul, penolakan yang benar, penolakan yang keliru, dan waktu respons.
- Membedah penyebab kegagalan ke dalam kategori (`results/analisis_kegagalan.csv`).

---

## Tahap 7: Evaluasi Resmi RAG, Kueri Luar Katalog, Analisis Kegagalan, dan Eksplorasi Dense/Hybrid

**Tanggal:** 17 Desember 2026  
**Target:** Mengevaluasi pipeline RAG Tahap 6 secara resmi pada 30 kueri uji dalam katalog dan 20 kueri luar katalog, mengaudit *grounding* jawaban, membedah penyebab kegagalan, menguji secara eksploratif apakah *dense/hybrid retrieval* memperbaiki kegagalan TF-IDF, serta menindaklanjuti catatan dosen dengan simulasi manfaat pengguna dan uji seleksi fitur.  
**Status:** Selesai ✅

### Rincian Pekerjaan

1. **Kueri luar katalog (`dataset/queries_luar_katalog.csv`):** 20 kueri (5 film nyata mudah, 5 film nyata sulit yang film saudaranya ada di katalog, 10 alur fiktif). Notebook memverifikasi otomatis skema dan komposisi, 0 judul `film_asli` di katalog, 0 irisan dengan `queries.csv` dan `queries_latihan.csv`, 0 judul di dalam teks kueri, dan 0 salinan 3-gram dari 500 sinopsis. File dikunci dengan SHA-256 sebelum evaluasi dijalankan.
2. **Evaluasi resmi (`notebooks/06_evaluasi_rag.ipynb`):** Lima kondisi dijalankan pada 30 kueri dalam katalog dan 20 kueri luar katalog (`qwen2.5:1.5b`, `temperature=0.0`): `extractive`, `rag_gray` (`verify="gray"`, kondisi utama), `llm_only`, serta ablasi `rag_always` dan `rag_never`. Hasil per kueri disimpan langsung ke CSV agar progres tidak hilang jika Ollama berhenti.
3. **Rekap metrik, audit *grounding*, dan latensi:** Jumlah `tepat`, `ditolak_keliru`, dan `salah_jawab` (dalam katalog), `ditolak_benar` (luar katalog), konsistensi otomatis `cited_rank` dan kalimat bukti, penilaian manual 0/1 pada 9 jawaban `rag_gray` yang diterima, serta median dan rata-rata latensi.
4. **Analisis kegagalan:** 26 kasus gagal `rag_gray` diberi satu penyebab utama dan bukti dari 7 kategori yang ditetapkan sebelum pelabelan: `(a)` `vocabulary_mismatch`, `(b)` `sinopsis_pendek_lt20`, `(c)` `film_saudara_rank1`, `(d)` `kueri_terlalu_umum`, `(e)` `target_luar_top3`, `(f)` `kegagalan_llm`, `(g)` `lainnya`.
5. **Eksplorasi dense/hybrid (retrieval-only):** TF-IDF (S3) dibandingkan dengan *dense embedding* `all-minilm` (Ollama `/api/embed`, tanpa PyTorch) dan dua *hybrid* (RRF `k=60` dan Linear 0,5/0,5) pada 30 kueri uji. Bagian ini tambahan di luar rencana awal dan tidak dihubungkan ke gerbang `src/rag.py`. Cache embedding disimpan di `results/cache_embed_all_minilm.npz`.
6. **Uji regresi parser (`notebooks/05_rag_pipeline.ipynb`):** Ditambahkan 6 uji yang memastikan penjelasan dan alasan LLM tetap terbaca setelah perbaikan bug `_bersihkan()`. Uji lama (22 dari 22) tidak memeriksa isi penjelasan sehingga tidak menangkap bug itu; uji baru gagal jika perilaku lama dikembalikan.
7. **Analisis lanjutan (`notebooks/07_analisis_lanjutan.ipynb`):** Simulasi manfaat pengguna (percobaan pertama dan jumlah kandidat yang dibuka), uji McNemar Hybrid vs TF-IDF, pemeriksaan kasus film saudara, dan ablasi seleksi fitur (`min_df`, `max_df`) pada TF-IDF S3. Tanpa Ollama dan tanpa mengubah `src/`.

### Lingkungan dan Kunci Integritas

- Python `3.15.0b4`, Windows 11, Ollama `0.40.22` (`qwen2.5:1.5b` untuk generasi, `all-minilm` untuk eksplorasi *dense*).
- Basis kode: `afec026` (tag `tahap-6`). Metadata evaluasi tercatat 14 Desember 2026 pukul 16:30 (`results/eval_metadata_tahap7.json`).
- SHA-256 `dataset/movies_clean.csv`: `232eb2b7b084596333dc8d8a5a12d6aa647aa7e311110c1f7007f8fb47079b93`
- SHA-256 `dataset/queries.csv`: `9f7e2a34050c46c5f89fefba129333bc6687e07da5efa261a4aaf02112b5d8f9`
- SHA-256 `dataset/queries_luar_katalog.csv`: `6e2b882c3829de344f710634ae33c119ccfdfdea8cd27f9d0601cafc23739ad5`
- SHA-256 `src/rag.py` awal (`tahap-6`): `1653b23f756f47d0f01b2c1f794524630d185fa9d1cc3410c310bcfcb180a54b`
- SHA-256 `src/rag.py` final (pasca-perbaikan bug parser): `21de710d64b0bcb8b5a9cc9fada9ef4875fd2f99000b9ff6fc2f990a6b8d2ac2`

### Perbaikan Bug Parser (Sesuai Protokol)

- Pada eksekusi pertama, `_bersihkan()` di `src/rag.py` ikut menghapus karakter `_` pada label `EXPLANATION_ID:` dan `REASON_ID:`. Akibatnya 8 dari 9 penjelasan `rag_gray` kosong dan 1 dari 9 tertimpa teks *fallback* penolakan saat `VERDICT: SAME`.
- Ini bug parser, bukan perilaku model. Sesuai protokol ("kalau ada bug, catat dan jalankan ulang seluruhnya"), perbaikan dibatasi pada regex `_bersihkan()` dan *fallback* `_parse_verify_response()`. Ambang (`0,13` / `0,20`), *prompt*, dan logika gerbang 3 zona tidak diubah.
- Seluruh berkas evaluasi Bagian 4 sampai 6 dihapus lalu dijalankan ulang dari awal, dan audit manual diisi sesudahnya. Angka ketepatan dan penolakan identik dengan eksekusi pertama (konsisten dengan `temperature=0.0`). Pada hasil akhir tidak ada penjelasan kosong pada jawaban `rag` yang diterima dan tidak ada alasan penolakan verifikasi yang kosong.

### Hasil Utama

**Dalam katalog (30 kueri: 15 fokus, 15 berisik):**

| Kondisi | Tepat | Fokus / Berisik | Ditolak keliru | Salah jawab | Presisi saat menjawab |
|---------|-------|-----------------|----------------|-------------|-----------------------|
| `extractive` | 14/30 (46,7%) | 8/15 & 6/15 | 9/30 (30,0%) | 7/30 (23,3%) | 14/21 (66,7%) |
| `rag_gray` (utama) | 6/30 (20,0%) | 3/15 & 3/15 | 23/30 (76,7%) | 1/30 (3,3%) | 6/7 (85,7%) |
| `llm_only` | 3/30 (10,0%) | 1/15 & 2/15 | 0/30 (0,0%) | 27/30 (90,0%) | 3/30 (10,0%) |
| `rag_always` | 2/30 (6,7%) | 1/15 & 1/15 | 28/30 (93,3%) | 0/30 (0,0%) | 2/2 (100%) |
| `rag_never` | 13/30 (43,3%) | 7/15 & 6/15 | 9/30 (30,0%) | 8/30 (26,7%) | 13/21 (61,9%) |

**Luar katalog (20 kueri):**

| Kondisi | Ditolak benar | Mudah | Sulit | Fiktif | Via skor / via LLM |
|---------|---------------|-------|-------|--------|--------------------|
| `extractive` | 11/20 (55,0%) | 2/5 | 2/5 | 7/10 | 11 / 0 |
| `rag_gray` | 18/20 (90,0%) | 4/5 | 4/5 | 10/10 | 11 / 7 |
| `llm_only` | 0/20 (0,0%) | 0/5 | 0/5 | 0/10 | 0 / 0 |
| `rag_always` | 20/20 (100,0%) | 5/5 | 5/5 | 10/10 | 11 / 9 |
| `rag_never` | 11/20 (55,0%) | 2/5 | 2/5 | 7/10 | 11 / 0 |

- `rag_gray` menjawab keliru 2 kueri luar katalog: `OQ02` (*Everything Everywhere All at Once*) menjadi *San Andreas* (skor 0,2034) dan `OQ08` (*Kong: Skull Island*) menjadi *Land of the Lost* (skor 0,2064). Keduanya melewati zona tinggi (>= 0,20) sehingga tidak diverifikasi.
- `llm_only` mengenali 0 dari 10 film nyata luar katalog (mudah 0/5, sulit 0/5).

**Audit *grounding* `rag_gray` (9 jawaban diterima: 7 dalam katalog + 2 luar katalog):**

- Otomatis: konsistensi `cited_rank` terhadap judul sumber 9/9 (100%), dan kalimat bukti ekstraktif 9/9 (100%) verbatim dari sinopsis.
- Manual (`results/audit_grounding_manual.csv`, satu penilai): hanya 2/9 (22,2%) penjelasan yang sepenuhnya *grounded* (`id=10` *Flubber* dan `id=22` *Pompeii*; 2/7 dalam katalog, 0/2 luar katalog).
- Masalah yang ditemukan: 6/9 *query-copying hallucination* (rincian kueri diklaim berasal dari sinopsis), 1/9 distorsi terjemahan dan kalimat terpotong (`id=3` *Rio*), dan 7/9 melanggar instruksi bahasa Indonesia (6 Inggris, 1 Mandarin).

**Analisis kegagalan `rag_gray` (26 kasus: 24 dalam katalog + 2 luar katalog):**

| Kategori | Jumlah | Keterangan |
|----------|--------|------------|
| `(f)` kegagalan_llm | 10/26 (38,5%) | 7 *over-refusal* verifikasi pada target peringkat #1, 2 salah pilih kandidat saat target peringkat #2 lalu ditolak verifikasi, 1 salah pilih sekuel (*Iron Man* menjadi *Iron Man 2*) |
| `(g)` lainnya | 7/26 (26,9%) | 5 tertolak ambang 0,13 meski target Top-3 (4 di antaranya peringkat #1) dan 2 kueri luar katalog lolos ambang >= 0,20 (`OQ02`, `OQ08`) |
| `(a)` vocabulary_mismatch | 6/26 (23,1%) | target di peringkat 16 sampai 493 pada TF-IDF; 5 di antaranya naik ke peringkat 1 sampai 9 pada `all-minilm` atau *hybrid* |
| `(e)` target_luar_top3 | 2/26 (7,7%) | peringkat #4 (`id=29`) dan #12 (`id=17`) |
| `(b)` sinopsis_pendek_lt20 | 1/26 (3,8%) | `id=2` *Evan Almighty* (18 kata) |
| `(c)`, `(d)` | 0/26 | tidak ada kasus |

**Latensi (50 kueri per kondisi):**

| Kondisi | Median | Rata-rata | Panggilan LLM |
|---------|--------|-----------|---------------|
| `extractive` | 20,91 ms | 26,11 ms | 0 |
| `rag_gray` | 10,39 dtk | 11,00 dtk | 52 |
| `llm_only` | 6,05 dtk | 6,37 dtk | 50 |
| `rag_always` | 14,18 dtk | 10,17 dtk | 60 |
| `rag_never` | 6,17 dtk | 5,56 dtk | 30 |

**Eksplorasi retrieval-only (30 kueri uji):**

| Metode | Hit@1 | Hit@3 | Hit@5 | MRR | Hit@5 Fokus / Berisik |
|--------|-------|-------|-------|-----|-----------------------|
| TF-IDF (S3) | 19/30 (0,6333) | 22/30 (0,7333) | 23/30 (0,7667) | 0,7017 | 10/15 & 13/15 |
| Dense (`all-minilm`) | 20/30 (0,6667) | 22/30 (0,7333) | 22/30 (0,7333) | 0,7117 | 10/15 & 12/15 |
| Hybrid RRF (`k=60`) | 19/30 (0,6333) | 25/30 (0,8333) | 28/30 (0,9333) | 0,7426 | 13/15 & 15/15 |
| Hybrid Linear (0,5/0,5) | 21/30 (0,7000) | 24/30 (0,8000) | 26/30 (0,8667) | 0,7710 | 11/15 & 15/15 |

**Simulasi manfaat pengguna (`results/simulasi_manfaat.csv`, 30 kueri uji; pengguna membaca dari atas sampai kandidat ke-5; [interval Wilson 95%]):**

| Metode | Percobaan pertama | Dalam Top-5 | Target di posisi 2-5 | Tidak ditemukan | Kandidat dibuka (jika ditemukan) |
|--------|-------------------|-------------|----------------------|-----------------|----------------------------------|
| TF-IDF (S3) | 19/30 (63,3%) [46-78%] | 23/30 (76,7%) [59-88%] | 4 | 7 | 1,26 |
| Dense (`all-minilm`) | 20/30 (66,7%) [49-81%] | 22/30 (73,3%) [56-86%] | 2 | 8 | 1,14 |
| Hybrid RRF (`k=60`) | 19/30 (63,3%) [46-78%] | 28/30 (93,3%) [79-98%] | 9 | 2 | 1,71 |
| Hybrid Linear (0,5/0,5) | 21/30 (70,0%) [52-83%] | 26/30 (86,7%) [70-95%] | 5 | 4 | 1,42 |

McNemar exact pada Hit@5 terhadap TF-IDF: Hybrid RRF 5 naik dan 0 turun (p = 0,0625), Hybrid Linear 3 naik dan 0 turun (p = 0,25), Dense 4 naik dan 5 turun (p = 1,0).

**Seleksi fitur pada TF-IDF S3 (`results/seleksi_fitur_tfidf.csv`, 30 kueri uji):**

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

### Temuan Penting

- **Trade-off penolakan:** `rag_gray` paling baik menolak kueri luar katalog (18/20) dan presisinya tinggi saat menjawab (6/7), tetapi menolak keliru 23 dari 30 kueri dalam katalog. `rag_never` menaikkan ketepatan menjadi 13/30 dengan mengorbankan penolakan luar katalog (11/20), dan `llm_only` tidak pernah menolak (0/20).
- **Asal 23 penolakan keliru `rag_gray`:** secara mekanisme 9 ditolak gerbang skor (< 0,13) dan 14 ditolak verifikasi LLM, tetapi akar masalahnya berbeda. 8 berpangkal di retrieval (target di luar Top-3: 6 `vocabulary_mismatch` dan 2 `target_luar_top3`), 6 karena ambang terlalu ketat (target peringkat 1 atau 2 dengan skor di bawah 0,13), dan 9 karena kegagalan LLM (*over-refusal* atau salah pilih kandidat).
- **Penjelasan generatif belum layak:** *grounding* ekstraktif sempurna (9/9), tetapi penjelasan LLM kecil hanya 2/9 yang *grounded*. Untuk keandalan, mode `extractive` lebih aman dipakai untuk bukti.
- **Latensi:** hanya `extractive` yang memenuhi target kurang dari 2 detik. `rag_gray` sekitar 497 kali lebih lambat (10,39 dtk vs 20,91 ms) di CPU lokal.
- **Dense/hybrid:** *hybrid* menaikkan Hit@5 dari 0,7667 menjadi 0,9333 (RRF) dan 0,8667 (Linear). Peningkatan terbesar ada pada kegagalan `vocabulary_mismatch`. *Dense* saja tidak lebih baik dari TF-IDF pada Hit@5 (0,7333 vs 0,7667). Arah peningkatan konsisten (RRF: 5 naik, 0 turun), tetapi belum signifikan pada N = 30 (McNemar exact p = 0,0625).
- **Nilai produk ada pada beberapa kandidat:** Pada Hybrid RRF percobaan pertama tidak naik (19/30, sama dengan TF-IDF) dan seluruh tambahannya (+5) berasal dari posisi 2 sampai 5 (9 kueri dibanding 4). Hybrid Linear menaikkan percobaan pertama (21/30, +2) dan posisi 2 sampai 5 (5 kueri, +1). Pada kedua varian hybrid, 5 sampai 9 target hanya muncul di posisi 2 sampai 5, sehingga menampilkan beberapa kandidat tetap penting.
- **Film saudara:** pada 3 dari 5 kueri `nyata_sulit`, mode `extractive` menjawab film saudara atau film lain (*Avatar*, *Frozen*, *Land of the Lost*), jadi pengguna butuh petunjuk pembeda (tahun rilis, ringkasan alur).
- **Seleksi fitur tidak membantu:** `min_df=2` memangkas fitur 61% (5.988 menjadi 2.323) tetapi menurunkan Hit@5 dari 23 menjadi 20 dan MRR dari 0,7017 menjadi 0,5561, karena kata langka adalah pembeda film. `max_df` tidak berpengaruh sampai nilai agresif karena stopword sudah dibuang di S3. S3 dengan `min_df=1` dipertahankan.

### Catatan dan Keterbatasan

- Audit manual *grounding* (9 jawaban) dan pelabelan kegagalan (26 kasus) dilakukan satu penilai tanpa uji kesepakatan antarpenilai.
- Kueri luar katalog hanya 20 (5 nyata mudah, 5 nyata sulit, 10 fiktif), sehingga persentase perlu dibaca bersama jumlah kasusnya.
- Ambang 0,13 dan 0,20 berasal dari 12 kueri latihan dan tidak diubah. `src/rag.py` final berbeda dari tag `tahap-6` hanya pada perbaikan parser di atas.
- Perbandingan *dense/hybrid* bersifat eksploratif: angkanya dilihat pada 30 kueri yang sama dan belum dikalibrasi ulang ke gerbang penolakan RAG, karena ambang 0,13/0,20 khusus skala skor TF-IDF.
- Latensi diukur di satu mesin (CPU lokal) dan sangat dipengaruhi ukuran model dan pemanasan.
- Simulasi manfaat mengasumsikan pengguna langsung mengenali judul target begitu melihatnya (batas atas) dan belum melibatkan pengguna nyata. Interval Wilson lebar karena hanya 30 kueri.
- Konfigurasi seleksi fitur diuji pada 30 kueri yang sama dengan evaluasi. Karena tidak ada konfigurasi yang mengungguli baseline, tidak ada pemilihan yang bias, tetapi kesimpulannya tetap terbatas pada 30 kueri dan 500 film.

### Keluaran Tahap 7

`dataset/queries_luar_katalog.csv`, `notebooks/06_evaluasi_rag.ipynb`, `notebooks/07_analisis_lanjutan.ipynb`, uji regresi parser di `notebooks/05_rag_pipeline.ipynb`, perbaikan parser `src/rag.py`, serta berkas di `results/`: `eval_metadata_tahap7.json`, `eval_tahap7_dalam_katalog.csv`, `eval_tahap7_luar_katalog.csv`, `ringkasan_evaluasi_dalam_katalog.csv`, `ringkasan_evaluasi_luar_katalog.csv`, `ringkasan_latensi_rag.csv`, `audit_grounding_manual.csv`, `analisis_kegagalan.csv`, `eksplorasi_dense_hybrid.csv`, `eksplorasi_dense_hybrid_detail.csv`, `cache_embed_all_minilm.npz`, `simulasi_manfaat.csv`, dan `seleksi_fitur_tfidf.csv`.

### Rencana Tahap 8

- Aplikasi Streamlit pada repositori produk `cinematch-streamlit-app` yang menampilkan beberapa kandidat (Top-5) beserta tahun rilis, ringkasan alur, skor, dan kata cocok. Tahun rilis diambil dari kolom `release_date` pada `tmdb_5000_movies.csv` ke berkas metadata terpisah agar `dataset/movies_clean.csv` (terkunci SHA-256) tidak berubah.
- Uji pengguna dengan peserta yang berbeda dari penyusun kueri: proporsi peserta yang mengenali judul sasaran pada percobaan pertama dan jumlah kandidat yang dibuka. Kueri peserta juga menjadi data baru untuk memvalidasi Hybrid vs TF-IDF.
- Ekspor model skenario terbaik ke `models/` (`tfidf_vectorizer.pkl`, `tfidf_matrix.pkl`).
- Laporan akhir beserta daftar pustaka lengkap.

---

## Tahap 8: Ekspor Model dan Penyempurnaan Berdasarkan Catatan Dosen

**Tanggal:** 24 Desember 2026  
**Target:** Mengekspor model skenario terbaik dan menyempurnakan hasil tahap sebelumnya berdasarkan catatan dosen atas proposal awal.  
**Status:** Selesai ✅

### Rincian Pekerjaan

1. **Ekspor model (`src/ekspor_model.py`):** Skenario S3 dilatih pada 500 sinopsis lalu disimpan ke `models/tfidf_vectorizer.pkl` dan `models/tfidf_matrix.pkl` (5.988 fitur, matriks 500 x 5.988). Skrip memuat ulang berkas hasil ekspor dan memastikan Hit@5 = 23/30 dan MRR = 0,7017, sama dengan evaluasi Tahap 5. Berkas dibuat dengan scikit-learn 1.9.1.
2. **Metadata tahun rilis (`src/buat_metadata.py`):** Tahun diambil dari kolom `release_date` pada `tmdb_5000_movies.csv` ke `dataset/movies_meta.csv` (`title`, `tahun`). 500 judul cocok seluruhnya, tanpa tahun kosong, rentang 1979 sampai 2016. `dataset/movies_clean.csv` yang terkunci SHA-256 tidak diubah.
3. **Pembaruan tindak lanjut catatan dosen:** Status tiap catatan pada README dan weekly log disesuaikan dengan kondisi terbaru (lihat tabel di bawah).

### Perubahan dari Rencana

- Rencana awal Tahap 8 (pada catatan Tahap 7) memuat aplikasi Streamlit, uji pengguna, ekspor model, dan laporan akhir. Cakupan Tahap 8 dipersempit menjadi ekspor model dan penyempurnaan saja.
- Aplikasi produk tugas akhir dikerjakan terpisah di repositori produk [telisik-ir](https://github.com/ahnafwzz/telisik-ir), bukan sebagai tahap pada repositori riset ini. Uji pengguna dengan peserta nyata belum dilakukan dan menjadi saran pengembangan.

---

## Tahap 9: Pengembangan pribadi aplikasi Streamlit (tampilan pencarian dan dukungan bahasa Indonesia)

**Tanggal:** 27 Desember 2026  
**Target:** Membuat aplikasi Streamlit pribadi yang nyaman dipakai dan bisa dibuka secara online. Aplikasi ini terpisah dari aplikasi produk tugas akhir pada repositori `telisik-ir`.  
**Status:** Selesai ✅

### Rincian Pekerjaan

1. **Tampilan:** Halaman pencarian bertema gelap dengan grid kartu film, filter tahun rilis, detail film, dan footer hak cipta (`app/streamlit_app.py`).
2. **Pencarian:** Memakai mesin TF-IDF skenario S3 dari `src/search.py` tanpa perubahan.
3. **Saran ejaan:** Kueri bahasa Inggris yang salah ketik diberi saran "Mungkin maksudmu".
4. **Bahasa Indonesia (fitur tambahan):** Kueri diterjemahkan lewat Google, dengan MyMemory sebagai cadangan.
5. **Deploy:** Aplikasi dipasang di Streamlit Community Cloud: https://cinematch-ahnaf.streamlit.app

### Catatan

- Pencarian bahasa Indonesia belum dievaluasi; angka evaluasi hanya berlaku untuk kueri bahasa Inggris.
- Saran ejaan belum selalu tepat.

---

## Catatan Dosen atas Proposal Awal dan Tindak Lanjut

| Catatan | Tindak lanjut | Status |
|---------|---------------|--------|
| Kekurangan produk: satu deskripsi bisa cocok dengan beberapa film, pengguna perlu petunjuk pembeda untuk memilih judul yang benar | Sistem riset sudah mengembalikan Top-5 dengan skor, kata cocok, dan kalimat bukti. Analisis Tahap 7 menunjukkan target sering berada di posisi 2 sampai 5 dan film saudara mudah tertukar. Metadata tahun rilis disiapkan pada Tahap 8. | Sebagian; tahun rilis dan ringkasan alur ditampilkan di tiap kandidat pada aplikasi produk ([telisik-ir](https://github.com/ahnafwzz/telisik-ir)) |
| Kekurangan riset STKI: 500 baris pertama dan kueri dari satu penyusun membatasi keragaman, temuan belum mewakili seluruh katalog | Tetap dicatat sebagai keterbatasan. Ditambahkan 20 kueri luar katalog, interval Wilson, dan uji signifikansi untuk membaca angka dengan hati-hati. | Dicatat sebagai keterbatasan; kueri dari peserta lain belum dikumpulkan |
| Saran penerapan: uji dengan peserta selain penyusun kueri, tampilkan beberapa kandidat beserta tahun dan ringkasan alur | Kandidat beserta tahun dan ringkasan alur ditampilkan pada aplikasi produk. Uji dengan peserta selain penyusun kueri belum dilakukan. | Pada aplikasi produk; uji dengan peserta menjadi saran pengembangan |
| Cara mengukur manfaat: proporsi penonton yang mengenali judul pada percobaan pertama dan jumlah kandidat yang dibuka | Disimulasikan pada `notebooks/07_analisis_lanjutan.ipynb` (batas atas). Belum diukur dengan peserta nyata. | Hanya simulasi (batas atas); pengukuran dengan peserta nyata menjadi saran pengembangan |

---

## Catatan Perubahan Arah (Penyesuaian ke Arsitektur RAG)

- Mengacu pada arahan dosen dan materi praktikum RAG (P10-P11), CineMatch dikembangkan dari pencarian leksikal murni menjadi alur RAG tanpa mengulang komponen yang sudah dibangun.
- **Tahap 1-5** dipertahankan sebagai komponen **Retrieval** (TF-IDF + cosine similarity, skenario terbaik S3). Pada S3 Hit@5 dan Hit@10 sama (0,7667), sehingga k = 5 dipakai sebagai jumlah sinopsis konteks.
- **Tahap 6-9** disesuaikan: modul augmentasi, jawaban, dan gerbang penolakan (Tahap 6, selesai), evaluasi RAG pada kueri di dalam dan di luar katalog serta analisis kegagalan (Tahap 7, selesai), ekspor model dan penyempurnaan (Tahap 8, selesai), lalu pengembangan pribadi aplikasi Streamlit (Tahap 9, direncanakan). Aplikasi produk tugas akhir berada di repositori terpisah `telisik-ir`. Penggunaan LLM (Ollama) bersifat opsional, mengikuti materi praktikum.
