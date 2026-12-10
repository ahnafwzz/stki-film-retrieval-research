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
| 6 | Augmentation, jawaban, dan gerbang penolakan (`src/rag.py`) | 6 Des 2026 | Selesai ✅ |
| 7 | Evaluasi RAG (kueri luar katalog, penolakan) dan analisis kegagalan | - | Belum |
| 8 | Aplikasi Streamlit (repo produk), ekspor model, dan laporan akhir | - | Belum |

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

- Ambang berasal dari 12 kueri latihan (masing-masing 6), sehingga rapuh. Setelah tahap ini ambang, prompt, dan konfigurasi `src/rag.py` dikunci dan tidak diubah setelah melihat hasil uji.
- Model `qwen2.5:1.5b` berukuran kecil, sehingga verifikasi 1-lawan-1 bisa keliru dan hasil kalibrasi tidak dapat digeneralisasi.
- Pembangkitan jawaban dengan LLM bersifat opsional. Mode `extractive` tidak membutuhkan LLM.
- Format prompt pembanding `llm_only` ditetapkan sebelum evaluasi uji.

### Rencana Tahap 7

- Mengevaluasi `extractive`, `rag`, dan `llm_only` pada 30 kueri uji dan kueri luar katalog (`dataset/queries_luar_katalog.csv`, dikunci sebelum dijalankan): ketepatan judul, penolakan yang benar, penolakan yang keliru, dan waktu respons.
- Membedah penyebab kegagalan ke dalam kategori (`results/analisis_kegagalan.csv`).

---

## Catatan Perubahan Arah (Penyesuaian ke Arsitektur RAG)

- Mengacu pada arahan dosen dan materi praktikum RAG (P10-P11), CineMatch dikembangkan dari pencarian leksikal murni menjadi alur RAG tanpa mengulang komponen yang sudah dibangun.
- **Tahap 1-5** dipertahankan sebagai komponen **Retrieval** (TF-IDF + cosine similarity, skenario terbaik S3). Pada S3 Hit@5 dan Hit@10 sama (0,7667), sehingga k = 5 dipakai sebagai jumlah sinopsis konteks.
- **Tahap 6-8** disesuaikan: modul augmentasi, jawaban, dan gerbang penolakan (Tahap 6, selesai), evaluasi RAG pada kueri di dalam dan di luar katalog serta analisis kegagalan (Tahap 7), lalu aplikasi Streamlit dan laporan akhir (Tahap 8). Penggunaan LLM (Ollama) bersifat opsional, mengikuti materi praktikum.
