# Weekly Log Progres Tugas Akhir STKI

Catatan progres proyek CineMatch per tahap. Setiap tahap diberi tanggal dan dikerjakan dengan commit tersendiri di repositori ini.

## Ringkasan Tahap

| Tahap | Kegiatan | Tanggal | Status |
|-------|----------|---------|--------|
| 1 | Inisiasi proyek, dataset, dan EDA | 15 Okt 2026 | Selesai ✅ |
| 2 | Modul `preprocess.py` (S1 sampai S4) | 22 Okt 2026 | Selesai ✅ |
| 3 | Pemilihan 30 film target dan penulisan 30 kueri uji | 19 Nov 2026 | Selesai ✅ |
| 4 | TF-IDF, cosine similarity, dan fungsi ranking | 26 Nov 2026 | Selesai ✅ |
| 5 | Eksperimen S1 sampai S4 (Hit Rate@5 dan MRR) | - | Belum |
| 6 | Analisis kegagalan dan ekspor model | - | Belum |
| 7 | Aplikasi Streamlit (repo produk) | - | Belum |
| 8 | Laporan akhir dan persiapan demo | - | Belum |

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
- Sinopsis yang pendek membatasi informasi yang bisa dicocokkan dan dicatat sebagai salah satu kategori penyebab kegagalan pada analisis di Tahap 6.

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