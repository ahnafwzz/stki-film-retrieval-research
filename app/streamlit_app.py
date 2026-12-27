import difflib
import html
import re
import sys
import zlib
from pathlib import Path

import pandas as pd
import streamlit as st
from deep_translator import GoogleTranslator, MyMemoryTranslator
from spellchecker import SpellChecker

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocess import stemmer, stop_words  # noqa: E402
from src.search import CineMatchEngine  # noqa: E402

# ambang sama dengan yang dipakai saat evaluasi
AMBANG_TINGGI, AMBANG_SEDANG = 0.20, 0.13
KOLOM = 5
CONTOH = [
    "a marine sent to a distant moon joins the native people",
    "a rat who dreams of becoming a chef in Paris",
    "a thief who steals secrets by entering dreams",
]

st.set_page_config(page_title="CineMatch", page_icon="🎬", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1200px; padding-top: 3rem;}
.poster {aspect-ratio: 3/4; border-radius: 6px; padding: 14px; display: flex;
  flex-direction: column; justify-content: flex-end; color: #fff;}
.poster b {font-size: 1.15rem; line-height: 1.25;}
.poster span {font-size: .85rem; opacity: .8;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def muat():
    df = pd.read_csv(ROOT / "dataset" / "movies_clean.csv")
    meta = pd.read_csv(ROOT / "dataset" / "movies_meta.csv")
    tahun = dict(zip(meta["title"], meta["tahun"]))
    return CineMatchEngine("S3").fit(df), df, tahun


@st.cache_data
def kosakata():
    teks = " ".join(muat()[1]["overview"]).lower()
    return sorted(set(re.findall(r"[a-z]{3,}", teks)))


def saran_ejaan(teks):
    """Ganti kata yang tidak ada di sinopsis dengan kata paling mirip."""
    kata_kata = kosakata()
    kamus = SpellChecker()
    dikenal = {stemmer.stem(k) for k in kata_kata}

    def ganti(m):
        kata = m.group()
        kecil = kata.lower()
        if len(kecil) < 4 or kecil in stop_words or stemmer.stem(kecil) in dikenal or kecil in kamus:
            return kata
        mirip = difflib.get_close_matches(kecil, kata_kata, n=1, cutoff=0.8)
        return mirip[0] if mirip else kamus.correction(kecil) or kata

    return re.sub(r"[A-Za-z]+", ganti, teks)


def footer():
    st.divider()
    st.caption("© 2026 Ahnaf Fawwaz Arjanta. Data film: TMDB 5000 Movie Dataset.  \n"
               "[GitHub](https://github.com/ahnafwzz) | "
               "[LinkedIn](https://www.linkedin.com/in/ahnaffawwaz/)")


def poster(judul, tahun):
    warna = zlib.crc32(judul.encode()) % 360
    st.markdown(
        f'<div class="poster" style="background:linear-gradient(165deg,'
        f'hsl({warna},45%,38%),hsl({(warna + 40) % 360},55%,12%))">'
        f"<b>{html.escape(judul)}</b><span>{tahun}</span></div>",
        unsafe_allow_html=True,
    )


@st.dialog("Detail film", width="large")
def detail(film, tahun):
    st.subheader(f"{film['title']} ({tahun})")
    if "score" in film:
        skor = film["score"]
        tingkat = ("tinggi" if skor >= AMBANG_TINGGI
                   else "sedang" if skor >= AMBANG_SEDANG else "rendah")
        st.write(f"Kecocokan {tingkat}, skor {skor:.3f}")
        st.write("Kata yang cocok: " + ", ".join(film["matched_terms"]))
    st.write(film["overview"])


def grid(daftar, tahun, awalan):
    for i in range(0, len(daftar), KOLOM):
        for kolom, film in zip(st.columns(KOLOM), daftar[i:i + KOLOM]):
            with kolom:
                th = tahun.get(film["title"], "")
                poster(film["title"], th)
                if st.button("Lihat detail", key=f"{awalan}-{film['title']}"):
                    detail(film, th)


def isi_contoh(teks):
    st.session_state.bahasa = "Inggris"
    st.session_state.kueri = teks


@st.cache_data(show_spinner="Menerjemahkan...")
def terjemahkan(teks):
    try:
        hasil = GoogleTranslator(source="id", target="en").translate(teks)
    except Exception:
        # Google sering menolak (TooManyRequests), pakai cadangan
        hasil = MyMemoryTranslator(source="id-ID", target="en-US").translate(teks)
    if not hasil:
        # jangan sampai hasil kosong tersimpan di cache
        raise ValueError("terjemahan kosong")
    return hasil


mesin, df, tahun = muat()

st.title("CineMatch")
bahasa = st.radio("Bahasa cerita", ["Inggris", "Indonesia"], key="bahasa", horizontal=True)
contoh = ("seekor ikan badut mencari anaknya di lautan" if bahasa == "Indonesia"
          else "a clown fish searches the ocean for his son")
kueri = st.text_input("Ceritakan film yang kamu ingat", key="kueri",
                      placeholder=f"contoh: {contoh}")
rentang = st.slider("Tahun rilis", min(tahun.values()), max(tahun.values()),
                    (min(tahun.values()), max(tahun.values())))


def lolos(judul):
    return rentang[0] <= tahun.get(judul, 0) <= rentang[1]


teks_cari = kueri.strip()
if teks_cari and bahasa == "Indonesia":
    try:
        teks_cari = terjemahkan(teks_cari)
        st.caption(f"Dicari sebagai: {teks_cari}")
    except Exception as e:
        st.error("Terjemahan sedang gagal. Coba lagi, atau pilih Inggris dan tulis ceritanya dalam bahasa Inggris.")
        st.caption(f"Penyebab: {type(e).__name__}: {e}")
        footer()
        st.stop()

if teks_cari and bahasa == "Inggris":
    saran = saran_ejaan(teks_cari)
    if saran != teks_cari:
        st.button(f"Mungkin maksudmu: {saran}", on_click=isi_contoh, args=(saran,))

if teks_cari:
    # ambil semua hasil dulu, lalu disaring tahun
    hasil = mesin.search(teks_cari, top_k=len(df))["results"]
    hasil = [f for f in hasil if lolos(f["title"])][:12]
    if not hasil:
        st.info("Tidak ada yang cocok. Coba tambahkan detail alur atau lebarkan rentang tahun.")
    else:
        if hasil[0]["score"] < AMBANG_SEDANG:
            st.warning("Kecocokannya lemah. Film yang kamu cari mungkin tidak ada di katalog.")
        st.subheader("Paling mendekati ceritamu")
        grid(hasil, tahun, "hasil")
else:
    for kolom, teks in zip(st.columns(len(CONTOH)), CONTOH):
        kolom.button(teks, on_click=isi_contoh, args=(teks,))
    st.subheader("Jelajahi katalog")
    katalog = [f for f in df.to_dict("records") if lolos(f["title"])]
    grid(katalog[:12], tahun, "katalog")

footer()
