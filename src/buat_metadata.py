from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
SUMBER = RAIZ / "dataset" / "tmdb_5000_movies.csv"
TUJUAN = RAIZ / "dataset" / "movies_meta.csv"

df_clean = pd.read_csv(RAIZ / "dataset" / "movies_clean.csv")
df_asli = pd.read_csv(SUMBER, usecols=["title", "release_date"])

df_asli["tahun"] = pd.to_datetime(df_asli["release_date"], errors="coerce").dt.year
df_asli = df_asli.drop_duplicates(subset="title", keep="first")

df_meta = df_clean[["title"]].merge(df_asli[["title", "tahun"]], on="title", how="left")
df_meta["tahun"] = df_meta["tahun"].astype("Int64")

print("Baris:", len(df_meta), "| tahun kosong:", int(df_meta["tahun"].isna().sum()))
assert len(df_meta) == len(df_clean), "Jumlah baris berubah setelah merge"
assert (df_meta["title"].values == df_clean["title"].values).all(), "Urutan judul berubah"

df_meta.to_csv(TUJUAN, index=False, encoding="utf-8")
print("Tersimpan:", TUJUAN)
