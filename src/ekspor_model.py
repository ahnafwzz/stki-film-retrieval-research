import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.append(str(RAIZ))

from src.search import CineMatchEngine

MODELS_DIR = RAIZ / "models"
MODELS_DIR.mkdir(exist_ok=True)

df_movies = pd.read_csv(RAIZ / "dataset" / "movies_clean.csv")
df_queries = pd.read_csv(RAIZ / "dataset" / "queries.csv")

mesin = CineMatchEngine(scenario="S3").fit(df_movies)
joblib.dump(mesin.vectorizer, MODELS_DIR / "tfidf_vectorizer.pkl")
joblib.dump(mesin.tfidf_matrix, MODELS_DIR / "tfidf_matrix.pkl")

dimuat = CineMatchEngine(scenario="S3")
dimuat.vectorizer = joblib.load(MODELS_DIR / "tfidf_vectorizer.pkl")
dimuat.tfidf_matrix = joblib.load(MODELS_DIR / "tfidf_matrix.pkl")
dimuat.df = df_movies.copy()

peringkat = np.array([
    dimuat.get_target_rank(baris["query"], baris["target_title"])["rank"]
    for _, baris in df_queries.iterrows()
])
hit5 = int((peringkat <= 5).sum())
mrr = float(np.mean(1 / peringkat))

print("Fitur:", len(dimuat.vectorizer.vocabulary_), "| matriks:", dimuat.tfidf_matrix.shape)
print(f"Model hasil ekspor: Hit@5 = {hit5}/30, MRR = {mrr:.4f}")
assert hit5 == 23 and round(mrr, 4) == 0.7017, "Hasil tidak sama dengan evaluasi Tahap 5"
print("Cocok dengan evaluasi Tahap 5 (23/30, 0,7017).")
