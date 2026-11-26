import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from src.preprocess import preprocess_text, stemmer
except ImportError:
    from preprocess import preprocess_text, stemmer

SKENARIO = ("S1", "S2", "S3", "S4")


class CineMatchEngine:
    """Mesin pencarian film dengan TF-IDF dan cosine similarity.

    S1 hanya memakai tokenisasi dasar (huruf besar/kecil dibedakan). S2 sampai S4
    sudah dibersihkan oleh preprocess_text, jadi vectorizer tidak mengubah huruf lagi.
    """

    def __init__(self, scenario="S4"):
        if scenario not in SKENARIO:
            raise ValueError("scenario harus S1, S2, S3, atau S4")
        self.scenario = scenario
        self.vectorizer = TfidfVectorizer(
            min_df=1,
            norm="l2",
            lowercase=False,
            token_pattern=r"(?u)\b\w+\b",
        )
        self.tfidf_matrix = None
        self.df = None

    def fit(self, df):
        if not {"title", "overview"}.issubset(df.columns):
            raise ValueError("df harus punya kolom title dan overview")
        self.df = df.reset_index(drop=True).copy()
        docs = [preprocess_text(teks, self.scenario) for teks in self.df["overview"]]
        self.df["processed_overview"] = docs
        self.tfidf_matrix = self.vectorizer.fit_transform(docs)
        return self

    def _score(self, query):
        query_vec = self.vectorizer.transform([preprocess_text(query, self.scenario)])
        sims = cosine_similarity(query_vec, self.tfidf_matrix).ravel()
        return query_vec, sims

    def _stem_to_original(self, raw_text):
        peta = {}
        for kata in preprocess_text(raw_text, "S2").split():
            peta.setdefault(stemmer.stem(kata), kata)
        return peta

    def _matched_terms(self, query_vec, doc_idx, top_n=8):
        contrib = query_vec.multiply(self.tfidf_matrix[doc_idx]).tocsr()
        if contrib.nnz == 0:
            return []

        names = self.vectorizer.get_feature_names_out()
        order = np.argsort(contrib.data)[::-1][:top_n]
        terms = [names[contrib.indices[i]] for i in order]

        if self.scenario == "S4":
            peta = self._stem_to_original(self.df.loc[doc_idx, "overview"])
            terms = [peta.get(t, t) for t in terms]
        return terms

    def search(self, query, top_k=5):
        start = time.perf_counter()
        query_vec, sims = self._score(query)

        urutan = np.lexsort((np.arange(len(sims)), -sims))[:top_k]
        results = []
        for idx in urutan:
            if sims[idx] <= 0:
                break
            results.append(
                {
                    "rank": len(results) + 1,
                    "title": self.df.loc[idx, "title"],
                    "score": float(sims[idx]),
                    "matched_terms": self._matched_terms(query_vec, idx),
                    "overview": self.df.loc[idx, "overview"],
                }
            )

        elapsed_ms = (time.perf_counter() - start) * 1000
        return {
            "scenario": self.scenario,
            "elapsed_ms": round(elapsed_ms, 2),
            "results": results,
        }

    def get_target_rank(self, query, target_title):
        """Peringkat film target (1 sampai N). Jika skornya sama dengan film lain,
        target ditaruh di bawah film-film itu agar hasil tidak bergantung urutan data."""
        idx_target = self.df.index[self.df["title"] == target_title]
        if len(idx_target) == 0:
            raise ValueError(f"Film target tidak ditemukan: {target_title}")

        _, sims = self._score(query)
        score = float(sims[idx_target[0]])
        return {"rank": int((sims >= score).sum()), "score": score}
