import re
import time

import requests

try:
    from src.preprocess import preprocess_text
except ImportError:
    from preprocess import preprocess_text

REFUSAL_PREFIX = "TIDAK DITEMUKAN DI KATALOG:"
MODE = ("rag", "extractive", "llm_only")

SYSTEM_PROMPT_SELECT = """You are CineMatch, a movie identification assistant.
You receive up to 3 candidate movies ranked by lexical relevance ([1] is the strongest match) and a user's paraphrased plot description (without character names).
Check candidate [1] carefully first, then [2] and [3]. Pick the single candidate whose core plot best matches the user's description, and write a brief explanation in Indonesian.

Reply strictly in 2 lines (no markdown):
CANDIDATE: [number] <exact title>
EXPLANATION_ID: <1-2 concise sentences in Indonesian citing [number]>"""

SYSTEM_PROMPT_VERIFY = """Compare the User Plot with the Candidate Synopsis.
Decide whether they tell the SAME movie story or DIFFERENT movie stories.

Reply strictly in 3 lines (no markdown):
COMPARE: <1 short sentence stating the main plot of each>
VERDICT: SAME or DIFFERENT
REASON_ID: <1 concise sentence in Indonesian>

Example 1:
User Plot: "A ramen chef in Tokyo tries to save his family noodle shop from bankruptcy."
Candidate Movie: Mountain Blade
Candidate Synopsis: "In feudal Japan, a wandering samurai defends a remote mountain village from bandits."
Response:
COMPARE: User plot is about a modern chef saving a noodle shop, while Mountain Blade is about a feudal samurai fighting bandits.
VERDICT: DIFFERENT
REASON_ID: Kedua cerita berbeda meskipun sama-sama berlatar di Jepang.

Example 2:
User Plot: "A young baker finds a magic oven that makes bread and cakes come alive."
Candidate Movie: The Living Loaf
Candidate Synopsis: "Teenager Leo discovers an enchanted bakery oven that brings pastries to life."
Response:
COMPARE: Both describe a young baker discovering a magical oven that brings baked goods to life.
VERDICT: SAME
REASON_ID: Alur utamanya sama tentang pembuat roti muda dan oven ajaib yang menghidupkan kue."""

SYSTEM_PROMPT_LLM_ONLY = """You are a movie expert. Based on the user's plot description, identify the single most likely movie.

Reply strictly in 2 lines (no markdown):
TITLE: <exact English movie title>
EXPLANATION_ID: <1-2 concise sentences in Indonesian>"""


def normalisasi_judul(judul):
    return re.sub(r"[^a-z0-9]", "", str(judul).lower())


def judul_cocok(a, b):
    if not a or not b:
        return False
    return normalisasi_judul(a) == normalisasi_judul(b)


def build_rag_prompt(query, results):
    blok = []
    for item in results:
        kata = ", ".join(item.get("matched_terms", [])) or "-"
        blok.append(
            f"[{item['rank']}] Title: {item['title']} | Matched keywords: {kata} | Synopsis: {item['overview']}"
        )
    return "Candidates:\n" + "\n".join(blok) + f"\n\nUser plot: \"{query}\"\nResponse:"


def build_verify_prompt(query, candidate):
    return (
        f"User Plot: \"{query}\"\n"
        f"Candidate Movie: {candidate['title']}\n"
        f"Candidate Synopsis: \"{candidate['overview']}\"\n"
        "Response:"
    )


def ollama_tersedia(model="qwen2.5:1.5b", ollama_url="http://localhost:11434"):
    try:
        resp = requests.get(f"{ollama_url.rstrip('/')}/api/tags", timeout=3)
        resp.raise_for_status()
        daftar = [m.get("name", "") for m in resp.json().get("models", [])]
    except (requests.RequestException, ValueError):
        return False
    return any(nama == model or nama.split(":")[0] == model for nama in daftar)


def call_ollama(
    prompt,
    system_prompt,
    model="qwen2.5:1.5b",
    ollama_url="http://localhost:11434",
    timeout=120,
    num_predict=150,
):
    url = f"{ollama_url.rstrip('/')}/api/generate"
    payload = {
        "model": model,
        "system": system_prompt,
        "prompt": prompt,
        "stream": False,
        "keep_alive": "10m",
        "options": {"temperature": 0.0, "num_ctx": 2048, "num_predict": num_predict},
    }
    try:
        resp = requests.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Gagal menghubungi Ollama di {url}. Pastikan Ollama aktif dan model '{model}' sudah diunduh."
        ) from exc
    return resp.json().get("response", "").strip()


def _bersihkan(teks):
    return re.sub(r"[*`]|(?<!\w)_|_(?!\w)", "", teks)


def _parse_select_response(raw_text, candidates):
    clean = _bersihkan(raw_text)
    m_cand = re.search(r"CANDIDATE:\s*(.+)", clean, flags=re.IGNORECASE)
    m_exp = re.search(r"EXPLANATION_ID:\s*(.+)", clean, flags=re.IGNORECASE | re.DOTALL)

    baris = m_cand.group(1).strip().strip('"').strip("'").strip() if m_cand else ""
    penjelasan = m_exp.group(1).strip() if m_exp else ""

    by_rank = {item["rank"]: item for item in candidates}
    by_title = {item["title"].lower(): item for item in candidates}

    if baris.lower() in by_title:
        return by_title[baris.lower()], penjelasan

    m_num = re.match(r"\[?(\d+)\]?[\s:.)-]*(.*)", baris)
    if not m_num:
        return None, penjelasan

    nomor = int(m_num.group(1))
    judul = m_num.group(2).strip().strip('"').strip("'").strip()
    if judul.lower() in by_title:
        return by_title[judul.lower()], penjelasan
    return by_rank.get(nomor), penjelasan


def _parse_verify_response(raw_text):
    clean = _bersihkan(raw_text)
    m_ver = re.search(r"VERDICT:\s*(SAME|DIFFERENT|SAMA|BERBEDA)", clean, flags=re.IGNORECASE)
    m_rea = re.search(r"REASON_ID:\s*(.+)", clean, flags=re.IGNORECASE | re.DOTALL)

    verdict = m_ver.group(1).upper() if m_ver else "DIFFERENT"
    sama = verdict in ("SAME", "SAMA")
    default_alasan = "" if sama else "Alur cerita tidak sesuai dengan sinopsis kandidat."
    alasan = m_rea.group(1).strip() if m_rea else default_alasan
    return sama, alasan


def _parse_llm_only_response(raw_text):
    clean = _bersihkan(raw_text)
    m_title = re.search(r"TITLE:\s*(.+)", clean, flags=re.IGNORECASE)
    m_exp = re.search(r"EXPLANATION_ID:\s*(.+)", clean, flags=re.IGNORECASE | re.DOTALL)

    judul = m_title.group(1).strip() if m_title else ""
    if not judul:
        m_kutip = re.search(r'"([^"]+)"', clean)
        judul = m_kutip.group(1).strip() if m_kutip else ""
    judul = re.sub(r"\s*\(\d{4}\)\s*$", "", judul).strip().strip('"').strip("'").strip()
    return (judul or None), (m_exp.group(1).strip() if m_exp else "")


def pilih_kalimat_bukti(query, overview, maks=2):
    kalimat = [k.strip() for k in re.split(r"(?<=[.!?])\s+", overview) if k.strip()]
    if len(kalimat) <= 1:
        return kalimat

    kata_query = set(preprocess_text(query, "S3").split())
    tumpang = [len(kata_query & set(preprocess_text(k, "S3").split())) for k in kalimat]
    urutan = sorted(range(len(kalimat)), key=lambda i: (-tumpang[i], i))
    terpilih = [i for i in urutan if tumpang[i] > 0][:maks]
    if not terpilih:
        return kalimat[:1]
    return [kalimat[i] for i in sorted(terpilih)]


class CineMatchRAG:
    """Pipeline RAG: Retrieval TF-IDF, gerbang 3 zona, lalu jawaban ekstraktif atau Ollama."""

    def __init__(
        self,
        engine,
        top_k=5,
        llm_top_k=3,
        score_threshold=0.13,
        high_threshold=0.20,
        model="qwen2.5:1.5b",
        ollama_url="http://localhost:11434",
        verify="gray",
    ):
        if verify not in ("gray", "always", "never"):
            raise ValueError("verify harus 'gray', 'always', atau 'never'")
        if llm_top_k > top_k:
            raise ValueError("llm_top_k tidak boleh lebih besar dari top_k")
        if score_threshold > high_threshold:
            raise ValueError("score_threshold tidak boleh lebih besar dari high_threshold")
        self.engine = engine
        self.top_k = top_k
        self.llm_top_k = llm_top_k
        self.score_threshold = score_threshold
        self.high_threshold = high_threshold
        self.model = model
        self.ollama_url = ollama_url
        self.verify = verify

    def warm_up(self):
        mulai = time.perf_counter()
        call_ollama("Reply with OK.", "You are a test assistant.", model=self.model,
                    ollama_url=self.ollama_url, num_predict=2)
        return round(time.perf_counter() - mulai, 2)

    def _panggil(self, stat, prompt, system_prompt, num_predict):
        mulai = time.perf_counter()
        teks = call_ollama(prompt=prompt, system_prompt=system_prompt, model=self.model,
                           ollama_url=self.ollama_url, num_predict=num_predict)
        stat["ms"] += (time.perf_counter() - mulai) * 1000
        stat["n"] += 1
        return teks

    def _paket(self, mode, start, stat, retrieval_ms, top_score, answer, sources, abstained=False,
               reason=None, predicted=None, cited_rank=None, llm_candidate=None,
               explanation="", evidence=None):
        return {
            "mode": mode,
            "abstained": abstained,
            "abstain_reason": reason,
            "top_score": None if top_score is None else round(top_score, 4),
            "predicted_title": predicted,
            "cited_rank": cited_rank,
            "llm_candidate": llm_candidate,
            "explanation": explanation,
            "evidence": evidence or [],
            "answer": answer,
            "sources": sources,
            "elapsed_ms": round((time.perf_counter() - start) * 1000, 2),
            "retrieval_ms": round(retrieval_ms, 2),
            "llm_ms": round(stat["ms"], 2),
            "llm_calls": stat["n"],
        }

    def answer(self, query, mode="rag"):
        if mode not in MODE:
            raise ValueError("mode harus 'rag', 'extractive', atau 'llm_only'")

        start = time.perf_counter()
        stat = {"ms": 0.0, "n": 0}

        if mode == "llm_only":
            raw = self._panggil(stat, f"Plot description:\n\"{query}\"", SYSTEM_PROMPT_LLM_ONLY, 100)
            judul, penjelasan = _parse_llm_only_response(raw)
            return self._paket(mode, start, stat, 0.0, None, raw, [], predicted=judul,
                               explanation=penjelasan)

        results = self.engine.search(query, top_k=self.top_k)["results"]
        retrieval_ms = (time.perf_counter() - start) * 1000
        top_score = results[0]["score"] if results else 0.0

        if not results or top_score < self.score_threshold:
            alasan = (
                "Tidak ada kata kunci yang cocok di katalog (skor 0.0000)."
                if not results
                else f"Skor kemiripan tertinggi ({top_score:.4f}) di bawah ambang batas ({self.score_threshold:.4f})."
            )
            teks = f"{REFUSAL_PREFIX} {alasan} Film kemungkinan tidak ada dalam katalog 500 film CineMatch."
            return self._paket(mode, start, stat, retrieval_ms, top_score, teks, results,
                               abstained=True, reason="low_retrieval_score")

        if mode == "extractive":
            top = results[0]
            bukti = pilih_kalimat_bukti(query, top["overview"])
            kata = ", ".join(top["matched_terms"]) or "-"
            teks = (
                f"Kandidat terkuat di katalog adalah **{top['title']}** [1] "
                f"(skor cosine {top['score']:.4f}; kata cocok: {kata}).\n"
                f"Kalimat bukti: {' '.join(bukti)}"
            )
            return self._paket(mode, start, stat, retrieval_ms, top_score, teks, results,
                               predicted=top["title"], cited_rank=1, llm_candidate=top["title"],
                               evidence=bukti)

        kandidat = results[: self.llm_top_k]
        raw = self._panggil(stat, build_rag_prompt(query, kandidat), SYSTEM_PROMPT_SELECT, 120)
        chosen, penjelasan = _parse_select_response(raw, kandidat)

        if chosen is None:
            teks = f"{REFUSAL_PREFIX} Model tidak merujuk judul yang valid dari daftar kandidat katalog."
            return self._paket(mode, start, stat, retrieval_ms, top_score, teks, results,
                               abstained=True, reason="llm_out_of_context_title")

        perlu_verifikasi = self.verify == "always" or (
            self.verify == "gray" and top_score < self.high_threshold
        )
        if perlu_verifikasi:
            verify_raw = self._panggil(stat, build_verify_prompt(query, chosen), SYSTEM_PROMPT_VERIFY, 110)
            sama, alasan = _parse_verify_response(verify_raw)
            if not sama:
                teks = f"{REFUSAL_PREFIX} {alasan}"
                return self._paket(mode, start, stat, retrieval_ms, top_score, teks, results,
                                   abstained=True, reason="llm_context_mismatch",
                                   llm_candidate=chosen["title"])
            penjelasan = penjelasan or alasan

        bukti = pilih_kalimat_bukti(query, chosen["overview"])
        teks = f"**{chosen['title']}** [{chosen['rank']}]\n{penjelasan}".strip()
        return self._paket(mode, start, stat, retrieval_ms, top_score, teks, results,
                           predicted=chosen["title"], cited_rank=chosen["rank"],
                           llm_candidate=chosen["title"], explanation=penjelasan, evidence=bukti)
