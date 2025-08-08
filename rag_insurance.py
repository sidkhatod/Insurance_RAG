# rag_insurance.py
# pip install sentence-transformers faiss-cpu pypdf requests

import os, io, json, math, time, re, tempfile
import requests
from typing import List, Dict, Tuple
from sentence_transformers import SentenceTransformer
import faiss
from pypdf import PdfReader

# --- at top of file ---
import os, requests

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODEL = os.getenv("MODEL", "deepseek/deepseek-chat")  # pick any model available on OpenRouter

def llm_answer(context: str, question: str) -> str:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENROUTER_API_KEY in your environment.")

    system = (
        "You are a careful insurance policy assistant. "
        "Answer ONLY from the provided policy context. "
        "If not found, say you cannot find it in the policy. "
        "Return one short sentence. Indicate coverage Yes/No/Partial and cite [PAGE X] if present."
    )
    user = (
        f"Policy context (verbatim excerpts):\n{context}\n\n"
        f"Question: {question}\n\n"
        'Required format: "Coverage: <Yes/No/Partial>. <concise rationale>. <citations like [PAGE X]>"'
    )

    payload = {
        "model": OPENROUTER_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.0,
        "max_tokens": 300,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        # Optional but recommended:
        "HTTP-Referer": "https://colab.research.google.com/",
        "X-Title": "RAG Insurance",
    }
    resp = requests.post(OPENROUTER_API_URL, headers=headers, json=payload, timeout=60)
    try:
        resp.raise_for_status()
    except requests.HTTPError:
        raise RuntimeError(f"OpenRouter error {resp.status_code}: {resp.text[:500]}")
    data = resp.json()
    return data["choices"][0]["message"]["content"].strip()


# ---------- PDF -> text ----------
def fetch_pdf_text(url: str) -> str:
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    with io.BytesIO(r.content) as f:
        reader = PdfReader(f)
        pages = []
        for i, p in enumerate(reader.pages):
            try:
                pages.append(p.extract_text() or "")
            except Exception:
                pages.append("")
        text = "\n\n".join(f"[PAGE {i+1}]\n{t}" for i, t in enumerate(pages))
    if not text.strip():
        raise RuntimeError("Could not extract text from the PDF.")
    return text

# ---------- chunking ----------
def chunk_text(txt: str, chunk_chars: int = 1200, overlap: int = 200) -> List[str]:
    txt = re.sub(r"[ \t]+", " ", txt)
    pieces = []
    i = 0
    n = len(txt)
    while i < n:
        j = min(i + chunk_chars, n)
        # try to end on a sentence boundary
        k = txt.rfind(". ", i, j)
        if k == -1 or j == n:
            k = j
        else:
            k += 1
        pieces.append(txt[i:k].strip())
        i = max(k - overlap, i + 1)
    return [p for p in pieces if p]

# ---------- embed & index ----------
def build_index(chunks: List[str]):
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    embeddings = model.encode(chunks, convert_to_numpy=True, normalize_embeddings=True)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index, embeddings, model

def search(query: str, index, model, chunks: List[str], k: int = 6) -> List[Tuple[int, float]]:
    qv = model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    scores, ids = index.search(qv, k)
    return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]

# ---------- LLM call (DeepSeek) ----------
# def llm_answer(context: str, question: str) -> str:
#     if not DEEPSEEK_API_KEY:
#         raise RuntimeError("Set DEEPSEEK_API_KEY in your environment.")
#     system = (
#         "You are a careful insurance policy assistant. "
#         "Answer ONLY from the provided policy context. "
#         "When unsure, say you cannot find it in the policy. "
#         "Return a short, complete sentence that directly answers the question. "
#         "Indicate coverage as Yes/No/Partial and cite page numbers if present."
#     )
#     user = (
#         f"Policy context (verbatim excerpts):\n{context}\n\n"
#         f"Question: {question}\n\n"
#         "Required output format (one sentence, <=80 words): "
#         "\"Coverage: <Yes/No/Partial>. <concise rationale>. <citations like [PAGE X]>\""
#     )
#     payload = {
#         "model": DEEPSEEK_MODEL,
#         "messages": [
#             {"role": "system", "content": system},
#             {"role": "user", "content": user},
#         ],
#         "temperature": 0.0,
#         "max_tokens": 300,
#     }
#     headers = {
#         "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
#         "Content-Type": "application/json",
#     }
#     resp = requests.post(DEEPSEEK_CHAT_URL, headers=headers, json=payload, timeout=60)
#     resp.raise_for_status()
#     data = resp.json()
#     return data["choices"][0]["message"]["content"].strip()

# ---------- glue ----------
def make_context(chunks: List[str], hits: List[Tuple[int, float]], max_chars: int = 2400) -> str:
    # order by score desc, dedupe, trim to size
    seen = set()
    ordered = []
    for i, s in sorted(hits, key=lambda t: t[1], reverse=True):
        if i not in seen:
            ordered.append(chunks[i])
            seen.add(i)
    ctx = ""
    for c in ordered:
        add = f"\n---\n{c}"
        if len(ctx) + len(add) > max_chars:
            break
        ctx += add
    return ctx.lstrip("\n-")

def run_rag_single_doc(input_json: Dict) -> Dict:
    # 1) read input
    doc_url = input_json["documents"]
    questions = input_json["questions"]
    # 2) build corpus from THIS pdf only
    text = fetch_pdf_text(doc_url)
    chunks = chunk_text(text)
    index, embs, model = build_index(chunks)
    # 3) answer questions
    answers = []
    for q in questions:
        hits = search(q, index, model, chunks, k=8)
        ctx = make_context(chunks, hits)
        ans = llm_answer(ctx, q)
        answers.append(ans)
    return {"answers": answers}

# ---------- CLI ----------
if __name__ == "__main__":
    import argparse, sys
    p = argparse.ArgumentParser()
    p.add_argument("--infile", required=True, help="Path to input JSON")
    p.add_argument("--outfile", required=True, help="Path to write output JSON")
    args = p.parse_args()

    with open(args.infile, "r", encoding="utf-8") as f:
        payload = json.load(f)

    # Accept either a single URL or a list; the spec shows a single URL.
    if isinstance(payload.get("documents"), list):
        # Simple behavior: answer against the FIRST url (stateless per test).
        payload["documents"] = payload["documents"][0]

    out = run_rag_single_doc(payload)

    with open(args.outfile, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"Wrote {args.outfile}")