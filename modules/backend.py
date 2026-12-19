"""RecallRx backend — Abdul Qadoos's Robbins Pathology RAG, merged in.

Backend by Abdul Qadoos (abdulqadoos-cloud/Robbins-pathology-rag):
FAISS + Sentence Transformers (all-MiniLM-L6-v2) retrieval over Robbins
Pathology chunks with PDF page citations, Groq (openai/gpt-oss-120b via
the OpenAI client) for MCQ generation and cited book chat, CSV/JSON
quiz export. Frontend by Sana Asif (app.py).

Security note: the original public repo had a real GROQ_API_KEY
hardcoded in app.py. That key is deliberately NOT copied here.
get_groq_key() reads Streamlit Secrets / environment only, with an
empty fallback. The exposed key must be rotated/revoked and removed
from the public repo and its history.

book.index / chunks.pkl are NOT shipped in this package (chunks.pkl
contains copyrighted Robbins text). Copy them locally from Abdul's
repo and keep them private — see .gitignore.

Heavy imports (faiss, sentence_transformers, openai, streamlit) are
guarded so the pure helpers (parse_json_array, normalize_page_ref,
mcqs_to_csv, is_toc_noise) stay unit-testable anywhere.
"""
from __future__ import annotations

import csv
import io
import json
import os
import pickle
import re
import uuid

try:
    import streamlit as st
except Exception:  # pragma: no cover - tests without streamlit
    st = None

INDEX_FILE = "book.index"
META_FILE = "chunks.pkl"
EMBED_MODEL = "all-MiniLM-L6-v2"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-120b"


def _cache_resource(fn):
    """st.cache_resource when Streamlit is present, identity otherwise."""
    if st is not None:
        try:
            return st.cache_resource(show_spinner="Loading Robbins index...")(fn)
        except Exception:
            return fn
    return fn


def get_groq_key():
    """Groq key from Streamlit Secrets or environment ONLY.

    Never hardcode a key here. Empty string when not configured, so the
    frontend falls back to the golden demo case instead of crashing.
    """
    if st is not None:
        try:
            key = st.secrets.get("GROQ_API_KEY")
            if key:
                return key
        except Exception:
            pass
    return os.getenv("GROQ_API_KEY") or ""


@_cache_resource
def _load_assets_cached():
    import faiss
    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(EMBED_MODEL)
    index = faiss.read_index(INDEX_FILE)
    with open(META_FILE, "rb") as f:
        chunks = pickle.load(f)
    return embedder, index, chunks


def load_assets():
    """Abdul's load_assets(): embedder + FAISS index + chunk metadata.

    Returns (embedder, index, chunks), or (None, None, None) when the
    index files / libraries are unavailable (demo mode). The missing-
    files check runs before the cached loader so a demo-mode miss is
    never cached — adding the files later works without a restart.
    """
    if not (os.path.exists(INDEX_FILE) and os.path.exists(META_FILE)):
        return None, None, None
    try:
        return _load_assets_cached()
    except Exception:
        return None, None, None


def backend_ready() -> bool:
    embedder, index, chunks = load_assets()
    return bool(embedder is not None and index is not None and chunks)


def is_toc_noise(text) -> bool:
    """Table-of-contents leader dots — not real textbook content."""
    text = str(text or "")
    return "....." in text or "· · ·" in text


def retrieve_chunks(query, top_k=6, min_score=0.20, skip_toc=True,
                    assets=None):
    """Abdul's retrieval: normalized embedding search over the FAISS
    index, over-fetching top_k*3, then filtering by score and TOC
    noise. Returns [{score, page, text}] best-first."""
    if not str(query or "").strip() or top_k < 1:
        return []
    embedder, index, chunks = assets if assets is not None else load_assets()
    if embedder is None or index is None or not chunks:
        return []
    try:
        import numpy as np

        vec = embedder.encode([query], normalize_embeddings=True)
        vec = np.asarray(vec, dtype="float32")
        k = min(top_k * 3, len(chunks), getattr(index, "ntotal", len(chunks)))
        if k < 1:
            return []
        scores, ids = index.search(vec, k)
        out = []
        for score, i in zip(scores[0], ids[0]):
            if not (0 <= i < len(chunks)) or float(score) < min_score:
                continue
            chunk = chunks[i]
            if isinstance(chunk, dict):
                text = str(chunk.get("text", ""))
                page = chunk.get("page")
            else:
                text, page = str(chunk), None
            if not text or (skip_toc and is_toc_noise(text)):
                continue
            out.append({"score": float(score), "page": page, "text": text})
            if len(out) >= top_k:
                break
        return out
    except Exception:
        return []


def call_groq(model, system_prompt, user_prompt):
    """Abdul's call_groq(): Groq via the OpenAI client, temperature 0.2.
    Returns the reply text, or None when no key / call fails."""
    key = get_groq_key()
    if not key:
        return None
    try:
        from openai import OpenAI

        client = OpenAI(api_key=key, base_url=GROQ_BASE_URL)
        resp = client.chat.completions.create(
            model=model or DEFAULT_MODEL,
            temperature=0.2,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return resp.choices[0].message.content
    except Exception:
        return None


def parse_json_array(raw):
    """Parse a JSON array out of an LLM reply (tolerates code fences
    and surrounding prose). Returns [] when nothing parseable."""
    if not raw:
        return []
    text = str(raw).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
    try:
        data = json.loads(text)
        return data if isinstance(data, list) else []
    except Exception:
        pass
    start, end = text.find("["), text.rfind("]")
    if start >= 0 and end > start:
        try:
            data = json.loads(text[start:end + 1])
            return data if isinstance(data, list) else []
        except Exception:
            return []
    return []


def normalize_page_ref(raw):
    """Normalize a page reference to an int page number, or None.
    Accepts 1247, "1247", "p. 1247", "PDF p. 1247", "(PDF p. 1247)"."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw if raw > 0 else None
    match = re.search(r"\d+", str(raw))
    return int(match.group()) if match else None


def mcqs_to_csv(mcqs) -> str:
    """Abdul's quiz export: question, option_0..3, correct_index,
    explanation, page_reference."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["question", "option_0", "option_1", "option_2",
                     "option_3", "correct_index", "explanation",
                     "page_reference"])
    for mcq in mcqs or []:
        options = list(mcq.get("options") or []) + ["", "", "", ""]
        writer.writerow([
            mcq.get("question", ""), options[0], options[1], options[2],
            options[3], mcq.get("correct_index", ""),
            mcq.get("explanation", ""), mcq.get("page_reference", ""),
        ])
    return buf.getvalue()


def _excerpts_block(chunks):
    return "\n\n".join(
        f"[PDF p. {c['page']}] {c['text'][:1500]}" if c.get("page")
        else c["text"][:1500]
        for c in chunks
    )


def generate_mcqs(topic, num_q=3, top_k=6, skip_toc=True,
                  model=DEFAULT_MODEL):
    """Abdul's quiz generation: pathology exam writer, MCQs strictly
    from retrieved excerpts. Returns (mcqs, chunks); mcqs is [] when
    the book/key is unavailable so the frontend can fall back to demo.
    Page references are normalized and restricted to retrieved pages —
    citations are never invented."""
    chunks = retrieve_chunks(topic, top_k=top_k, skip_toc=skip_toc)
    if not chunks or not get_groq_key():
        return [], chunks
    system_prompt = (
        "You are a pathology exam writer. Write MCQs strictly from the "
        "textbook excerpts provided — do not use outside knowledge. "
        "Questions in English, exam style. Return a JSON array only, "
        "each item with keys: question, options (exactly 4 strings), "
        "correct_index (0-3), explanation, page_reference (the PDF "
        "page of the excerpt the question came from)."
    )
    user_prompt = (
        f"Topic: {topic}\nWrite {num_q} MCQs.\n\n"
        f"Excerpts:\n{_excerpts_block(chunks)}"
    )
    raw = call_groq(model, system_prompt, user_prompt)
    allowed_pages = {normalize_page_ref(c.get("page")) for c in chunks}
    mcqs = []
    for item in parse_json_array(raw):
        if not isinstance(item, dict):
            continue
        options = item.get("options") or []
        correct = item.get("correct_index")
        if (len(options) != 4 or isinstance(correct, bool)
                or correct not in (0, 1, 2, 3)
                or not str(item.get("question", "")).strip()
                or any(not str(o).strip() for o in options)):
            continue
        page = normalize_page_ref(item.get("page_reference"))
        mcqs.append({
            "question": str(item.get("question", "")),
            "options": [str(o) for o in options],
            "correct_index": correct,
            "explanation": str(item.get("explanation", "")),
            # Only keep citations that match a retrieved page.
            "page_reference": page if page in allowed_pages else "",
        })
    return mcqs, chunks


def sanitize_citations(text, allowed_pages):
    """Drop inline (PDF p. N) citations that were not retrieved, so a
    generated answer can never cite a page the book search did not
    actually return."""
    allowed = {normalize_page_ref(p) for p in allowed_pages or []}

    def _keep(match):
        return match.group(0) if int(match.group(1)) in allowed else ""

    cleaned = re.sub(r"\(PDF p\.\s*(\d+)\)", _keep, str(text or ""))
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def ask_book(question, top_k=6, skip_toc=True, model=DEFAULT_MODEL):
    """Abdul's book chat: answer strictly from excerpts, cite
    (PDF p. N) inline, say if not covered. Returns (answer, chunks);
    answer is None when the book is unavailable. Without a Groq key,
    returns the top excerpt so the tab still shows grounded text."""
    chunks = retrieve_chunks(question, top_k=top_k, skip_toc=skip_toc)
    if not chunks:
        return None, []
    if not get_groq_key():
        return chunks[0]["text"][:1500], chunks
    system_prompt = (
        "Answer strictly from the textbook excerpts provided. Cite "
        "sources inline as (PDF p. N). If the excerpts do not cover "
        "the question, say so plainly — do not use outside knowledge."
    )
    user_prompt = f"Excerpts:\n{_excerpts_block(chunks)}\n\nQuestion: {question}"
    answer = call_groq(model, system_prompt, user_prompt)
    if answer:
        answer = sanitize_citations(
            answer, [c.get("page") for c in chunks])
    return (answer or chunks[0]["text"][:1500]), chunks


def mcqs_to_case(mcqs, topic, rotation):
    """Adapt Abdul's generated MCQs into the frontend case shape so
    they play through the same confidence + zones UI. Stable IDs,
    no hash(). Returns None for an empty list."""
    if not mcqs:
        return None
    case_id = f"case-{uuid.uuid4().hex[:12]}"
    steps = []
    for i, mcq in enumerate(mcqs):
        page = normalize_page_ref(mcq.get("page_reference"))
        steps.append({
            "id": f"{case_id}-s{i + 1}",
            "concept": topic,
            "question": mcq["question"],
            "options": {letter: mcq["options"][j]
                        for j, letter in enumerate("ABCD")},
            "correct_answer": "ABCD"[mcq["correct_index"]],
            "explanation": mcq.get("explanation", ""),
            "source_pages": [page] if page else [],
        })
    return {
        "id": case_id, "title": f"3 AM Call — {topic}", "is_demo": False,
        "rotation": rotation, "topic": topic,
        "nurse_call": (f"Doctor, please revise {topic} with me. "
                       f"I have {len(steps)} questions from your book."),
        "case_text": (f"Revision questions on {topic}, generated from "
                      "your Robbins Pathology excerpts."),
        "vitals": {},
        "steps": steps,
    }
