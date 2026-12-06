"""Baseline: plain vector RAG over raw notes. No dates, no conflict resolution."""
import hashlib
import json

import chromadb

from demo_notes import NOTES
from extract import MODEL, call_gemini      # same model, pacing and key rotation as the main pipeline

CACHE = "baseline_cache.json"


def _load():
    try:
        with open(CACHE, encoding="utf-8") as fh:
            return json.load(fh)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def build_baseline():
    col = chromadb.Client().get_or_create_collection("raw_notes")
    col.upsert(ids=[str(i) for i in range(len(NOTES))],
               documents=[f"[{n['date']}] ({n['source']}) {n['text']}" for n in NOTES])
    return col


def plain_rag_answer(col, question, k=4):
    docs = col.query(query_texts=[question], n_results=k)["documents"][0]
    prompt = ("Answer using only these notes. Be brief.\n\nNotes:\n" + "\n".join(docs)
              + f"\n\nQuestion: {question}")
    key = hashlib.md5(f"{MODEL}|{prompt}".encode()).hexdigest()
    cache = _load()
    if key not in cache:
        cache[key] = (call_gemini(prompt, json_mode=False).text or "").strip()
        with open(CACHE, "w", encoding="utf-8") as fh:
            json.dump(cache, fh, ensure_ascii=False, indent=1)
    return cache[key], docs
