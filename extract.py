"""Gemini turns a raw note into structured facts. Everything after this step is deterministic (store.py).

Quota-saving features (free tier is tiny):
  * disk cache (extract_cache.json): a note+date+model is never sent to Gemini twice, even after a restart
  * key fallback: GEMINI_API_KEYS="key1,key2" - if one key hits its quota (HTTP 429) the next one is used
  * if ALL keys are exhausted: QuotaExhausted is raised; finished notes are already cached on disk, so
    ingest_all() can ask for a new key and carry on (or stop, and a re-run resumes with 0 wasted calls)
"""
import hashlib
import json
import os
import time

from google import genai
from google.genai import errors, types

from store import Fact, MemoryStore

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
CACHE_PATH = os.environ.get("EXTRACT_CACHE", "extract_cache.json")

PROMPT = """Extract the factual claims in the note below as JSON of the form
{"facts": [{"subject": "...", "attribute": "...", "value": "...", "context": "...", "valid_from": "YYYY-MM-DD"}]}

Rules:
- subject: the entity the fact is about (e.g. "Server A").
- attribute: snake_case property name (e.g. "python_version", "owner", "region").
- value: only the value (e.g. "3.12"), no extra words.
- context: "prod", "staging", etc. if the note says so, otherwise "global".
- valid_from: date the fact became true. Use the note date if the note gives no other date.
- Only include facts the note states. If there are none, return {"facts": []}.

Note date: {date}
Note: {text}"""
PROMPT_HASH = hashlib.md5(PROMPT.encode()).hexdigest()[:8]   # editing the prompt invalidates old cache entries


def _load_keys():
    raw = os.environ.get("GEMINI_API_KEYS") or os.environ.get("GEMINI_API_KEY", "")
    return [k.strip() for k in raw.split(",") if k.strip()]


class QuotaExhausted(RuntimeError):
    """Every available key hit its quota (HTTP 429)."""


_keys = None
_key_idx = 0
_clients = {}


def add_key(new_key: str) -> None:
    """Add a key at runtime and make it the active one."""
    global _keys, _key_idx
    if _keys is None:
        _keys = _load_keys()
    new_key = new_key.strip()
    if new_key and new_key not in _keys:
        _keys.append(new_key)
    if new_key:
        _key_idx = _keys.index(new_key)


def _client():
    global _keys
    if _keys is None:
        _keys = _load_keys()
    if not _keys:
        raise RuntimeError("No Gemini key found: set GEMINI_API_KEY or GEMINI_API_KEYS")
    k = _keys[_key_idx]
    if k not in _clients:
        _clients[k] = genai.Client(api_key=k)
    return _clients[k]


def _load_cache():
    try:
        with open(CACHE_PATH, encoding="utf-8") as fh:
            return json.load(fh)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _save_cache(c):
    with open(CACHE_PATH, "w", encoding="utf-8") as fh:
        json.dump(c, fh, ensure_ascii=False, indent=1)


def _call_gemini(prompt):
    """Use the current key; on a 429 move to the next key. When the last key also hits 429, wait once
    (it may be a per-minute limit), retry, and if it still fails raise QuotaExhausted."""
    global _key_idx
    waited = False
    while True:
        try:
            return _client().models.generate_content(
                model=MODEL, contents=prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0))
        except errors.APIError as e:
            if getattr(e, "code", None) != 429:
                raise
            if _keys and _key_idx + 1 < len(_keys):
                _key_idx += 1
                print(f"[extract] key quota exhausted, switching to key #{_key_idx + 1}")
                continue
            if not waited:
                print("[extract] rate limit on the last key; waiting 30s once in case it is a per-minute limit...")
                time.sleep(30)
                waited = True
                continue
            raise QuotaExhausted("All Gemini keys hit their quota") from e


def extract_facts(text: str, note_date: str) -> dict:
    """Returns {'facts': [...], 'latency_s', 'prompt_tokens', 'output_tokens'}. Cached on disk."""
    cache = _load_cache()
    key = f"{MODEL}|{PROMPT_HASH}|{note_date}|{text}"
    if key in cache:
        return cache[key]
    t0 = time.perf_counter()
    resp = _call_gemini(PROMPT.replace("{date}", note_date).replace("{text}", text))
    parsed_ok = True
    try:
        facts = json.loads(resp.text).get("facts", [])
    except (json.JSONDecodeError, TypeError, AttributeError):
        facts, parsed_ok = [], False      # bad/empty reply: return no facts but do NOT cache it
    meta = resp.usage_metadata
    out = {"facts": facts,
           "latency_s": time.perf_counter() - t0,
           "prompt_tokens": getattr(meta, "prompt_token_count", None),
           "output_tokens": getattr(meta, "candidates_token_count", None)}
    if parsed_ok:
        cache[key] = out
        _save_cache(cache)
    return out


def ingest_note(store: MemoryStore, text: str, note_date: str, source: str, reliability: float):
    """Raw note -> Gemini extraction -> deterministic resolver. Returns (list of results, extraction stats)."""
    out = extract_facts(text, note_date)
    results = []
    for d in out["facts"]:
        try:
            f = Fact(subject=d["subject"], attribute=d["attribute"], value=str(d["value"]),
                     valid_from=d.get("valid_from") or note_date, source=source,
                     context=d.get("context") or "global", reliability=reliability)
        except KeyError:
            continue
        verdict, reason = store.ingest(f)
        results.append({"fact": f, "verdict": verdict, "reason": reason})
    return results, out


def ingest_all(store: MemoryStore, notes, on_exhausted=None):
    """Ingest (text, date, source, reliability) tuples in order, resumably.

    If every key is exhausted, call on_exhausted() -> a new key string (or ''/None to stop).
    Finished notes are cached on disk, so stopping and re-running later costs no extra requests.
    Returns (all_results, number_of_notes_finished).
    """
    all_results, done = [], 0
    for text, note_date, source, reliability in notes:
        while True:
            try:
                res, _ = ingest_note(store, text, note_date, source, reliability)
                all_results.append((text, res))
                done += 1
                break
            except QuotaExhausted:
                key = on_exhausted() if on_exhausted else None
                if not key:
                    print(f"[extract] stopped after {done}/{len(notes)} notes. Progress is saved; "
                          f"add a key (Colab Secrets or a new cell) and re-run to continue.")
                    return all_results, done
                add_key(key)
    return all_results, done
