"""Gemini turns a raw note into structured facts. Everything after this step is deterministic (store.py).

Quota handling (free tier: 15 requests/minute and 500/day PER PROJECT, per model):
  * disk cache (extract_cache.json): a note+date+model is never sent to Gemini twice, even after a restart
  * pacing: calls are spaced MIN_GAP_S apart so a run never bursts past 15/min
  * keys: GEMINI_API_KEYS="key1,key2" and/or add_key(). Use keys from DIFFERENT projects (quota is per project).
    - per-minute 429: that key "cools down" for the delay the server asks for; another ready key is used meanwhile
    - per-day 429: that key is marked dead for the session
    - every key dead, or cooling for too long: QuotaExhausted is raised (finished notes are cached on disk)
"""
import hashlib
import json
import os
import re
import time

from google import genai
from google.genai import errors, types

from store import Fact, MemoryStore

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
CACHE_PATH = os.environ.get("EXTRACT_CACHE", "extract_cache.json")
MIN_GAP_S = float(os.environ.get("GEMINI_MIN_GAP_S", "4.5"))   # 60s / 4.5s = 13 requests per minute

PROMPT = """Extract the factual claims in the note below as JSON of the form
{"facts": [{"subject": "...", "attribute": "...", "value": "...", "context": "...", "valid_from": "YYYY-MM-DD"}]}

Rules:
- subject: the entity the fact is about (e.g. "Server A").
- attribute: short canonical snake_case property name. The same property must always get the same name, however the note words it ("runs", "is on", "was upgraded to", "moved to" are all the same property). Use "<product>_version" for the version of a named piece of software (e.g. "mysql_version", "kafka_version"), "owner" for who owns or maintains something, and "region" for where something is deployed or located.
- value: only the bare value, without the product name, entity name or unit: "Kafka 3.6" -> "3.6", "MySQL 8.0.35" -> "8.0.35", "3 workers" -> "3".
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
    """No key can serve a request right now (all daily-exhausted, or still rate-limited after waiting)."""


_keys = None          # list of API keys
_key_idx = 0          # key used for the next call
_clients = {}
_dead = set()         # indexes of keys whose DAILY quota is gone
_cool = {}            # key index -> time.monotonic() when its per-minute limit should have cleared
_last_call = 0.0
LAST_API_S = 0.0      # duration of the last SUCCESSFUL generate_content call, excluding pacing and waits


def _ensure_keys():
    global _keys
    if _keys is None:
        _keys = _load_keys()
    if not _keys:
        raise RuntimeError("No Gemini key found: set GEMINI_API_KEY / GEMINI_API_KEYS or call extract.add_key(...)")


def add_key(new_key: str, activate: bool = False) -> None:
    """Add a key at runtime. It does NOT become the active key unless activate=True (rotation will reach it anyway).
    Re-adding a key clears its dead/cooling status (useful after the daily quota resets)."""
    global _keys, _key_idx
    if _keys is None:
        _keys = _load_keys()
    new_key = (new_key or "").strip()
    if not new_key:
        return
    if new_key not in _keys:
        _keys.append(new_key)
    idx = _keys.index(new_key)
    _dead.discard(idx)
    _cool.pop(idx, None)
    if activate:
        _key_idx = idx


def _client():
    _ensure_keys()
    k = _keys[_key_idx]
    if k not in _clients:
        _clients[k] = genai.Client(api_key=k)
    return _clients[k]


def throttle():
    """Sleep just enough that consecutive Gemini calls are at least MIN_GAP_S apart."""
    global _last_call
    wait = MIN_GAP_S - (time.monotonic() - _last_call)
    if wait > 0:
        time.sleep(wait)
    _last_call = time.monotonic()


def _load_cache():
    try:
        with open(CACHE_PATH, encoding="utf-8") as fh:
            return json.load(fh)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _save_cache(c):
    with open(CACHE_PATH, "w", encoding="utf-8") as fh:
        json.dump(c, fh, ensure_ascii=False, indent=1)


def call_gemini(prompt, json_mode=True, max_sleeps=6):
    """One Gemini call with pacing and key rotation. Raises QuotaExhausted when no key can serve it."""
    global _key_idx, LAST_API_S
    cfg = types.GenerateContentConfig(response_mime_type="application/json", temperature=0) if json_mode \
        else types.GenerateContentConfig(temperature=0)
    sleeps = 0
    while True:
        _ensure_keys()
        order = [(_key_idx + j) % len(_keys) for j in range(len(_keys))]   # current key first
        live = [i for i in order if i not in _dead]
        if not live:
            raise QuotaExhausted("Every key hit its daily quota")
        now = time.monotonic()
        ready = [i for i in live if _cool.get(i, 0) <= now]
        if not ready:                                   # every live key is rate-limited for a moment
            if sleeps >= max_sleeps:
                raise QuotaExhausted("Keys stayed rate-limited after repeated waits")
            sleeps += 1
            pause = max(min(_cool[i] for i in live) - now, 1) + 1
            print(f"[extract] all keys rate-limited; waiting {pause:.0f}s ({sleeps}/{max_sleeps})")
            time.sleep(pause)
            continue
        if _key_idx != ready[0]:
            _key_idx = ready[0]
            print(f"[extract] using key #{_key_idx + 1}")
        throttle()
        try:
            t_api = time.perf_counter()
            resp = _client().models.generate_content(model=MODEL, contents=prompt, config=cfg)
            LAST_API_S = time.perf_counter() - t_api
            return resp
        except errors.APIError as e:
            if getattr(e, "code", None) != 429:
                raise
            msg = str(e)
            if "PerDay" in msg:
                _dead.add(_key_idx)
                print(f"[extract] key #{_key_idx + 1} hit its DAILY quota; marked dead")
            else:
                m = re.search(r"retry in ([\d.]+)s", msg)
                delay = (float(m.group(1)) if m else 20.0) + 2
                _cool[_key_idx] = time.monotonic() + delay
                print(f"[extract] key #{_key_idx + 1} rate-limited; cooling down {delay:.0f}s")


_call_gemini = call_gemini     # old name


def extract_facts(text: str, note_date: str) -> dict:
    """Returns {'facts': [...], 'latency_s', 'prompt_tokens', 'output_tokens'}. Cached on disk."""
    cache = _load_cache()
    key = f"{MODEL}|{PROMPT_HASH}|{note_date}|{text}"
    if key in cache:
        return cache[key]
    resp = call_gemini(PROMPT.replace("{date}", note_date).replace("{text}", text))
    parsed_ok = True
    try:
        facts = json.loads(resp.text).get("facts", [])
    except (json.JSONDecodeError, TypeError, AttributeError):
        facts, parsed_ok = [], False      # bad/empty reply: return no facts but do NOT cache it
    meta = resp.usage_metadata
    out = {"facts": facts,
           "latency_s": LAST_API_S,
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

    If no key can serve a request, call on_exhausted() -> a new key string (or ''/None to stop).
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
