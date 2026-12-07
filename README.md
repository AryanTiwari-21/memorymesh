# MemoryMesh: a stale-knowledge guard for engineering teams

Conflict-aware long-term memory for AI agents. Built solo for **SpectoV National Hackathon SNH'26**, AI track, challenge **SNH-AI-03 (MemoryMesh: Conflict-Aware Long-Term AI Memory)**.

- **Live demo:** https://huggingface.co/spaces/AryanTiwari21/memorymesh
- **Author:** Aryan Tiwari (MCA, NIT Patna), individual entry
- **Build phase:** 1 to 6 December 2026 (I started on 4 December)

## The problem

Team knowledge goes stale. A wiki says "Server A runs Python 3.10", Slack later says it moved to 3.12, an old wiki page edited last week still says 3.8, and someone posts a rumour about 3.9. A normal "store, retrieve, generate" memory keeps all four and the model picks one. MemoryMesh decides, for every new piece of information, whether it should **replace**, **modify**, **coexist with** or be **rejected** against what is already known, and keeps the history so you can ask what was true on any date.

## App walkthrough (live on Hugging Face Spaces)

**1. Ingest & decision log** — Loading the 9-note demo story exercises all five verdicts (`ADD`, `REPLACE`, `MODIFY`, `COEXIST`, `REJECT`) with exact score comparisons.

![Tab 1: Ingest and decision log](assets/tab1_decision_log.png)

**2. As-of lookup & temporal memory graph** — Querying `Server A` on `2025-11-01` shows the three active facts and colour-coded active (green) vs historical (grey) intervals.

![Tab 2: As-of lookup and temporal graph](assets/tab2_memory_graph.png)

**3. Plain RAG vs MemoryMesh** — On `2025-08-15`, Plain RAG falls for the stale `old-wiki-page` (`Python 3.8`), while MemoryMesh rejects the weak source and returns `Python 3.12 [slack]`.

![Tab 3: Plain RAG vs MemoryMesh comparison](assets/tab3_rag_vs_memorymesh.png)

## How it works

```mermaid
flowchart LR
  N["Raw note<br/>text, date, source, reliability"] --> G["Gemini extraction<br/>JSON mode, temperature 0"]
  G --> F["Structured fact<br/>subject, attribute, value,<br/>context, valid_from"]
  F --> R{"Deterministic resolver<br/>store.py, no LLM"}
  R -->|"ADD / REPLACE / MODIFY / COEXIST / REJECT"| S[("SQLite<br/>facts, corroborations,<br/>decision log, aliases")]
  S --> Q["As-of lookup<br/>subject + date + context"]
  Q --> A["Gemini answer<br/>with source citations"]
  S --> V["Graph view<br/>NetworkX + matplotlib"]
```

The LLM only does extraction (text to structured fact) and phrases the final answer. **Every memory decision is made by plain Python rules in `store.py`**, which is why it can be unit-tested and why each verdict has an exact, logged reason.

### Resolver rules (applied in this order)

Facts are keyed by `(subject, attribute, context)` and have half-open validity intervals `[valid_from, valid_to)`; `valid_to` empty means currently valid.

| Situation | Verdict |
|---|---|
| Nothing known for this key; first ever fact | **ADD** |
| Nothing known for this key, but the attribute exists in another context (e.g. staging vs prod) | **COEXIST** |
| Note is older than everything known and repeats the earliest value | **REJECT** (validity extends backwards, corroboration recorded) |
| Note is older than everything known and has a different value | **COEXIST** (kept as a historical window ending where the earliest known fact starts) |
| Same value as the fact valid at that date | **REJECT** (recorded as corroboration, confidence +0.05, capped at 1.0) |
| New value refines the old one (`3.12` to `3.12.4`; `3.1` does not refine `3.12`) | **MODIFY** |
| Otherwise, new score is at least 0.6 times the old score | **REPLACE** (the new fact takes over the rest of the interval it splits) |
| Otherwise | **REJECT** (weaker source) |

`score = confidence x source reliability`. Confidence starts at a fixed prior of 0.8. Source reliability is supplied with each note (a slider in the UI, a value in the dataset). It is **not learned**, and the 0.6 threshold is a design choice that was set in `store.py` before the evaluation scenarios were written.

**Provenance:** every ingest writes a row to a `decisions` table (subject, attribute, context, new value, source, valid_from, verdict, the fact it was compared against, and the reason). Corroborating sources are kept in a separate table.

**Invariants:** for every key there is exactly one current fact and no gaps or overlaps between consecutive intervals. `check_invariants()` verifies this.

## Challenge requirements: what is built

| Required output | What exists | Honest status |
|---|---|---|
| Memory graph | SQLite fact intervals; Tab 2 draws a NetworkX graph per subject, coloured by validity on the chosen date (valid, historical, not yet valid) | Built, but it is a star around one subject, not a rich entity graph |
| Contradiction engine | The resolver above | Built |
| Temporal reasoning | Half-open intervals, `as_of()` queries, late-arriving notes split intervals, result independent of arrival order | Built |
| Provenance tracker | Source on every fact, corroboration table, full decision log with reasons | Built |
| Context-aware retrieval | Lookup by subject, date and context (prod vs staging) from the SQLite snapshot | Built as structured lookup. **ChromaDB is used only for the plain-RAG baseline, not for MemoryMesh's own retrieval** |
| Dependency relationships | Not built | Cut for time; listed under limitations |
| Demo with intentionally conflicting information | `demo_notes.py` (9 notes) loads from the app | Built |

## Evaluation

I wrote **40 scenarios by hand** (`eval_data.py`), each with its own subject, covering replace, modify, coexist across contexts, late-arriving history, weak-source rejection, duplicates, aliases, hedged claims and ordering edge cases. They hold 81 notes (79 with a gold verdict, 2 hedged notes that should produce no fact) and 38 as-of questions. The gold labels come from the challenge's rules, not from running the code. The harness (`eval_run.py`) has three parts:

1. **Resolver only:** gold facts go straight into `store.py`. No LLM, deterministic.
2. **End to end:** raw note, Gemini extraction, resolver. Measures extraction and verdict accuracy, latency and tokens.
3. **As-of questions:** plain RAG vs MemoryMesh (end to end) vs MemoryMesh on gold facts. Answers are graded by the same whole-value regex for every system.

### Results

| | Result |
|---|---|
| Part 1: resolver verdicts on gold facts | 79/79 (73/73 excluding the three cases listed below) |
| Part 1: as-of answers on gold facts | 38/38 |
| Part 2: end-to-end verdicts, **v1** prompt | 76/81 (93.8%); 5 misses, all extraction problems (attribute names drifting between notes, product name left inside the value) |
| Part 2: end-to-end verdicts, **v2** prompt | 80/81 (98.8%); 74/75 excluding the three cases below |
| Part 2 v2: extraction field accuracy | attribute 92.4% (73/79); value, context and valid_from 100% (79/79) |
| Part 2 v2: hedged notes correctly ignored | **1 of 2** (v1 ignored both) |

**As-of questions (n = 38):**

| System | Correct | Stale answer (a known-wrong value appears) |
|---|---|---|
| Plain RAG over the raw notes | 30/38 (78.9%) | 5/38 (13.2%) |
| MemoryMesh, v1 extraction | 36/38 (94.7%) | 2/38 (5.3%) |
| MemoryMesh, v2 extraction | 38/38 (100%) | 0/38 |
| MemoryMesh on gold facts | 38/38 | 0/38 |

Plain RAG's 8 failures are 5 stale answers (R1, W1, W2, W4, X4: it returned the old value or the weak-source rumour) and 3 abstentions where retrieval missed the right note (H1, A1, X3: "not specified" or "unknown").

### Read these numbers with the following in mind

- **v2 is a development-set improvement, not a held-out test.** I changed the extraction prompt once after seeing v1's failures on these same scenarios. The prompt's examples are not copied from `eval_data.py`, but 38/38 on the data I tuned against says little about unseen notes. No held-out set was run. Both v1 and v2 are reported for that reason.
- `eval_results_v1.json` was saved before I fixed the grader so that it treats both systems the same way. The tally stored inside it (MemoryMesh 34/38 correct, 1 stale) is from the older grader. `eval_results_v1_regraded.json` holds the symmetric regrade (36/38, 2 stale), computed from the stored answers with no new API calls. The latencies in the v1 file include my own rate-limit sleeps and should be ignored.
- **Not independent ground truth:** cases `X4` and `X5` test the resolver's 0.6 threshold, and `H5` encodes a design decision (a REJECT creates no new node; the evidence is merged and the validity extends backwards). The harness prints accuracy with and without them.
- The scenarios are synthetic and written by me. n is small (38 questions), so a perfect score does not support a strong claim.
- **Part 3 looks facts up by the scenario's subject and context** and does not use Gemini to parse the question. It tests memory state, not question understanding. The web app works the same way: you type the subject.
- The regex grader is a check on values, not a judge of wording. I inspected the plain-RAG rows by eye.
- Plain RAG here is deliberately minimal (Chroma top-4 over the raw notes with date and source prefixes, the same Gemini model, no date filtering or recency re-ranking). A stronger baseline was not compared.
- Baseline latency was not measured because its answers are cached.

### Cost and speed (from the saved v2 run)

- Extraction latency per note, API time only: **p50 0.55 s, p95 0.81 s** (81 notes).
- Tokens per note: **329 prompt, 72 output** on average (81 notes). Three representative scenarios: R1 (2 notes) 657 + 149, X2 (3 notes) 985 + 224, C5 (3 notes) 994 + 224 (prompt + output tokens).
- Answering in the web app adds one Gemini call; I did not measure its latency or tokens.

## Known limitations

- **Extraction is the weakest link.** Attribute names can drift between notes (92.4% attribute accuracy in v2), and relative dates depend on the model: for "migrated last night" with a note dated 2025-06-01, the v1 run returned 2025-06-01 and the v2 run returned 2025-05-31.
- **Hedged claims on a new subject can slip through.** In v2, "I think Server I might be on Python 3.6, not sure" was stored as a fact (HX1), because nothing existing could outrank it. In the demo, the "I heard 3.9" rumour is rejected by the reliability rule, not by the language model.
- **A MODIFY (refinement) skips the reliability check**, so a weak source can refine a strong fact.
- **Reliability is an input, not something learned**, and confidence is a fixed prior plus a small corroboration bump. Neither is calibrated.
- **Dependency relationships between facts are not built**, though the challenge mentions them.
- Aliases (`srv-h` is `Server H`) are stored in a table, but in the evaluation I registered them by hand; the app has no alias editor.
- The Space keeps **one shared in-memory store** for all visitors and loses it on restart. Press Reset before a fresh run.

## Models, third-party tools and hardware

- **LLM:** Google Gemini `gemini-3.5-flash-lite` through the `google-genai` SDK (set by the `GEMINI_MODEL` variable; this is the default). Used for fact extraction (JSON mode, temperature 0) and for phrasing answers.
- **Embeddings and vector store (baseline only):** ChromaDB 1.5.9 with its default embedder, ONNX `all-MiniLM-L6-v2`, run on CPU.
- **Other:** SQLite (Python standard library), NetworkX, matplotlib, pandas, Gradio, Hugging Face Spaces, pytest.
- **Datasets:** none external. All data is synthetic: 40 hand-written scenarios and a 9-note demo story.
- **Fine-tuning and training:** none. No model is trained or run locally except the CPU embedder.
- **Hardware:** the Space runs on Hugging Face's free ZeroGPU tier because CPU Basic needs a PRO plan. No GPU function is ever called (`app.py` contains a never-called `@spaces.GPU` marker that ZeroGPU requires at startup).
- **Versions used for the tests and evaluation (Colab, Python 3.13.18):** gradio 6.32.0, chromadb 1.5.9, google-genai 2.12.1, networkx 3.7, matplotlib 3.10.0, pandas 2.2.3, onnxruntime 1.32.0, pytest 8.4.2. The Space builds on Python 3.12.12; `networkx`, `matplotlib` and `pandas` are not pinned in `requirements.txt`.
- **AI-assisted development:** the code was written with AI assistance (Claude). I ran the tests and the evaluation myself.

## Repository

| File | Purpose |
|---|---|
| `store.py` | Fact store and the deterministic resolver (no LLM) |
| `extract.py` | Gemini extraction, disk cache, pacing, key rotation and quota handling |
| `baseline.py` | Plain-RAG baseline over the raw notes |
| `app.py` | Gradio app: ingest and decision log, as-of lookup and graph, plain RAG vs MemoryMesh |
| `demo_notes.py` | The 9-note demo story |
| `test_invariants.py` | 12 pytest tests |
| `eval_data.py`, `eval_run.py` | The 40 scenarios and the three-part harness |
| `eval_results_v1.json`, `eval_results_v1_regraded.json`, `eval_results_v2.json` | Saved results (see the notes above) |
| `extract_cache.json`, `baseline_cache.json` | Real Gemini outputs, so the evaluation can be replayed without API calls |

## Run it

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=...        # or GEMINI_API_KEYS="key1,key2" to rotate between keys
python app.py                    # opens the Gradio app
```

**Tests:** `pytest -q test_invariants.py`. In my run, **12 passed in 1.03 s**. They cover the problem statement's own example (Python 3.10 to 3.12), nothing valid before the first `valid_from`, duplicates, refinements, contexts, weak sources, late-arriving notes, aliases, logging, idempotent re-ingest, **independence from arrival order (all 120 permutations of 5 events)** and a random stress test (200 stores x 25 ingests, invariants checked after every ingest).

**Evaluation:**

```bash
python eval_run.py --gold-only   # Part 1 only: no API calls
python eval_run.py               # all parts
```

The full run reads the committed caches, so it should make no API calls as long as `GEMINI_MODEL` and the extraction prompt are unchanged (I have not re-run it from a clean clone). It writes `eval_results_v2.json`, so to keep the committed file call `main(tag="rerun")` from `eval_run` instead.

## Rules and originality

All code in this repository was written during the build phase. Third-party APIs, models and libraries are listed above. No external datasets are used. No keys are stored in the repository; the Space reads them from secrets.

No open-source license is specified.
