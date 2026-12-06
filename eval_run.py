"""MemoryMesh evaluation.

Part 1  resolver only: gold facts go straight into store.py (no Gemini, free, deterministic).
Part 2  end to end: raw notes -> Gemini extraction -> resolver. Measures extraction + verdict accuracy, latency, tokens.
Part 3  as-of questions: plain RAG vs MemoryMesh (end to end) vs MemoryMesh (gold facts).

Colab (load keys first, in the same kernel):
    from eval_run import main; main()          # everything
    from eval_run import main; main(gold_only=True)   # part 1 only, no API calls
Cost: ~81 extraction calls + 38 baseline calls. Both are cached on disk, so re-runs are free.
"""
import json
import re
import statistics
from collections import Counter, defaultdict

from store import Fact, MemoryStore
from eval_data import SCENARIOS

DESIGN_IDS = {"H5", "X4", "X5"}   # threshold/design-decision cases, reported separately
VERDICTS = ["ADD", "REPLACE", "MODIFY", "COEXIST", "REJECT", "NONE"]


# ---------------------------------------------------------------- helpers
def to_fact(sc, n):
    return Fact(subject=n["subj"] or sc["subj"], attribute=n["attr"], value=n["value"], valid_from=n["vf"],
                source=n["source"], context=n["ctx"], reliability=n["rel"])


def add_aliases(m):
    for sc in SCENARIOS:
        for a, c in sc["alias"]:
            m.add_alias(a, c)


def memory_answer(m, sc):
    """Values the store believes on sc['asof'] for this subject + context (all attributes of the subject)."""
    subj = m.canon(sc["subj"]).lower()
    return sorted({f.value for f in m.snapshot(sc["asof"]) if f.subject.lower() == subj and f.context == sc["qctx"]})


def mentions(text, value):
    """Whole-value match: '3.12' matches 'Python 3.12.' but not '3.12.4' or '3.1'."""
    return bool(re.search(r"(?<![\w.])" + re.escape(value) + r"(?!\w|\.\d)", text, re.I))


def grade_text(ans, sc):
    has_wrong = any(mentions(ans, w) for w in sc["wrong"])
    return (mentions(ans, sc["gold"]) and not has_wrong), has_wrong


def grade_values(vals, sc):
    """Same whole-value regex as plain RAG gets, applied to the values the store returns (symmetric grading)."""
    return grade_text("; ".join(vals), sc)


def pct(a, b):
    return f"{100 * a / b:.1f}% ({a}/{b})" if b else "n/a"


def confusion(pairs):
    c = Counter(pairs)
    print("gold \\ pred".ljust(12) + "".join(v[:7].rjust(9) for v in VERDICTS))
    for g in VERDICTS:
        if any(c[(g, p)] for p in VERDICTS):
            print(g.ljust(12) + "".join(str(c[(g, p)]).rjust(9) for p in VERDICTS))


def ask_key():
    """Called when no key can serve a request: paste a NEW key (from a different project) or leave blank to stop."""
    from getpass import getpass
    return getpass("No usable Gemini key. Paste a NEW key (blank = stop; progress is cached): ").strip()


def with_new_key_on_quota(fn, *args):
    from extract import QuotaExhausted, add_key
    while True:
        try:
            return fn(*args)
        except QuotaExhausted:
            k = ask_key()
            if not k:
                print("Stopped. Everything finished so far is cached: call main() again later.")
                raise
            add_key(k)


# ---------------------------------------------------------------- part 1
def part1():
    rows, stores = [], {}
    for sc in SCENARIOS:
        m = MemoryStore()
        for a, c in sc["alias"]:
            m.add_alias(a, c)
        for n in sc["notes"]:
            if n["verdict"] != "NONE":
                rows.append((sc["id"], n["verdict"], m.ingest(to_fact(sc, n))[0]))
        stores[sc["id"]] = m
    bad = [r for r in rows if r[1] != r[2]]
    print(f"\n=== PART 1: resolver only (gold facts) ===\nverdict accuracy: {pct(len(rows) - len(bad), len(rows))}")
    core = [x for x in rows if x[0] not in DESIGN_IDS]
    print(f"excluding {sorted(DESIGN_IDS)}: {pct(sum(x[1] == x[2] for x in core), len(core))}")
    confusion([(g, p) for _, g, p in rows])
    for sid, g, p in bad:
        print("  MISMATCH", sid, "gold", g, "got", p)
    inv = {sid: m.check_invariants() for sid, m in stores.items() if m.check_invariants()}
    print("invariant violations:", inv or "none")
    qs = [s for s in SCENARIOS if s["q"]]
    ok = sum(grade_values(memory_answer(stores[s["id"]], s), s)[0] for s in qs)
    print(f"as-of accuracy with gold facts: {pct(ok, len(qs))}")
    return rows, stores


# ---------------------------------------------------------------- part 2
def part2():
    from extract import ingest_note
    m = MemoryStore()
    add_aliases(m)
    rows, lat, tok, per_sc, fields = [], [], [], {}, Counter()
    nfield = 0
    for sc in SCENARIOS:
        p_tok = o_tok = 0
        for n in sc["notes"]:
            res, out = with_new_key_on_quota(ingest_note, m, n["text"], n["date"], n["source"], n["rel"])
            pred = res[0]["verdict"] if res else "NONE"
            rows.append((sc["id"], n["verdict"], pred, len(res)))
            lat.append(out["latency_s"])
            p_tok += out.get("prompt_tokens") or 0
            o_tok += out.get("output_tokens") or 0
            if res and n["verdict"] != "NONE":
                f, nfield = res[0]["fact"], nfield + 1
                fields["attribute"] += f.attribute.lower() == n["attr"]
                fields["value"] += f.value == n["value"]
                fields["context"] += f.context.lower() == n["ctx"]
                fields["valid_from"] += f.valid_from == n["vf"]
        per_sc[sc["id"]] = (p_tok, o_tok)
        tok.append((p_tok, o_tok))
    bad = [r for r in rows if r[1] != r[2]]
    print(f"\n=== PART 2: end to end (Gemini extraction + resolver) ===")
    print(f"verdict accuracy: {pct(len(rows) - len(bad), len(rows))}")
    core = [x for x in rows if x[0] not in DESIGN_IDS]
    print(f"excluding {sorted(DESIGN_IDS)}: {pct(sum(x[1] == x[2] for x in core), len(core))}")
    confusion([(g, p) for _, g, p, _ in rows])
    for sid, g, p, k in bad:
        print("  MISMATCH", sid, "gold", g, "got", p, f"({k} facts extracted)")
    print("extraction field accuracy (non-hedged notes where a fact came back):",
          {k: pct(v, nfield) for k, v in fields.items()})
    hedged = [r for r in rows if r[1] == "NONE"]
    print(f"hedged notes correctly ignored: {pct(sum(r[2] == 'NONE' for r in hedged), len(hedged))}")
    s = sorted(lat)
    print(f"extraction latency per note: p50 {statistics.median(s):.2f}s  p95 {s[int(.95 * (len(s) - 1))]:.2f}s "
          f"(from the original, uncached calls)")
    n_notes = len(rows)
    print(f"tokens per note: prompt avg {sum(t[0] for t in tok) / n_notes:.0f}, "
          f"output avg {sum(t[1] for t in tok) / n_notes:.0f}  ({n_notes} notes)")
    for sid in ("R1", "X2", "C5"):
        n_in = len(next(s for s in SCENARIOS if s["id"] == sid)["notes"])
        print(f"  scenario {sid} ({n_in} notes): prompt {per_sc[sid][0]} + output {per_sc[sid][1]} tokens")
    print("invariants (shared store):", m.check_invariants() or "none")
    return m, rows, per_sc, lat


# ---------------------------------------------------------------- part 3
def part3(m_e2e, gold_stores):
    import chromadb
    from baseline import plain_rag_answer
    col = chromadb.Client().get_or_create_collection("eval_notes")
    docs = [(f"{sc['id']}-{i}", f"[{n['date']}] ({n['source']}) {n['text']}")
            for sc in SCENARIOS for i, n in enumerate(sc["notes"])]
    col.upsert(ids=[d[0] for d in docs], documents=[d[1] for d in docs])

    qs = [s for s in SCENARIOS if s["q"]]
    systems = ["plain_rag", "memorymesh", "memorymesh_gold"]
    tally = {k: Counter() for k in systems}
    by_cat = defaultdict(lambda: {k: Counter() for k in systems})
    detail = []
    for sc in qs:
        question = f"{sc['q']} Answer as of {sc['asof']}."
        rag, _ = with_new_key_on_quota(plain_rag_answer, col, question)
        answers = {"plain_rag": rag,
                   "memorymesh": memory_answer(m_e2e, sc),
                   "memorymesh_gold": memory_answer(gold_stores[sc["id"]], sc)}
        graded = {"plain_rag": grade_text(rag, sc),
                  "memorymesh": grade_values(answers["memorymesh"], sc),
                  "memorymesh_gold": grade_values(answers["memorymesh_gold"], sc)}
        for k in systems:
            ok, stale = graded[k]
            for t in (tally[k], by_cat[sc["cat"]][k]):
                t["n"] += 1
                t["correct"] += ok
                t["stale"] += stale
        detail.append({"id": sc["id"], "cat": sc["cat"], "question": question, "gold": sc["gold"],
                       "answers": answers, "graded": {k: list(v) for k, v in graded.items()}})
    print("\n=== PART 3: as-of questions ===")
    print("correct = gold value present and no known-wrong value;  stale = a known-wrong value appears")
    for k in systems:
        t = tally[k]
        print(f"{k.ljust(16)} correct {pct(t['correct'], t['n'])}   stale {pct(t['stale'], t['n'])}")
    print("\nby category (correct / n):  rag | memorymesh | memorymesh_gold")
    for cat, d in by_cat.items():
        print(f"  {cat.ljust(20)}" + " | ".join(f"{d[k]['correct']}/{d[k]['n']}" for k in systems))
    print("\nCheck the plain_rag rows in the results json by eye: the grader is a regex, not a judge.")
    return detail, tally


def main(gold_only=False, tag="v2"):
    rows1, stores = part1()
    if gold_only:
        return
    m, rows2, per_sc, lat = part2()
    detail, tally = part3(m, stores)
    with open(f"eval_results_{tag}.json", "w", encoding="utf-8") as fh:
        json.dump({"part1": rows1, "part2": rows2, "tokens_per_scenario": per_sc, "latencies_s": lat,
                   "part3": detail, "part3_tally": {k: dict(v) for k, v in tally.items()}},
                  fh, indent=1, ensure_ascii=False)
    print(f"\nsaved eval_results_{tag}.json")


if __name__ == "__main__":
    import sys
    main(gold_only="--gold-only" in sys.argv)
