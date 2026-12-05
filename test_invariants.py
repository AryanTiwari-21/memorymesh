import itertools
import random

from store import Fact, MemoryStore


def F(value, t, src="wiki", rel=0.7, ctx="global", attr="python_version", subj="Server A", conf=0.8):
    return Fact(subject=subj, attribute=attr, value=value, valid_from=t, source=src,
                context=ctx, confidence=conf, reliability=rel)


def timeline(m, **kw):
    return [(f.value, f.valid_from, f.valid_to) for f in m.history(kw.get("subj", "Server A"), "python_version")]


def test_problem_statement_example():
    m = MemoryStore()
    assert m.ingest(F("3.10", "2024-01-01"))[0] == "ADD"
    assert m.ingest(F("3.12", "2025-06-01"))[0] == "REPLACE"
    assert m.as_of("Server A", "python_version", "2024-07-01")[0].value == "3.10"   # historically valid
    assert m.as_of("Server A", "python_version", "2025-07-01")[0].value == "3.12"   # currently valid
    assert m.check_invariants() == []


def test_nothing_before_first_valid_from():
    m = MemoryStore()
    m.ingest(F("3.10", "2024-01-01"))
    assert m.as_of("Server A", "python_version", "2023-12-31") == []


def test_duplicate_is_rejected_and_corroborated():
    m = MemoryStore()
    m.ingest(F("3.10", "2024-01-01"))
    verdict, _ = m.ingest(F("3.10", "2024-01-01", src="slack"))
    assert verdict == "REJECT"
    assert len(m.all_facts()) == 1
    assert m.all_facts()[0].confidence > 0.8


def test_refinement_is_modify():
    m = MemoryStore()
    m.ingest(F("3.12", "2025-01-01"))
    assert m.ingest(F("3.12.4", "2025-03-01"))[0] == "MODIFY"
    assert m.as_of("Server A", "python_version", "2025-04-01")[0].value == "3.12.4"
    assert m.ingest(F("3.1", "2025-05-01", rel=0.9))[0] != "MODIFY"   # '3.1' does not refine '3.12.4'


def test_different_context_coexists():
    m = MemoryStore()
    m.ingest(F("3.12", "2025-01-01", ctx="prod"))
    assert m.ingest(F("3.13", "2025-01-01", ctx="staging"))[0] == "COEXIST"
    values = {f.value for f in m.as_of("Server A", "python_version", "2025-02-01")}
    assert values == {"3.12", "3.13"}


def test_weak_source_cannot_override_strong_one():
    m = MemoryStore()
    m.ingest(F("3.12", "2025-01-01", rel=0.9))
    assert m.ingest(F("3.8", "2025-06-01", rel=0.1))[0] == "REJECT"
    assert m.as_of("Server A", "python_version", "2025-07-01")[0].value == "3.12"


def test_late_arriving_note_becomes_history():
    m = MemoryStore()
    m.ingest(F("3.12", "2025-06-01"))
    assert m.ingest(F("3.10", "2024-01-01"))[0] == "COEXIST"
    assert timeline(m) == [("3.10", "2024-01-01", "2025-06-01"), ("3.12", "2025-06-01", None)]
    assert m.check_invariants() == []


def test_alias_resolves_to_same_entity():
    m = MemoryStore()
    m.add_alias("srv-a", "Server A")
    m.ingest(F("3.10", "2024-01-01", subj="srv-a"))
    assert m.ingest(F("3.12", "2025-06-01", subj="Server A"))[0] == "REPLACE"
    assert m.as_of("srv-a", "python_version", "2025-07-01")[0].value == "3.12"


def test_every_ingest_is_logged_with_a_source():
    m = MemoryStore()
    events = [F("a", "2024-01-01"), F("b", "2024-02-01"), F("b", "2024-02-01"), F("0", "2023-01-01")]
    for e in events:
        m.ingest(e)
    assert len(m.decisions()) == len(events)
    assert all(f.source for f in m.all_facts())


def test_ingesting_same_batch_twice_is_idempotent():
    m = MemoryStore()
    batch = [F("3.10", "2024-01-01"), F("3.12", "2025-06-01"), F("3.12.4", "2025-09-01")]
    for e in batch:
        m.ingest(e)
    before = timeline(m)
    for e in batch:
        m.ingest(F(e.value, e.valid_from, src="again"))
    assert timeline(m) == before


def test_arrival_order_does_not_change_final_state():
    events = [("v1", "2024-01-01"), ("v2", "2024-02-01"), ("v3", "2024-03-01"),
              ("v4", "2024-04-01"), ("v5", "2024-05-01")]
    expected = [("v1", "2024-01-01", "2024-02-01"), ("v2", "2024-02-01", "2024-03-01"),
                ("v3", "2024-03-01", "2024-04-01"), ("v4", "2024-04-01", "2024-05-01"),
                ("v5", "2024-05-01", None)]
    for perm in itertools.permutations(events):
        m = MemoryStore()
        for v, t in perm:
            m.ingest(F(v, t))
        assert timeline(m) == expected, perm


def test_random_stress_keeps_invariants():
    rng = random.Random(7)
    dates = [f"2024-{mo:02d}-01" for mo in range(1, 11)]
    for _ in range(200):
        m = MemoryStore()
        for _ in range(25):
            m.ingest(F(rng.choice(["1", "1.1", "2", "3", "3.4"]), rng.choice(dates),
                       rel=rng.uniform(0.1, 1.0), ctx=rng.choice(["prod", "staging"])))
            assert m.check_invariants() == []
