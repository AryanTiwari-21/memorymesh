"""MemoryMesh core: a temporal, provenance-tracking fact store with a deterministic resolver.

No LLM in this file. Verdicts: ADD (first fact), REPLACE, MODIFY, COEXIST, REJECT.
Validity intervals are half-open: [valid_from, valid_to). valid_to NULL = currently valid.
Dates are ISO strings (YYYY-MM-DD), which sort correctly as text.
"""
import sqlite3
from dataclasses import dataclass
from typing import Optional

THRESH = 0.6               # a newer fact must reach 60% of the old fact's score to replace it
CORROBORATION_BUMP = 0.05  # confidence boost when another source repeats a fact

SCHEMA = """
CREATE TABLE IF NOT EXISTS facts(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  subject TEXT NOT NULL, attribute TEXT NOT NULL, value TEXT NOT NULL,
  context TEXT NOT NULL DEFAULT 'global',
  valid_from TEXT NOT NULL, valid_to TEXT,
  confidence REAL NOT NULL, source TEXT NOT NULL, reliability REAL NOT NULL);
CREATE TABLE IF NOT EXISTS corroborations(fact_id INTEGER, source TEXT NOT NULL, ts TEXT);
CREATE TABLE IF NOT EXISTS decisions(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  subject TEXT, attribute TEXT, context TEXT, new_value TEXT, source TEXT, valid_from TEXT,
  verdict TEXT NOT NULL, old_fact_id INTEGER, reason TEXT);
CREATE TABLE IF NOT EXISTS aliases(alias TEXT PRIMARY KEY, canonical TEXT NOT NULL);
"""


@dataclass
class Fact:
    subject: str
    attribute: str
    value: str
    valid_from: str
    source: str
    context: str = "global"
    confidence: float = 0.8
    reliability: float = 0.5
    valid_to: Optional[str] = None
    id: Optional[int] = None

    @property
    def score(self) -> float:
        return self.confidence * self.reliability


def refines(new: str, old: str) -> bool:
    """'3.12.4' refines '3.12'; '3.12' does not refine '3.1'."""
    return new != old and new.startswith(old) and new[len(old)] in ".-_ "


class MemoryStore:
    def __init__(self, path: str = ":memory:"):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    # ---------- helpers ----------
    def add_alias(self, alias: str, canonical: str) -> None:
        self.db.execute("INSERT OR REPLACE INTO aliases VALUES(?,?)",
                        (alias.lower().strip(), canonical.strip()))
        self.db.commit()

    def canon(self, subject: str) -> str:
        s = subject.strip()
        row = self.db.execute("SELECT canonical FROM aliases WHERE alias=?", (s.lower(),)).fetchone()
        return row["canonical"] if row else s

    @staticmethod
    def _to_fact(r) -> Fact:
        return Fact(subject=r["subject"], attribute=r["attribute"], value=r["value"],
                    valid_from=r["valid_from"], source=r["source"], context=r["context"],
                    confidence=r["confidence"], reliability=r["reliability"],
                    valid_to=r["valid_to"], id=r["id"])

    def _rows(self, subject, attribute, context):
        """Non-empty intervals for one key, oldest first."""
        q = """SELECT * FROM facts WHERE subject=? COLLATE NOCASE AND attribute=? COLLATE NOCASE
               AND context=? AND (valid_to IS NULL OR valid_to > valid_from)
               ORDER BY valid_from, id"""
        return [self._to_fact(r) for r in self.db.execute(q, (subject, attribute, context))]

    def _insert(self, f: Fact) -> int:
        cur = self.db.execute(
            "INSERT INTO facts(subject,attribute,value,context,valid_from,valid_to,confidence,source,reliability)"
            " VALUES(?,?,?,?,?,?,?,?,?)",
            (f.subject, f.attribute, f.value, f.context, f.valid_from, f.valid_to,
             f.confidence, f.source, f.reliability))
        f.id = cur.lastrowid
        return f.id

    def _corroborate(self, fact_id: int, f: Fact) -> None:
        self.db.execute("INSERT INTO corroborations VALUES(?,?,?)", (fact_id, f.source, f.valid_from))
        self.db.execute("UPDATE facts SET confidence=MIN(1.0, confidence+?) WHERE id=?",
                        (CORROBORATION_BUMP, fact_id))

    def _finish(self, f: Fact, verdict: str, reason: str, old_id: Optional[int]):
        self.db.execute(
            "INSERT INTO decisions(subject,attribute,context,new_value,source,valid_from,verdict,old_fact_id,reason)"
            " VALUES(?,?,?,?,?,?,?,?,?)",
            (f.subject, f.attribute, f.context, f.value, f.source, f.valid_from, verdict, old_id, reason))
        self.db.commit()
        return verdict, reason

    # ---------- the resolver ----------
    def ingest(self, f: Fact):
        """Decide what a new fact means against existing memory. Returns (verdict, reason)."""
        f.subject = self.canon(f.subject)
        f.valid_to = None
        rows = self._rows(f.subject, f.attribute, f.context)

        # 1. nothing known for this key
        if not rows:
            other = self.db.execute(
                "SELECT 1 FROM facts WHERE subject=? COLLATE NOCASE AND attribute=? COLLATE NOCASE LIMIT 1",
                (f.subject, f.attribute)).fetchone()
            self._insert(f)
            if other:
                return self._finish(f, "COEXIST", "same attribute exists in a different context", None)
            return self._finish(f, "ADD", "no prior memory", None)

        # 2. information older than everything we know -> keep as a historical window
        containing = next((r for r in rows if r.valid_from <= f.valid_from
                           and (r.valid_to is None or f.valid_from < r.valid_to)), None)
        if containing is None:
            earliest = rows[0]
            if earliest.value == f.value:
                self.db.execute("UPDATE facts SET valid_from=? WHERE id=?", (f.valid_from, earliest.id))
                self._corroborate(earliest.id, f)
                return self._finish(f, "REJECT", "duplicate of earliest value; validity extended backwards", earliest.id)
            f.valid_to = earliest.valid_from
            self._insert(f)
            return self._finish(f, "COEXIST", "older information kept as a historical window", earliest.id)

        # 3. the new fact lands inside a known interval
        old = containing
        if old.value == f.value:
            self._corroborate(old.id, f)
            return self._finish(f, "REJECT", "duplicate; recorded as corroboration", old.id)
        if refines(f.value, old.value):
            verdict, reason = "MODIFY", f"'{f.value}' refines '{old.value}'"
        elif f.score >= THRESH * old.score:
            verdict, reason = "REPLACE", (f"'{f.value}' supersedes '{old.value}' "
                                          f"(score {f.score:.2f} vs {old.score:.2f})")
        else:
            return self._finish(f, "REJECT", (f"weaker source: score {f.score:.2f} "
                                              f"vs {old.score:.2f} for '{old.value}'"), old.id)
        f.valid_to = old.valid_to                       # new fact inherits the end of the interval it splits
        self.db.execute("UPDATE facts SET valid_to=? WHERE id=?", (f.valid_from, old.id))
        self._insert(f)
        return self._finish(f, verdict, reason, old.id)

    # ---------- queries ----------
    def as_of(self, subject, attribute, t, context=None):
        q = """SELECT * FROM facts WHERE subject=? COLLATE NOCASE AND attribute=? COLLATE NOCASE
               AND valid_from<=? AND (valid_to IS NULL OR ?<valid_to)"""
        args = [self.canon(subject), attribute, t, t]
        if context:
            q += " AND context=?"
            args.append(context)
        return [self._to_fact(r) for r in self.db.execute(q, args)]

    def history(self, subject, attribute, context="global"):
        return self._rows(self.canon(subject), attribute, context)

    def snapshot(self, t):
        """Everything believed to be true on date t."""
        q = "SELECT * FROM facts WHERE valid_from<=? AND (valid_to IS NULL OR ?<valid_to) ORDER BY subject, attribute"
        return [self._to_fact(r) for r in self.db.execute(q, (t, t))]

    def all_facts(self):
        return [self._to_fact(r) for r in self.db.execute(
            "SELECT * FROM facts WHERE valid_to IS NULL OR valid_to > valid_from ORDER BY subject, attribute, valid_from")]

    def decisions(self):
        return [dict(r) for r in self.db.execute("SELECT * FROM decisions ORDER BY id")]

    def check_invariants(self):
        """Returns a list of violations (empty = healthy). Used by tests and by the UI."""
        problems = []
        keys = self.db.execute(
            "SELECT DISTINCT lower(subject) s, lower(attribute) a, context c FROM facts").fetchall()
        for k in keys:
            rows = self._rows(k["s"], k["a"], k["c"])
            if not rows:
                continue
            current = [r for r in rows if r.valid_to is None]
            if len(current) != 1 or rows[-1].valid_to is not None:
                problems.append(("I1", tuple(k), "need exactly one current fact, and it must be the latest"))
            for a, b in zip(rows, rows[1:]):
                if a.valid_to != b.valid_from:
                    problems.append(("I2/I3", tuple(k), f"gap or overlap: {a.valid_to} vs {b.valid_from}"))
        return problems
