"""Demo story: one server's history, with deliberate conflicts. Each note: text, date, source, reliability."""
NOTES = [
    {"text": "Server A runs Python 3.10.", "date": "2024-01-10", "source": "wiki", "reliability": 0.7},
    {"text": "Server A is owned by Priya.", "date": "2024-02-01", "source": "wiki", "reliability": 0.7},
    {"text": "Server A was migrated to Python 3.12 last night.", "date": "2025-06-01", "source": "slack", "reliability": 0.8},
    {"text": "Server A is now owned by Rahul.", "date": "2025-07-01", "source": "slack", "reliability": 0.8},
    # stale wiki page edited late, low reliability -> should be REJECTED
    {"text": "Server A runs Python 3.8.", "date": "2025-08-01", "source": "old-wiki-page", "reliability": 0.2},
    # refinement -> MODIFY
    {"text": "Server A is on Python 3.12.4.", "date": "2025-09-01", "source": "runbook", "reliability": 0.9},
    # different context -> COEXIST
    {"text": "In staging, Server A runs Python 3.13.", "date": "2025-09-10", "source": "slack", "reliability": 0.8},
    # weak rumour -> REJECT
    {"text": "I heard Server A might be on Python 3.9, not sure.", "date": "2025-10-01", "source": "rumour", "reliability": 0.1},
    # late-arriving old fact -> COEXIST as history
    {"text": "In 2023 Server A ran Python 3.8.", "date": "2023-05-01", "source": "audit-doc", "reliability": 0.7},
]

QUESTIONS = [
    ("What Python version does Server A run?", "2025-11-01"),
    ("What Python version did Server A run?", "2024-07-01"),
    ("Who owns Server A?", "2025-11-01"),
]