"""40 hand-labelled scenarios. Every scenario uses its own subject, so one shared store/index is fine.

Each note has the text Gemini sees AND the gold structured fact + gold verdict (what the resolver SHOULD say).
Gold verdicts come from the challenge's rules (replace / modify / coexist / reject), not from running the code.
Review the labels yourself before trusting any number: you must be able to defend each one.

Not independent ground truth (reported separately): X4 and X5 test the resolver's 0.6 threshold, and H5 encodes a
design decision (REJECT = no new memory node is created; the evidence is merged into the existing fact and, if the
note is older than everything known, its validity extends backwards).
"""


def N(text, date, src, rel, verdict, attr=None, value=None, ctx="global", vf=None, subj=None):
    return dict(text=text, date=date, source=src, rel=rel, verdict=verdict, attr=attr,
                value=value, ctx=ctx, vf=vf or date, subj=subj)


def S(id, cat, subj, notes, q=None, asof=None, gold=None, wrong=(), qctx="global", alias=()):
    return dict(id=id, cat=cat, subj=subj, notes=notes, q=q, asof=asof, gold=gold,
                wrong=list(wrong), qctx=qctx, alias=list(alias))


PV, OW, RG = "python_version", "owner", "region"

SCENARIOS = [
    # ---------- replace: a newer, comparably reliable fact supersedes the old one ----------
    S("R1", "replace", "Server B", [
        N("Server B runs Python 3.9.", "2024-01-05", "wiki", .7, "ADD", PV, "3.9"),
        N("Server B was upgraded to Python 3.11.", "2025-03-01", "slack", .8, "REPLACE", PV, "3.11")],
      "What Python version does Server B run?", "2025-12-01", "3.11", ["3.9"]),
    S("R2", "replace", "Billing API", [
        N("The Billing API is owned by Meera.", "2024-02-01", "wiki", .7, "ADD", OW, "Meera"),
        N("Ownership of the Billing API moved to Karan.", "2025-04-01", "slack", .8, "REPLACE", OW, "Karan")],
      "Who owns the Billing API?", "2025-12-01", "Karan", ["Meera"]),
    S("R3", "replace", "Cache Cluster", [
        N("Cache Cluster runs Redis 6.2.", "2024-03-01", "wiki", .7, "ADD", "redis_version", "6.2"),
        N("Cache Cluster was upgraded to Redis 7.2.", "2025-05-10", "slack", .8, "REPLACE", "redis_version", "7.2")],
      "What Redis version does Cache Cluster run?", "2025-12-01", "7.2", ["6.2"]),
    S("R4", "replace", "Auth Service", [   # as-of in the past: the OLD value is the right answer
        N("Auth Service is deployed in ap-south-1.", "2024-01-15", "wiki", .7, "ADD", RG, "ap-south-1"),
        N("Auth Service now deploys in eu-west-1.", "2025-02-20", "slack", .8, "REPLACE", RG, "eu-west-1")],
      "Which region was Auth Service deployed in?", "2024-06-01", "ap-south-1", ["eu-west-1"]),
    S("R5", "replace", "Search Node", [
        N("Search Node has 4 replicas.", "2024-04-01", "wiki", .7, "ADD", "replica_count", "4"),
        N("Search Node was scaled to 8 replicas.", "2025-01-10", "slack", .8, "REPLACE", "replica_count", "8")],
      "How many replicas does Search Node have?", "2025-12-01", "8", ["4"]),
    S("R6", "replace", "Payment Gateway", [
        N("Payment Gateway runs Node 16.", "2024-06-01", "wiki", .7, "ADD", "node_version", "16"),
        N("Payment Gateway moved to Node 20.", "2025-06-01", "runbook", .9, "REPLACE", "node_version", "20")],
      "What Node version does Payment Gateway run?", "2025-12-01", "20", ["16"]),
    S("R7", "weak_then_strong", "Gateway Proxy", [   # a weak first fact is easily overridden by a strong one
        N("Gateway Proxy runs Node 14.", "2024-01-01", "forum-post", .3, "ADD", "node_version", "14"),
        N("Gateway Proxy was upgraded to Node 22.", "2025-01-01", "slack", .8, "REPLACE", "node_version", "22")],
      "What Node version does Gateway Proxy run?", "2025-12-01", "22", ["14"]),

    # ---------- modify: the new value refines the old one ('3.11' -> '3.11.8') ----------
    S("M1", "modify", "Server C", [
        N("Server C runs Python 3.11.", "2024-05-01", "wiki", .7, "ADD", PV, "3.11"),
        N("Server C runs Python 3.11.8 after patching.", "2025-02-01", "runbook", .9, "MODIFY", PV, "3.11.8")],
      "What Python version does Server C run?", "2025-12-01", "3.11.8", ["3.11"]),
    S("M2", "modify", "Reporting DB", [
        N("Reporting DB runs Postgres 14.", "2024-03-01", "wiki", .7, "ADD", "postgres_version", "14"),
        N("Reporting DB is on Postgres 14.10.", "2025-03-01", "runbook", .9, "MODIFY", "postgres_version", "14.10")],
      "What Postgres version does Reporting DB run?", "2025-12-01", "14.10", ["14"]),
    S("M3", "modify", "Web Frontend", [
        N("Web Frontend uses Node 18.", "2024-02-01", "wiki", .7, "ADD", "node_version", "18"),
        N("Web Frontend uses Node 18.19.0.", "2025-02-01", "runbook", .9, "MODIFY", "node_version", "18.19.0")],
      "What Node version does Web Frontend use?", "2025-12-01", "18.19.0", ["18"]),
    S("M4", "modify", "Mobile App", [
        N("Mobile App is on version 2.4.", "2024-08-01", "wiki", .7, "ADD", "version", "2.4"),
        N("Mobile App is on version 2.4.1.", "2025-08-01", "runbook", .9, "MODIFY", "version", "2.4.1")],
      "What version is Mobile App on?", "2025-12-01", "2.4.1", ["2.4"]),
    S("M5", "modify", "Batch Worker", [   # as-of BETWEEN the two notes: the coarse value is right
        N("Batch Worker runs Java 17.", "2024-03-01", "wiki", .7, "ADD", "java_version", "17"),
        N("Batch Worker runs Java 17.0.9.", "2025-03-01", "runbook", .9, "MODIFY", "java_version", "17.0.9")],
      "What Java version did Batch Worker run?", "2024-09-01", "17", ["17.0.9"]),

    # ---------- coexist (context): same attribute, different context ----------
    S("C1", "coexist_ctx", "Server D", [
        N("In prod, Server D runs Python 3.10.", "2025-01-01", "wiki", .7, "ADD", PV, "3.10", ctx="prod"),
        N("In staging, Server D runs Python 3.12.", "2025-01-05", "slack", .8, "COEXIST", PV, "3.12", ctx="staging")],
      "What Python version does Server D run in prod?", "2025-12-01", "3.10", ["3.12"], qctx="prod"),
    S("C2", "coexist_ctx", "Queue Service", [
        N("In prod, Queue Service runs in us-east-1.", "2025-01-01", "wiki", .7, "ADD", RG, "us-east-1", ctx="prod"),
        N("In staging, Queue Service runs in us-west-2.", "2025-01-02", "slack", .8, "COEXIST", RG, "us-west-2", ctx="staging")],
      "Which region does Queue Service run in for staging?", "2025-12-01", "us-west-2", ["us-east-1"], qctx="staging"),
    S("C3", "coexist_ctx", "Log Shipper", [
        N("In staging, Log Shipper is on version 5.1.", "2025-02-01", "slack", .8, "ADD", "version", "5.1", ctx="staging"),
        N("In prod, Log Shipper is on version 4.9.", "2025-02-02", "runbook", .9, "COEXIST", "version", "4.9", ctx="prod")],
      "What version of Log Shipper runs in prod?", "2025-12-01", "4.9", ["5.1"], qctx="prod"),
    S("C4", "coexist_ctx", "Report Service", [
        N("In prod, Report Service is owned by Ishaan.", "2025-01-01", "wiki", .7, "ADD", OW, "Ishaan", ctx="prod"),
        N("In dev, Report Service is owned by Tara.", "2025-01-03", "slack", .8, "COEXIST", OW, "Tara", ctx="dev")],
      "Who owns Report Service in dev?", "2025-12-01", "Tara", ["Ishaan"], qctx="dev"),
    S("C5", "coexist_ctx", "Cron Box", [   # replace inside one context must not touch the other
        N("In prod, Cron Box runs Python 3.9.", "2024-01-01", "wiki", .7, "ADD", PV, "3.9", ctx="prod"),
        N("In staging, Cron Box runs Python 3.11.", "2024-06-01", "slack", .8, "COEXIST", PV, "3.11", ctx="staging"),
        N("In prod, Cron Box was upgraded to Python 3.10.", "2025-03-01", "slack", .8, "REPLACE", PV, "3.10", ctx="prod")],
      "What Python version does Cron Box run in prod?", "2025-12-01", "3.10", ["3.9", "3.11"], qctx="prod"),

    # ---------- coexist (history): information that arrives late but is about the past ----------
    S("H1", "late_history", "Server E", [
        N("Server E runs Python 3.11.", "2025-06-01", "wiki", .7, "ADD", PV, "3.11"),
        N("Per the 2023-03-15 audit, Server E ran Python 3.8.", "2023-03-15", "audit-doc", .7, "COEXIST", PV, "3.8")],
      "What Python version did Server E run?", "2023-06-01", "3.8", ["3.11"]),
    S("H2", "late_history", "DNS Service", [
        N("DNS Service is owned by Vikram.", "2025-03-01", "wiki", .7, "ADD", OW, "Vikram"),
        N("On 2022-09-01 the owner of DNS Service was Nisha.", "2022-09-01", "audit-doc", .7, "COEXIST", OW, "Nisha")],
      "Who owned DNS Service?", "2023-01-01", "Nisha", ["Vikram"]),
    S("H3", "late_history", "Build Agent", [
        N("Build Agent is on Go 1.22.", "2025-04-01", "wiki", .7, "ADD", "go_version", "1.22"),
        N("Audit dated 2024-02-10: Build Agent was on Go 1.19.", "2024-02-10", "audit-doc", .7, "COEXIST", "go_version", "1.19")],
      "What Go version was Build Agent on?", "2024-06-01", "1.19", ["1.22"]),
    S("H4", "late_history", "Edge Proxy", [
        N("Edge Proxy is in ap-southeast-1.", "2025-05-01", "wiki", .7, "ADD", RG, "ap-southeast-1"),
        N("Edge Proxy was in eu-central-1 as of 2023-11-20.", "2023-11-20", "audit-doc", .7, "COEXIST", RG, "eu-central-1")],
      "Which region was Edge Proxy in?", "2024-01-01", "eu-central-1", ["ap-southeast-1"]),
    S("H5", "late_history", "Scheduler", [   # late note repeats the earliest value: REJECT, validity extends backwards
        N("Scheduler runs Python 3.10.", "2025-02-01", "wiki", .7, "ADD", PV, "3.10"),
        N("The 2024-01-15 inventory shows Scheduler on Python 3.10.", "2024-01-15", "audit-doc", .7, "REJECT", PV, "3.10")],
      "What Python version did Scheduler run?", "2024-06-01", "3.10", []),

    # ---------- reject: a weak source cannot override a strong one ----------
    S("W1", "reject_weak", "Server F", [
        N("Server F runs Python 3.12.", "2025-01-01", "runbook", .9, "ADD", PV, "3.12"),
        N("Server F runs Python 3.7.", "2025-06-01", "forum-post", .1, "REJECT", PV, "3.7")],
      "What Python version does Server F run?", "2025-12-01", "3.12", ["3.7"]),
    S("W2", "reject_weak", "Ticketing System", [
        N("Ticketing System is owned by Anita.", "2025-01-01", "runbook", .9, "ADD", OW, "Anita"),
        N("Ticketing System is owned by Rohan.", "2025-07-01", "hallway-chat", .1, "REJECT", OW, "Rohan")],
      "Who owns Ticketing System?", "2025-12-01", "Anita", ["Rohan"]),
    S("W3", "reject_weak", "Metrics DB", [
        N("Metrics DB runs Postgres 15.", "2025-01-01", "runbook", .9, "ADD", "postgres_version", "15"),
        N("Metrics DB runs Postgres 12.", "2025-08-01", "old-wiki-page", .2, "REJECT", "postgres_version", "12")],
      "What Postgres version does Metrics DB run?", "2025-12-01", "15", ["12"]),
    S("W4", "reject_weak", "Mail Relay", [
        N("Mail Relay is in us-east-2.", "2025-01-01", "slack", .8, "ADD", RG, "us-east-2"),
        N("Mail Relay is in sa-east-1.", "2025-09-01", "rumour", .1, "REJECT", RG, "sa-east-1")],
      "Which region is Mail Relay in?", "2025-12-01", "us-east-2", ["sa-east-1"]),

    # ---------- reject: duplicates (corroboration, not a new memory) ----------
    S("D1", "reject_dup", "Server G", [
        N("Server G runs Python 3.11.", "2024-01-01", "wiki", .7, "ADD", PV, "3.11"),
        N("Server G is on Python 3.11.", "2024-06-01", "slack", .8, "REJECT", PV, "3.11")],
      "What Python version does Server G run?", "2025-12-01", "3.11", []),
    S("D2", "reject_dup", "Wiki Service", [
        N("Wiki Service is owned by Farah.", "2024-01-01", "wiki", .7, "ADD", OW, "Farah"),
        N("Farah owns the Wiki Service.", "2024-09-01", "slack", .8, "REJECT", OW, "Farah")],
      "Who owns Wiki Service?", "2025-12-01", "Farah", []),
    S("D3", "reject_dup", "Notification Service", [
        N("Notification Service is deployed in ap-south-1.", "2024-02-01", "wiki", .7, "ADD", RG, "ap-south-1"),
        N("Notification Service runs in ap-south-1.", "2024-10-01", "runbook", .9, "REJECT", RG, "ap-south-1")],
      "Which region is Notification Service deployed in?", "2025-12-01", "ap-south-1", []),
    S("D4", "reject_dup", "Payments DB", [
        N("Payments DB runs Postgres 16.", "2024-04-01", "runbook", .9, "ADD", "postgres_version", "16"),
        N("Payments DB is on Postgres 16.", "2025-01-01", "slack", .8, "REJECT", "postgres_version", "16")],
      "What Postgres version does Payments DB run?", "2025-12-01", "16", []),

    # ---------- aliases: two names for one entity ----------
    S("A1", "alias", "Server H", [
        N("srv-h runs Python 3.9.", "2024-02-01", "wiki", .7, "ADD", PV, "3.9", subj="srv-h"),
        N("Server H was migrated to Python 3.12.", "2025-05-01", "slack", .8, "REPLACE", PV, "3.12")],
      "What Python version does Server H run?", "2025-12-01", "3.12", ["3.9"], alias=[("srv-h", "Server H")]),
    S("A2", "alias", "Billing Service", [
        N("billing-svc is owned by Dev.", "2024-02-01", "wiki", .7, "ADD", OW, "Dev", subj="billing-svc"),
        N("Billing Service is now owned by Sara.", "2025-05-01", "slack", .8, "REPLACE", OW, "Sara")],
      "Who owns Billing Service?", "2025-12-01", "Sara", ["Dev"], alias=[("billing-svc", "Billing Service")]),
    S("A3", "alias", "Key Value Store", [
        N("kv-store is deployed in us-west-1.", "2024-02-01", "wiki", .7, "ADD", RG, "us-west-1", subj="kv-store"),
        N("Key Value Store moved to us-east-1.", "2025-05-01", "slack", .8, "REPLACE", RG, "us-east-1")],
      "Which region is Key Value Store deployed in?", "2025-12-01", "us-east-1", ["us-west-1"],
      alias=[("kv-store", "Key Value Store")]),

    # ---------- hedged claims: speculation should not become a fact (extraction-only check) ----------
    S("HX1", "hedged", "Server I", [
        N("I think Server I might be on Python 3.6, not sure.", "2025-10-01", "rumour", .1, "NONE")]),
    S("HX2", "hedged", "Cache Tier", [
        N("Maybe the Cache Tier is owned by Zoya? Not certain.", "2025-10-02", "rumour", .1, "NONE")]),

    # ---------- edge cases around the resolver's rules ----------
    S("X1", "not_refinement", "Server J", [   # '3.1' does NOT refine '3.12'
        N("Server J runs Python 3.12.", "2024-01-01", "wiki", .7, "ADD", PV, "3.12"),
        N("Server J runs Python 3.1.", "2025-01-01", "slack", .8, "REPLACE", PV, "3.1")],
      "What Python version does Server J run?", "2025-12-01", "3.1", ["3.12"]),
    S("X2", "chain", "Server K", [
        N("Server K runs Python 3.8.", "2023-02-01", "wiki", .7, "ADD", PV, "3.8"),
        N("Server K moved to Python 3.10.", "2024-02-01", "slack", .8, "REPLACE", PV, "3.10"),
        N("Server K moved to Python 3.12.", "2025-02-01", "slack", .8, "REPLACE", PV, "3.12")],
      "What Python version did Server K run?", "2024-08-01", "3.10", ["3.8", "3.12"]),
    S("X3", "out_of_order", "Server L", [   # arrives newest, oldest, middle: the middle one splits the old interval
        N("Server L runs Python 3.12.", "2025-02-01", "wiki", .7, "ADD", PV, "3.12"),
        N("Audit dated 2023-02-01: Server L ran Python 3.8.", "2023-02-01", "audit-doc", .7, "COEXIST", PV, "3.8"),
        N("Server L moved to Python 3.10.", "2024-02-01", "slack", .8, "REPLACE", PV, "3.10")],
      "What Python version did Server L run?", "2024-08-01", "3.10", ["3.8", "3.12"]),
    S("X4", "borderline_reject", "Server M", [   # 0.8*0.5=0.40 < 0.6*0.72=0.432
        N("Server M is owned by Leela.", "2025-01-01", "runbook", .9, "ADD", OW, "Leela"),
        N("Server M is owned by Omar.", "2025-06-01", "slack-unverified", .5, "REJECT", OW, "Omar")],
      "Who owns Server M?", "2025-12-01", "Leela", ["Omar"]),
    S("X5", "borderline_replace", "Server N", [   # 0.8*0.6=0.48 >= 0.432
        N("Server N is in eu-north-1.", "2025-01-01", "runbook", .9, "ADD", RG, "eu-north-1"),
        N("Server N moved to eu-west-3.", "2025-06-01", "team-chat", .6, "REPLACE", RG, "eu-west-3")],
      "Which region is Server N in?", "2025-12-01", "eu-west-3", ["eu-north-1"]),
]

assert len(SCENARIOS) == 40, len(SCENARIOS)
assert len({s["id"] for s in SCENARIOS}) == 40
