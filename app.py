"""app.py - Gradio UI for MemoryMesh. State is global (one shared demo store); use Reset between runs.

Logic is unchanged from the plain version; this file only adds a dark "neural mesh" look:
  * THEME / CSS : dark glass panels, cyan-violet accents
  * HEAD        : a small script that draws a live, drifting node network behind the app (canvas, no libraries)
  * graph       : the matplotlib memory graph is restyled to match
"""
import datetime
import inspect

# Free-tier Gradio Spaces run on ZeroGPU, which refuses to start an app that declares no @spaces.GPU function
# ("No @spaces.GPU function detected during startup"). MemoryMesh uses no GPU: Gemini runs through the API and the
# resolver is plain Python/SQLite. This marker is never called, so it allocates no GPU time. The `spaces` package only
# exists on Hugging Face, hence the ImportError guard (local/Colab runs skip it).
try:
    import spaces

    @spaces.GPU(duration=1)
    def _zerogpu_startup_marker():
        return None
except ImportError:
    pass

import chromadb
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import networkx as nx

from store import MemoryStore
from extract import ingest_note, call_gemini, QuotaExhausted
from baseline import plain_rag_answer
from demo_notes import NOTES

_chroma = chromadb.Client()
state = {}


def fresh():
    state["m"] = MemoryStore()
    try:
        _chroma.delete_collection("app_notes")
    except Exception:
        pass
    state["col"] = _chroma.get_or_create_collection("app_notes")
    state["n"] = 0


fresh()

LOG_HEADERS = ["#", "subject", "attribute", "context", "new value", "source", "valid_from", "verdict", "reason"]


def valid_date(s):
    """True only for real ISO dates like 2025-06-01 (ISO strings sort as text, so a bad date would corrupt timelines)."""
    try:
        datetime.date.fromisoformat(s)
        return len(s) == 10
    except ValueError:
        return False


def log_rows():
    return [[d["id"], d["subject"], d["attribute"], d["context"], d["new_value"], d["source"],
             d["valid_from"], d["verdict"], d["reason"]] for d in state["m"].decisions()]


def ingest_one(text, date, source, rel):
    text = (text or "").strip()
    date = (date or "").strip()
    source = (source or "").strip()
    if not text:
        return "Empty note."
    if not valid_date(date):
        return "Date must be YYYY-MM-DD."
    if not source:
        return "Enter a source."
    try:
        res, _ = ingest_note(state["m"], text, date, source, float(rel))
    except QuotaExhausted as e:
        return f"Gemini quota exhausted: {e}"
    state["n"] += 1
    state["col"].add(ids=[str(state["n"])], documents=[f"[{date}] ({source}) {text}"])  # raw note for the baseline
    if not res:
        return "No facts extracted from this note."
    return "\n".join(f"{r['verdict']}: {r['fact'].attribute}={r['fact'].value} "
                     f"[{r['fact'].context}] - {r['reason']}" for r in res)


def do_ingest(text, date, source, rel):
    return ingest_one(text, date, source, rel), log_view()


def load_demo():
    fresh()
    last = ""
    loaded = 0
    for n in NOTES:
        last = ingest_one(n["text"], n["date"], n["source"], n["reliability"])
        if last.startswith("Gemini quota exhausted"):
            break
        loaded += 1
    return f"Loaded {loaded}/{len(NOTES)} demo notes. Last note: {last}", log_view()


def do_reset():
    fresh()
    return "Reset.", []


def facts_on(subject, date):
    subject = (subject or "").strip()
    date = (date or "").strip()
    m = state["m"]
    subj = m.canon(subject).lower()
    return [f for f in m.snapshot(date) if f.subject.lower() == subj]


# ---------- graph (dark palette to match the page) ----------
BG, INK, MUTED = "none", "#e2e8f0", "#94a3b8"
C_SUBJECT, C_VALID, C_PAST, C_FUTURE = "#38bdf8", "#34d399", "#64748b", "#fbbf24"


def msg_fig(text):
    plt.close("all")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    fig.patch.set_alpha(0)
    ax.set_facecolor(BG)
    ax.axis("off")
    ax.text(0.5, 0.5, text, ha="center", color=INK)
    return fig


def draw_graph(subject, date):
    subject = (subject or "").strip()
    date = (date or "").strip()
    m = state["m"]
    subj = m.canon(subject).lower()
    facts = [f for f in m.all_facts() if f.subject.lower() == subj]
    if not facts:
        return msg_fig("no facts for this subject")
    plt.close("all")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    fig.patch.set_alpha(0)
    ax.set_facecolor(BG)
    ax.axis("off")
    G, colors, labels = nx.Graph(), [], {}
    G.add_node("subject")
    labels["subject"] = m.canon(subject)
    colors.append(C_SUBJECT)
    for f in facts:
        G.add_edge("subject", f.id)
        labels[f.id] = f"{f.attribute}={f.value}\n[{f.context}] {f.valid_from}->{f.valid_to or 'now'}"
        if f.valid_from > date:
            colors.append(C_FUTURE)       # not valid yet on this date
        elif f.valid_to is not None and f.valid_to <= date:
            colors.append(C_PAST)         # historical on this date
        else:
            colors.append(C_VALID)        # valid on this date
    pos = nx.spring_layout(G, seed=1, k=1.8)
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.55, edge_color="#475569")
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=colors, node_size=1800,
                           edgecolors="#e2e8f0", linewidths=0.8)
    nx.draw_networkx_labels(
        G, pos, labels=labels, font_size=7, ax=ax, font_color=INK,
        bbox=dict(boxstyle="round,pad=0.25", fc="#0f172a", ec="#334155", alpha=0.92),
    )
    leg = ax.legend(handles=[Patch(color=C_VALID, label=f"valid on {date}"),
                             Patch(color=C_PAST, label="historical"),
                             Patch(color=C_FUTURE, label="not yet valid")],
                    loc="lower left", fontsize=8, facecolor="#0f172a", edgecolor="#334155")
    for t in leg.get_texts():
        t.set_color(INK)
    ax.margins(0.22)
    fig.tight_layout()
    return fig


def lookup(subject, date):
    date = (date or "").strip()
    if not valid_date(date):
        return [], msg_fig("Date must be YYYY-MM-DD.")
    rows = [[f.attribute, f.value, f.context, f.valid_from, f.valid_to or "now", f.source,
             round(f.confidence, 2)] for f in facts_on(subject, date)]
    return rows, draw_graph(subject, date)


def compare(subject, question, date):
    subject = (subject or "").strip()
    question = (question or "").strip()
    date = (date or "").strip()
    if state["n"] == 0:
        return "No notes ingested yet. Load the demo story in Tab 1 first.", "No facts known yet."
    if not question:
        return "Enter a question.", "Enter a question."
    if not valid_date(date):
        return "Date must be YYYY-MM-DD.", "Date must be YYYY-MM-DD."
    q = f"{question} Answer as of {date}."
    try:
        rag, _ = plain_rag_answer(state["col"], q)
    except QuotaExhausted as e:
        rag = f"(quota exhausted: {e})"
    facts = facts_on(subject, date)
    if not facts:
        return rag, "No facts known for this subject on that date."
    canon_subj = state["m"].canon(subject)
    ctx = "\n".join(f"- {f.subject} | {f.attribute} = {f.value} (context: {f.context}, valid {f.valid_from} to "
                    f"{f.valid_to or 'now'}, source: {f.source})" for f in facts)
    prompt = (f"Answer using only these verified facts about {canon_subj}, which are valid on {date}. "
              f"Cite the source in brackets. Be brief.\n\nFacts:\n{ctx}\n\nQuestion: {question}")
    try:
        mm = (call_gemini(prompt, json_mode=False).text or "").strip()
    except QuotaExhausted as e:
        mm = f"(quota exhausted: {e})"
    return rag, mm + "\n\nFacts used:\n" + ctx


# ======================================================================= look and feel
# Gradio 6 only accepts css/head/theme in launch(), and Colab/Spaces may call launch() themselves, so the
# styling and the live background are injected by JS that runs on page load (demo.load(js=...)). That works however
# the app is launched. The theme is applied through a launch() default and is cosmetic only.
import json

THEME = gr.themes.Base(
    primary_hue="cyan", secondary_hue="violet", neutral_hue="slate",
    font=[gr.themes.GoogleFont("Space Grotesk"), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
)

CSS = """
:root, .dark, body, gradio-app {
  --color-accent: #22d3ee !important;
  --body-background-fill: transparent !important;
  --background-fill-primary: rgba(8, 14, 32, 0.55) !important;
  --background-fill-secondary: rgba(8, 14, 32, 0.45) !important;
  --block-background-fill: rgba(8, 14, 32, 0.50) !important;
  --block-border-color: rgba(120, 190, 255, 0.22) !important;
  --block-label-background-fill: transparent !important;
  --input-background-fill: rgba(4, 8, 20, 0.70) !important;
  --input-border-color: rgba(120, 190, 255, 0.25) !important;
  --border-color-primary: rgba(120, 190, 255, 0.22) !important;
  --button-primary-background-fill: linear-gradient(90deg, #06b6d4, #8b5cf6) !important;
  --button-primary-background-fill-hover: linear-gradient(90deg, #22d3ee, #a78bfa) !important;
  --button-primary-text-color: #ffffff !important;
  --button-primary-border-color: transparent !important;
  --button-secondary-background-fill: rgba(30, 41, 80, 0.55) !important;
  --button-secondary-border-color: rgba(120, 190, 255, 0.35) !important;
  --slider-color: #22d3ee !important;
  --table-even-background-fill: rgba(8, 14, 32, 0.40) !important;
  --table-odd-background-fill: rgba(22, 32, 66, 0.40) !important;
  --table-border-color: rgba(120, 190, 255, 0.18) !important;
}
html { background:
    radial-gradient(1100px 650px at 10% -10%, #14286b 0%, transparent 60%),
    radial-gradient(900px 600px at 108% 6%, #34176f 0%, transparent 55%),
    radial-gradient(800px 500px at 50% 120%, #07344a 0%, transparent 60%),
    #060a16 !important; }
body, .gradio-container, .app, main { background: transparent !important; }
gradio-app, .gradio-container { position: relative; z-index: 1; }
.gradio-container { width: 100% !important; max-width: 1400px !important; margin-left: auto !important; margin-right: auto !important; }
footer, footer button, footer a { color: #94a3b8 !important; }
footer { opacity: 0.85; }
.block, .form, .panel { backdrop-filter: blur(7px); border-radius: 14px !important; }
input[type="range"] { accent-color: #22d3ee; }
button.primary { font-weight: 600; box-shadow: 0 0 20px rgba(99, 102, 241, 0.40); }
button[role="tab"] { color: #94a3b8 !important; }
button[role="tab"].selected, button[role="tab"][aria-selected="true"] { color: #67e8f9 !important; }
button[role="tab"].selected::after { background: linear-gradient(90deg, #22d3ee, #a78bfa) !important; }

.mm-hero { display: flex; align-items: center; gap: 18px; padding: 8px 4px 4px; }
.mm-hero svg { flex: none; filter: drop-shadow(0 0 12px rgba(34, 211, 238, 0.65)); }
.mm-title {
  font-size: 2.6rem; font-weight: 700; letter-spacing: -0.02em; margin: 0; line-height: 1.1;
  background: linear-gradient(90deg, #67e8f9, #a78bfa 60%, #f0abfc);
  -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent; color: transparent;
}
.mm-sub { margin: 6px 0 10px; color: #94a3b8; font-size: 0.95rem; }
.mm-chips { display: flex; flex-wrap: wrap; gap: 8px; }
.mm-chip {
  font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em; padding: 3px 11px; border-radius: 999px;
  border: 1px solid currentColor; background: rgba(255, 255, 255, 0.05);
}
.mm-live { display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #34d399;
  margin-right: 8px; box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.7); animation: mmpulse 1.8s infinite; }
@keyframes mmpulse { 70% { box-shadow: 0 0 0 9px rgba(52, 211, 153, 0); } 100% { box-shadow: 0 0 0 0 rgba(52, 211, 153, 0); } }
@media (prefers-reduced-motion: reduce) { .mm-live { animation: none; } }
"""

HERO = """
<div class="mm-hero">
  <svg width="72" height="72" viewBox="0 0 64 64" fill="none" aria-hidden="true">
    <g stroke="#67e8f9" stroke-width="1.4" opacity="0.8">
      <line x1="32" y1="32" x2="12" y2="16"/><line x1="32" y1="32" x2="52" y2="14"/>
      <line x1="32" y1="32" x2="10" y2="44"/><line x1="32" y1="32" x2="54" y2="46"/>
      <line x1="32" y1="32" x2="32" y2="8"/><line x1="32" y1="32" x2="32" y2="57"/>
      <line x1="12" y1="16" x2="10" y2="44"/><line x1="52" y1="14" x2="54" y2="46"/>
    </g>
    <g fill="#0b1020" stroke="#a78bfa" stroke-width="1.6">
      <circle cx="12" cy="16" r="4"/><circle cx="52" cy="14" r="4"/><circle cx="10" cy="44" r="4"/>
      <circle cx="54" cy="46" r="4"/><circle cx="32" cy="8" r="3.5"/><circle cx="32" cy="57" r="3.5"/>
    </g>
    <circle cx="32" cy="32" r="8" fill="#22d3ee"/>
  </svg>
  <div>
    <h1 class="mm-title">MemoryMesh</h1>
    <p class="mm-sub"><span class="mm-live"></span>Stale-knowledge guard: Gemini extracts facts, a deterministic
    resolver decides what to do with them. Shared demo store: press Reset before a fresh run.</p>
    <div class="mm-chips">
      <span class="mm-chip" style="color:#34d399">ADD</span>
      <span class="mm-chip" style="color:#38bdf8">REPLACE</span>
      <span class="mm-chip" style="color:#a78bfa">MODIFY</span>
      <span class="mm-chip" style="color:#fbbf24">COEXIST</span>
      <span class="mm-chip" style="color:#f87171">REJECT</span>
    </div>
  </div>
</div>
"""

# Live background: drifting nodes, a few glowing hub nodes, links between neighbours and to the cursor, and small
# "memory pulses" travelling along links. Plain canvas; pauses when the tab is hidden; still frame if reduced motion.
_BOOT_JS = r"""
if (!document.getElementById('mm-style')) {
  var st = document.createElement('style'); st.id = 'mm-style'; st.textContent = css; document.head.appendChild(st);
}
document.body.classList.add('dark');
if (document.getElementById('mm-bg')) { return; }
var c = document.createElement('canvas');
c.id = 'mm-bg';
c.style.cssText = 'position:fixed;inset:0;width:100%;height:100%;z-index:-1;pointer-events:none;';
document.body.prepend(c);
var x = c.getContext('2d'), W, H, nodes = [], pulses = [], mouse = {x: -999, y: -999};
var dpr = Math.min(window.devicePixelRatio || 1, 2), LINK = 160, HUES = [190, 190, 265, 155];
function size() {
  W = window.innerWidth; H = window.innerHeight;
  c.width = W * dpr; c.height = H * dpr; x.setTransform(dpr, 0, 0, dpr, 0, 0);
  var n = Math.round(Math.min(110, Math.max(45, W * H / 17000)));
  nodes = [];
  for (var i = 0; i < n; i++) nodes.push({
    x: Math.random() * W, y: Math.random() * H,
    vx: (Math.random() - 0.5) * 0.32, vy: (Math.random() - 0.5) * 0.32,
    r: 1.6 + Math.random() * 2.0, h: HUES[Math.floor(Math.random() * HUES.length)], hub: i < 7
  });
  for (var k = 0; k < 7; k++) nodes[k].r = 4.5 + Math.random() * 2;
}
function frame() {
  x.clearRect(0, 0, W, H);
  var i, j, a, b, d, al;
  for (i = 0; i < nodes.length; i++) {
    a = nodes[i]; a.x += a.vx; a.y += a.vy;
    if (a.x < 0 || a.x > W) a.vx *= -1;
    if (a.y < 0 || a.y > H) a.vy *= -1;
  }
  for (i = 0; i < nodes.length; i++) {
    a = nodes[i];
    for (j = i + 1; j < nodes.length; j++) {
      b = nodes[j]; d = Math.hypot(a.x - b.x, a.y - b.y);
      if (d < LINK) {
        al = (1 - d / LINK) * 0.55;
        x.strokeStyle = 'hsla(' + a.h + ',90%,66%,' + al + ')'; x.lineWidth = 0.9;
        x.beginPath(); x.moveTo(a.x, a.y); x.lineTo(b.x, b.y); x.stroke();
        if (Math.random() < 0.0006) pulses.push({a: a, b: b, t: 0});
      }
    }
    d = Math.hypot(a.x - mouse.x, a.y - mouse.y);
    if (d < 190) {
      x.strokeStyle = 'rgba(167,139,250,' + ((1 - d / 190) * 0.7) + ')'; x.lineWidth = 1.1;
      x.beginPath(); x.moveTo(a.x, a.y); x.lineTo(mouse.x, mouse.y); x.stroke();
    }
  }
  for (i = 0; i < nodes.length; i++) {
    a = nodes[i];
    if (a.hub) {
      var g0 = x.createRadialGradient(a.x, a.y, 0, a.x, a.y, 26);
      g0.addColorStop(0, 'hsla(' + a.h + ',95%,70%,0.55)'); g0.addColorStop(1, 'hsla(' + a.h + ',95%,70%,0)');
      x.fillStyle = g0; x.beginPath(); x.arc(a.x, a.y, 26, 0, 6.283); x.fill();
    }
    x.fillStyle = 'hsla(' + a.h + ',95%,72%,0.95)';
    x.beginPath(); x.arc(a.x, a.y, a.r, 0, 6.283); x.fill();
  }
  for (i = pulses.length - 1; i >= 0; i--) {
    var p = pulses[i]; p.t += 0.02;
    if (p.t >= 1) { pulses.splice(i, 1); continue; }
    var px = p.a.x + (p.b.x - p.a.x) * p.t, py = p.a.y + (p.b.y - p.a.y) * p.t;
    var g = x.createRadialGradient(px, py, 0, px, py, 13);
    g.addColorStop(0, 'rgba(240,253,255,1)'); g.addColorStop(1, 'rgba(34,211,238,0)');
    x.fillStyle = g; x.beginPath(); x.arc(px, py, 13, 0, 6.283); x.fill();
  }
}
var still = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
function loop() { if (!document.hidden) frame(); requestAnimationFrame(loop); }
window.addEventListener('resize', size);
window.addEventListener('mousemove', function (e) { mouse.x = e.clientX; mouse.y = e.clientY; });
size();
if (still) { frame(); } else { loop(); }
"""
BOOT_JS = "() => { const css = " + json.dumps(CSS) + ";\n" + _BOOT_JS + "\n}"

# ---------- colour-coded decision log (pandas Styler; falls back to plain rows if anything goes wrong) ----------
VERDICT_COLOR = {"ADD": "#34d399", "REPLACE": "#38bdf8", "MODIFY": "#a78bfa", "COEXIST": "#fbbf24", "REJECT": "#f87171"}


def _vcolor(v):
    c = VERDICT_COLOR.get(v)
    return f"color: {c}; font-weight: 700" if c else ""


def log_view():
    rows = log_rows()
    if not rows:
        return []
    try:
        import pandas as pd
        sty = pd.DataFrame(rows, columns=LOG_HEADERS).style
        return (sty.map if hasattr(sty, "map") else sty.applymap)(_vcolor, subset=["verdict"])
    except Exception:
        return rows


# Gradio 6 takes theme/css/head in launch(); older versions take them in Blocks(). Handle both. launch() defaults
# are patched in so a plain `demo.launch()` (as in Colab) also gets the theme.
_blocks_params = inspect.signature(gr.Blocks.__init__).parameters
_blocks_kw, _launch_kw = {"title": "MemoryMesh"}, {}
for _k, _v in (("theme", THEME),):
    (_blocks_kw if _k in _blocks_params else _launch_kw)[_k] = _v

with gr.Blocks(**_blocks_kw) as demo:
    gr.HTML(HERO)
    with gr.Tab("1. Ingest + decision log"):
        text = gr.Textbox(label="Note", lines=2, placeholder="Server A was migrated to Python 3.12 last night.")
        with gr.Row():
            date = gr.Textbox(label="Note date (YYYY-MM-DD)", value="2025-06-01")
            source = gr.Textbox(label="Source", value="slack")
            rel = gr.Slider(0.05, 1.0, value=0.8, step=0.05, label="Source reliability")
        with gr.Row():
            b_ing = gr.Button("Ingest note", variant="primary")
            b_demo = gr.Button("Load demo story (9 notes)")
            b_reset = gr.Button("Reset")
        summary = gr.Textbox(label="Resolver verdicts", lines=4)
        log = gr.Dataframe(headers=LOG_HEADERS, wrap=True, interactive=False)
        b_ing.click(do_ingest, [text, date, source, rel], [summary, log])
        b_demo.click(load_demo, None, [summary, log])
        b_reset.click(do_reset, None, [summary, log])
    with gr.Tab("2. As-of lookup + graph"):
        with gr.Row():
            subj2 = gr.Textbox(label="Subject", value="Server A")
            date2 = gr.Textbox(label="As of date", value="2025-11-01")
        b_look = gr.Button("Look up", variant="primary")
        tbl = gr.Dataframe(headers=["attribute", "value", "context", "valid_from", "valid_to", "source",
                                    "confidence"], interactive=False)
        plot = gr.Plot()
        b_look.click(lookup, [subj2, date2], [tbl, plot])
    with gr.Tab("3. Plain RAG vs MemoryMesh"):
        with gr.Row():
            subj3 = gr.Textbox(label="Subject (the entity the question is about)", value="Server A")
            date3 = gr.Textbox(label="As of date", value="2024-07-01")
        q3 = gr.Textbox(label="Question", value="What Python version did Server A run?")
        b_cmp = gr.Button("Compare", variant="primary")
        with gr.Row():
            o_rag = gr.Textbox(label="Plain RAG (raw notes, no resolution)", lines=8)
            o_mm = gr.Textbox(label="MemoryMesh (resolved facts valid on that date)", lines=8)
        b_cmp.click(compare, [subj3, q3, date3], [o_rag, o_mm])
    # injects the CSS + live background when the page loads (works however launch() is called)
    demo.load(fn=None, inputs=None, outputs=None, js=BOOT_JS)


_orig_launch = demo.launch


def _launch(*a, **kw):
    for k, v in _launch_kw.items():
        kw.setdefault(k, v)
    return _orig_launch(*a, **kw)


demo.launch = _launch

if __name__ == "__main__":
    demo.launch()
