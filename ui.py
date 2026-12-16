"""
ui.py - look and feel of the dashboard: dark 'graphite + violet' (Obsidian-like) theme,
blueprint-style header with rising flotation bubbles, animated P&ID-style process diagram,
Obsidian-style callouts and an engineering-drawing title block.
All animations are pure CSS and are switched off for people who prefer reduced motion.
"""
import streamlit as st

STYLE = """<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');
:root{--acc:#a78bfa;--acc2:#7f6df2;--teal:#2dd4bf;--amber:#fbbf24;--rose:#fb7185;--line:rgba(128,128,128,.28)}
.block-container{padding-top:1.6rem;max-width:1280px;animation:fadeup .7s ease both}
@keyframes fadeup{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:none}}
@keyframes rise{0%{transform:translateY(0) scale(.6);opacity:0}15%{opacity:.8}100%{transform:translateY(-380px) scale(1.15);opacity:0}}
@keyframes rise2{0%{transform:translateY(0);opacity:0}15%{opacity:.95}100%{transform:translateY(-150px);opacity:0}}
@keyframes flow{to{stroke-dashoffset:-18}}
@keyframes spin{to{transform:rotate(360deg)}}
@keyframes pulse{0%,100%{box-shadow:0 0 0 0 rgba(45,212,191,.55)}70%{box-shadow:0 0 0 9px rgba(45,212,191,0)}}
@keyframes shine{0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}}
@keyframes pop{0%{transform:scale(.85);opacity:0}100%{transform:scale(1);opacity:1}}
@keyframes glow{0%,100%{opacity:.55}50%{opacity:1}}

/* ---------- hero (blueprint grid + bubbles) ---------- */
.hero{position:relative;overflow:hidden;border-radius:18px;padding:30px 36px 28px;margin-bottom:18px;color:#f1eeff;
background:linear-gradient(125deg,#241a4d 0%,#3a2a78 48%,#14485a 100%);background-size:220% 220%;animation:shine 16s ease infinite;
border:1px solid rgba(167,139,250,.38);box-shadow:0 14px 44px rgba(127,109,242,.22)}
.hero::before{content:"";position:absolute;inset:0;pointer-events:none;
background:radial-gradient(rgba(255,255,255,.09) 1px,transparent 1px) 0 0/22px 22px}
.hero>.in{position:relative;z-index:2}
.hb{position:absolute;bottom:-30px;border-radius:50%;z-index:1;border:1.5px solid rgba(255,255,255,.38);
background:rgba(255,255,255,.07);animation:rise linear infinite}
.tagline{font-family:'JetBrains Mono',monospace;font-size:.78rem;letter-spacing:.14em;opacity:.8;text-transform:uppercase;margin-bottom:10px}
.hero-title{font-family:'Inter',sans-serif;font-size:2.25rem;font-weight:800;letter-spacing:-.025em;line-height:1.12;margin:0 0 10px 0;max-width:900px}
.hero-sub{font-size:1.04rem;margin:0;opacity:.9;max-width:820px;line-height:1.5}
.tg{display:inline-block;padding:3px 12px;margin:16px 8px 0 0;border-radius:999px;background:rgba(167,139,250,.18);
border:1px solid rgba(190,170,255,.45);color:#e6dcff;font-size:.8rem;font-family:'JetBrains Mono',monospace}
.live{display:inline-flex;align-items:center;gap:8px;font-family:'JetBrains Mono',monospace;font-size:.74rem;letter-spacing:.1em;
padding:4px 11px;border-radius:999px;border:1px solid rgba(45,212,191,.55);color:#2dd4bf;background:rgba(45,212,191,.08)}
.live i{width:8px;height:8px;border-radius:50%;background:#2dd4bf;animation:pulse 1.8s infinite}

/* ---------- section headers ---------- */
.sec{display:flex;align-items:center;gap:14px;margin:30px 0 12px 0;animation:fadeup .6s ease both}
.sec-n{min-width:36px;height:36px;border-radius:10px;display:flex;align-items:center;justify-content:center;
font-family:'JetBrains Mono',monospace;font-weight:600;background:linear-gradient(135deg,#7f6df2,#a78bfa);color:#fff;
box-shadow:0 4px 16px rgba(127,109,242,.45)}
.sec-t{font-family:'Inter',sans-serif;font-size:1.5rem;font-weight:700;letter-spacing:-.015em;line-height:1.1}
.sec-s{font-size:.86rem;opacity:.62;margin-top:3px}

/* ---------- cards, metrics, tabs ---------- */
div[data-testid="stVerticalBlockBorderWrapper"]{border-radius:14px !important;border-color:var(--line) !important;animation:fadeup .55s ease both}
div[data-testid="stVerticalBlockBorderWrapper"]:has([data-testid="stMetric"]){transition:transform .2s ease,box-shadow .2s ease;
background:linear-gradient(160deg,rgba(127,109,242,.12),rgba(45,212,191,.04))}
div[data-testid="stVerticalBlockBorderWrapper"]:has([data-testid="stMetric"]):hover{transform:translateY(-3px);
box-shadow:0 10px 26px rgba(127,109,242,.28)}
[data-testid="stMetricValue"]{font-family:'JetBrains Mono',monospace;animation:pop .6s ease both}
[data-testid="stMetricLabel"]{opacity:.8}
button[data-baseweb="tab"]{font-weight:600}
div[data-baseweb="tab-panel"]{animation:fadeup .45s ease both}
.stButton>button,.stDownloadButton>button{border-radius:10px;transition:transform .15s ease,box-shadow .15s ease}
.stDownloadButton>button:hover{transform:translateY(-1px);box-shadow:0 6px 18px rgba(127,109,242,.35)}

/* ---------- Obsidian-style callouts ---------- */
div[data-testid="stVerticalBlockBorderWrapper"]:has(.co){border-left-width:4px !important}
div[data-testid="stVerticalBlockBorderWrapper"]:has(.co-note){border-left-color:#7f6df2 !important;background:rgba(127,109,242,.07)}
div[data-testid="stVerticalBlockBorderWrapper"]:has(.co-tip){border-left-color:#2dd4bf !important;background:rgba(45,212,191,.06)}
div[data-testid="stVerticalBlockBorderWrapper"]:has(.co-warn){border-left-color:#fbbf24 !important;background:rgba(251,191,36,.06)}
.co{font-family:'JetBrains Mono',monospace;font-weight:600;font-size:.86rem;letter-spacing:.04em;text-transform:uppercase}
.co-note{color:#a78bfa}.co-tip{color:#2dd4bf}.co-warn{color:#fbbf24}

/* ---------- process diagram (P&ID style) ---------- */
.pfd{width:100%;height:auto;display:block;color:inherit}
.pfd text{fill:currentColor;font-family:'JetBrains Mono',monospace;font-size:13px}
.pfd .small{font-size:11px;opacity:.7}
.pfd .eq{fill:rgba(127,109,242,.10);stroke:#a78bfa;stroke-width:2}
.pfd .liq{fill:rgba(127,109,242,.25)}
.pfd .pipe{fill:none;stroke:#2dd4bf;stroke-width:4;stroke-dasharray:10 8;animation:flow 1s linear infinite}
.pfd .pipe.o{stroke:#fbbf24}
.pfd .pipe.thin{stroke:#a78bfa;stroke-width:2.5}
.pfd .bub{fill:none;stroke:#cbb8ff;stroke-width:1.6;animation:rise2 3.6s ease-in infinite}
.pfd .agit{transform-box:fill-box;transform-origin:center;animation:spin 2.4s linear infinite}
.pfd .dash{fill:none;stroke:rgba(128,128,128,.65);stroke-width:1.5;stroke-dasharray:6 6}
.pfd .ib{fill:rgba(128,128,128,.10);stroke:currentColor;stroke-width:1.6}
.pfd .ib.ss{stroke:#a78bfa;stroke-dasharray:5 4;animation:glow 2.4s ease-in-out infinite}
.pfd .arr{fill:currentColor}
.pfd-wrap{border:1px solid var(--line);border-radius:16px;padding:14px 16px 8px 16px;
background:linear-gradient(180deg,rgba(127,109,242,.07),rgba(45,212,191,.03));margin:8px 0 4px 0}

/* ---------- engineering title block ---------- */
.tb{display:grid;grid-template-columns:2.2fr 1.6fr 1.4fr 1fr .6fr 1fr;border:1.5px solid rgba(128,128,128,.55);border-radius:6px;margin-top:8px;
font-size:.82rem}
.tb>div{padding:8px 12px;border-right:1px solid rgba(128,128,128,.4)}
.tb>div:last-child{border-right:none}
.tb small{display:block;font-family:'JetBrains Mono',monospace;font-size:.62rem;letter-spacing:.1em;opacity:.55;margin-bottom:2px}
@media (max-width:900px){.tb{grid-template-columns:1fr 1fr}.hero-title{font-size:1.7rem}}
@media (prefers-reduced-motion:reduce){*{animation:none !important;transition:none !important}}
</style>"""


def inject_style():
    st.markdown(STYLE, unsafe_allow_html=True)


def hero(n_records):
    # deterministic bubbles: (left %, size px, duration s, delay s)
    spec = [(4, 14, 9, 0), (11, 26, 12, 3), (19, 10, 8, 1), (27, 18, 11, 5), (35, 30, 14, 2), (43, 12, 9, 6),
            (52, 22, 13, 1), (60, 9, 8, 4), (68, 28, 15, 7), (76, 15, 10, 2), (84, 24, 12, 5), (92, 11, 9, 3),
            (96, 20, 13, 8), (47, 16, 11, 9)]
    bubbles = "".join(
        f'<span class="hb" style="left:{l}%;width:{s}px;height:{s}px;animation-duration:{d}s;animation-delay:{dl}s"></span>'
        for l, s, d, dl in spec)
    html = (
        f'<div class="hero">{bubbles}<div class="in">'
        '<div class="tagline">Process analytics · AI-301 · reverse cationic flotation</div>'
        '<div class="hero-title">Silica Soft Sensor for an Iron Ore Flotation Plant</div>'
        '<p class="hero-sub">A machine-learning estimate of the % SiO2 impurity in the iron concentrate, computed every hour '
        'from online process measurements, with the engineering diagnostics needed to judge when to trust it.</p>'
        '<span class="tg">#flotation</span><span class="tg">#hematite-quartz</span><span class="tg">#soft-sensor</span>'
        f'<span class="tg">#{n_records}-hourly-records</span><span class="tg">#chemical-engineering-ML</span>'
        '</div></div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def section(num, title, sub=""):
    st.markdown(
        f'<div class="sec"><div class="sec-n">{num}</div><div><div class="sec-t">{title}</div>'
        f'<div class="sec-s">{sub}</div></div></div>', unsafe_allow_html=True)


def callout_title(kind, text):
    """Call as the first line inside `with st.container(border=True):`."""
    icon = {"note": "◆", "tip": "◇", "warn": "▲"}[kind]
    st.markdown(f'<div class="co co-{kind}">{icon} {text}</div>', unsafe_allow_html=True)


def live_chip(text="LIVE SOFT SENSOR"):
    st.markdown(f'<span class="live"><i></i>{text}</span>', unsafe_allow_html=True)


def _column(x, bubbles):
    b = "".join(f'<circle class="bub" cx="{x + dx}" cy="255" r="{r}" style="animation-delay:{dl}s"/>' for dx, r, dl in bubbles)
    return (f'<rect class="eq" x="{x}" y="80" width="70" height="190" rx="14"/>'
            f'<rect class="liq" x="{x + 2}" y="120" width="66" height="148" rx="11"/>{b}')


PFD_SVG = (
    '<svg class="pfd" viewBox="0 0 1200 320" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Process flow diagram">'
    '<rect class="dash" x="10" y="14" width="940" height="296" rx="14"/>'
    '<text class="small" x="26" y="36">SOFT-SENSOR SYSTEM BOUNDARY</text>'
    # feed
    '<text x="24" y="126" style="font-size:12px">Ground ore pulp</text>'
    '<text class="small" x="24" y="144">hematite +</text><text class="small" x="24" y="158">quartz + water</text>'
    '<path class="pipe" d="M24 200 H128"/><polygon class="arr" points="128,194 140,200 128,206"/>'
    '<text class="small" x="24" y="226">% Fe, % SiO2</text><text class="small" x="24" y="242">flow, density</text>'
    # conditioning tank
    '<rect class="eq" x="140" y="110" width="130" height="130" rx="10"/>'
    '<rect class="liq" x="142" y="150" width="126" height="88" rx="8"/>'
    '<rect class="eq" x="195" y="80" width="20" height="14" rx="3"/>'
    '<line x1="205" y1="94" x2="205" y2="212" stroke="currentColor" stroke-width="3"/>'
    '<g class="agit"><line x1="180" y1="212" x2="230" y2="212" stroke="currentColor" stroke-width="4"/>'
    '<line x1="205" y1="202" x2="205" y2="222" stroke="currentColor" stroke-width="4"/></g>'
    '<text x="157" y="62" text-anchor="middle" style="font-size:12px">pH, starch</text>'
    '<text x="253" y="62" text-anchor="middle" style="font-size:12px">amine</text>'
    '<path class="pipe thin" d="M157 70 V108"/><path class="pipe thin" d="M253 70 V108"/>'
    '<text x="205" y="262" text-anchor="middle">Conditioning</text>'
    '<text class="small" x="205" y="280" text-anchor="middle">pH 9-11 · starch · amine</text>'
    # to columns
    '<path class="pipe" d="M270 200 H338"/><polygon class="arr" points="338,194 350,200 338,206"/>'
    + _column(350, [(18, 5, 0), (35, 4, 1.2), (52, 6, 2.1), (28, 3, 2.8)])
    + _column(440, [(20, 4, 0.6), (38, 6, 1.7), (54, 4, 2.5), (30, 5, 3.1)])
    + _column(530, [(16, 6, 0.3), (33, 4, 1.4), (50, 5, 2.3), (26, 4, 3.3)]) +
    '<path class="pipe thin" d="M420 240 H440"/><path class="pipe thin" d="M510 240 H530"/>'
    '<text x="475" y="296" text-anchor="middle">7 flotation columns (3 drawn)</text>'
    # tailings (froth overflow)
    '<path class="pipe o" d="M385 80 V52 H700"/><path class="pipe o" d="M475 80 V52"/><path class="pipe o" d="M565 80 V52"/>'
    '<polygon class="arr" points="700,46 712,52 700,58"/>'
    '<text x="722" y="56" style="font-size:12px">Tailings (quartz froth)</text>'
    # concentrate and lab
    '<path class="pipe" d="M600 240 H1032"/><polygon class="arr" points="1032,234 1044,240 1032,246"/>'
    '<text x="640" y="228" style="font-size:12px">Iron concentrate (underflow)</text>'
    '<text class="small" x="640" y="262">= model target: % SiO2</text>'
    '<circle class="ib" cx="1070" cy="240" r="26"/>'
    '<text class="small" x="1070" y="237" text-anchor="middle">AI</text><text class="small" x="1070" y="251" text-anchor="middle">301</text>'
    '<text x="1070" y="288" text-anchor="middle" style="font-size:12px">Lab assay</text>'
    '<text class="small" x="1070" y="304" text-anchor="middle">hourly, delayed</text>'
    # soft sensor
    '<path class="dash" d="M600 140 H850"/><text class="small" x="725" y="130" text-anchor="middle">online variables</text>'
    '<circle class="ib ss" cx="880" cy="140" r="28"/>'
    '<text class="small" x="880" y="137" text-anchor="middle">SS</text><text class="small" x="880" y="151" text-anchor="middle">301</text>'
    '<text x="880" y="88" text-anchor="middle" style="font-size:12px">Soft sensor</text>'
    '<text class="small" x="880" y="104" text-anchor="middle">predicts % SiO2</text>'
    '<path class="dash" d="M880 168 V224"/><polygon class="arr" points="874,222 880,234 886,222" style="opacity:.8"/>'
    '</svg>'
)


def process_diagram():
    st.markdown(f'<div class="pfd-wrap">{PFD_SVG}</div>', unsafe_allow_html=True)


def title_block():
    st.markdown(
        '<div class="tb">'
        '<div><small>PROJECT</small>ML soft sensor for silica in iron-ore flotation concentrate</div>'
        '<div><small>PREPARED BY</small>Abdul Rehman · Solan Shah</div>'
        '<div><small>REG. NO.</small>2023-CH-258 · 2023-CH-274</div>'
        '<div><small>DATASET</small>Kaggle · Mining process</div>'
        '<div><small>REV</small>A</div>'
        '<div><small>DATE</small>Dec 2026</div></div>', unsafe_allow_html=True)
