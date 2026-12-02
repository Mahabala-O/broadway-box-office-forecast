"""Look and feel for the app, matching Team 7's slide deck.

Bebas Neue headlines, Courier Prime labels, Inter body text, cream paper,
ticket red, taupe context bars and dashed "ticket stub" cards.
"""

from __future__ import annotations

import html as _html

import plotly.graph_objects as go
import streamlit as st

# Deck colors. Light is the slide deck; dark is a charcoal "stage" with cream text.
LIGHT = dict(
    PAPER="#FFF8EF", SAND="#EDE4D3", TICKET="#C8323C", RED="#A8262F", REDBG="#A8262F", TAUPE="#8F7E6A",
    INK="#231A16", MUTED="#5A4D44", RULE="#D9CCB6", BLUSH="#F3E0DD", PINK="#E9C9CC",
    CELL="#FBF4EA", CELL2="#F5EDE1", CELL_BEST="#F2DADB", CELL_LINE="#E8DCCB", SHADOW="rgba(35,26,22,.12)",
    BAND_FILL="rgba(233,201,204,0.70)", PALE_FILL="rgba(143,126,106,0.22)", TAUPE_FILL="rgba(143,126,106,0.18)",
    RED_FILL="rgba(168,38,47,0.14)", SLIDE="#C98A8F",
)
DARK = dict(
    PAPER="#141316", SAND="#1F1D22", TICKET="#C8323C", RED="#F4646B", REDBG="#B32D36", TAUPE="#6E6359",
    INK="#F1EAE0", MUTED="#B9AFA5", RULE="#38343D", BLUSH="#3B2127", PINK="#5C2B33",
    CELL="#1B1A1E", CELL2="#222026", CELL_BEST="#3B2127", CELL_LINE="#35323A", SHADOW="rgba(0,0,0,.5)",
    BAND_FILL="rgba(244,100,107,0.22)", PALE_FILL="rgba(150,138,124,0.25)", TAUPE_FILL="rgba(150,138,124,0.18)",
    RED_FILL="rgba(244,100,107,0.18)", SLIDE="#C07A80",
)
ON_RED = "#FFF8EF"     # text on red, same in both themes
IS_DARK = False
globals().update(LIGHT)


def apply_theme(dark: bool) -> None:
    """Switch this module's colors (used by charts) to the light or dark palette."""
    global IS_DARK
    IS_DARK = bool(dark)
    globals().update(DARK if dark else LIGHT)

MONO = "'Courier Prime', 'Courier New', monospace"
SANS = "'Inter', system-ui, sans-serif"
DISPLAY = "'Bebas Neue', 'Oswald', Impact, sans-serif"


def _clean(s: str) -> str:
    """Collapse indentation so Streamlit never treats HTML as a code block."""
    return " ".join(line.strip() for line in s.strip().splitlines())


def html(s: str) -> None:
    st.html(_clean(s))


def esc(s) -> str:
    return _html.escape(str(s))


def _css() -> str:
    """Stylesheet written against CSS variables, so the same rules serve both themes."""
    (PAPER, SAND, TICKET, RED, REDBG, TAUPE, INK, MUTED, RULE, BLUSH, PINK,
     CELL, CELL2, CELL_BEST, CELL_LINE, SHADOW) = (f"var(--{k.lower()})" for k in (
        "PAPER", "SAND", "TICKET", "RED", "REDBG", "TAUPE", "INK", "MUTED", "RULE", "BLUSH", "PINK",
        "CELL", "CELL2", "CELL_BEST", "CELL_LINE", "SHADOW"))
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Courier+Prime:wght@400;700&family=Inter:wght@400;500;600;700&display=swap');

html, body, .stApp, [data-testid="stAppViewContainer"] {{ background: {PAPER}; }}
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp button, .stApp div {{ font-family: {SANS}; }}
.stApp .eyebrow, .stApp .kicker, .stApp .tag, .stApp .kv, .stApp .source, .stApp .footer, .stApp .footer span,
.stApp .timeline div, .stApp .range-labels, .stApp .range-labels span, .stApp .ticket .stat .k {{ font-family: {MONO} !important; }}
.stApp .headline, .stApp .big, .stApp .num, .stApp .stats .v, .stApp .ticket h1, .stApp .ticket .stat .v,
.stApp .fval, .stApp .fticket .v, .stApp .fstub .d, .stApp .brand {{ font-family: {DISPLAY} !important; }}
.stApp .fticket .k, .stApp .fstub .kind, .stApp .topbar .meta, .stApp a.jump {{ font-family: {MONO} !important; }}
.stApp {{ color: {INK}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu {{ display: none !important; }}
.block-container {{ max-width: 1180px; padding-top: 2.2rem; padding-bottom: 3rem; }}

/* Tabs as ticket buttons */
[data-testid="stTabs"] [role="tablist"] {{ gap: 8px; border-bottom: 2px dashed {RULE}; padding-bottom: 12px; flex-wrap: wrap; }}
[data-testid="stTabs"] [role="tab"] {{
  background: {SAND}; border: 1.5px dashed {TAUPE}; border-radius: 10px; padding: 9px 13px;
  height: auto;
}}
[data-testid="stTabs"] [role="tab"] p {{
  font-family: {MONO} !important; font-weight: 700; text-transform: uppercase;
  letter-spacing: 0.08em; font-size: 0.8rem; color: {INK};
}}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {{ background: {REDBG}; border: 1.5px solid {REDBG}; }}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] p {{ color: {ON_RED}; }}
@media (max-width: 640px) {{
  [data-testid="stTabs"] [role="tablist"] {{ flex-wrap: nowrap; overflow-x: auto; scrollbar-width: none; }}
  [data-testid="stTabs"] [role="tab"] {{ flex: 0 0 auto; padding: 8px 11px; }}
}}
[data-testid="stTabs"] [data-baseweb="tab-highlight"], [data-testid="stTabs"] [data-baseweb="tab-border"],
[data-testid="stTabs"] .react-aria-SelectionIndicator {{ display: none !important; }}

/* Widget labels in the deck's mono style */
[data-testid="stWidgetLabel"] p {{
  font-family: {MONO} !important; font-weight: 700; text-transform: uppercase;
  letter-spacing: 0.12em; font-size: 0.78rem; color: {RED};
}}

/* Segmented controls as separate rounded chips, so they wrap cleanly on phones */
.st-key-plan_model [data-testid="stButtonGroup"] div:has(> button),
.st-key-diag_model [data-testid="stButtonGroup"] div:has(> button),
.st-key-hol_mode [data-testid="stButtonGroup"] div:has(> button) {{ flex-wrap: wrap; gap: 8px; }}
.st-key-plan_model [data-testid="stButtonGroup"] button,
.st-key-diag_model [data-testid="stButtonGroup"] button,
.st-key-hol_mode [data-testid="stButtonGroup"] button {{
  border-radius: 999px !important; margin: 0 !important; border-width: 1.4px !important; padding: 6px 14px !important;
  min-height: 0 !important; }}
.st-key-plan_model [data-testid="stButtonGroup"] button[aria-checked="false"],
.st-key-diag_model [data-testid="stButtonGroup"] button[aria-checked="false"],
.st-key-hol_mode [data-testid="stButtonGroup"] button[aria-checked="false"] {{ border-color: {RULE} !important; }}

/* Inputs follow the theme */
[data-baseweb="input"], [data-baseweb="base-input"], [data-testid="stDateInputField"] {{ background: {SAND} !important; }}
.stApp input {{ color: {INK} !important; }}

/* Components */
.eyebrow {{ font-family: {MONO}; font-weight: 700; letter-spacing: 0.22em; text-transform: uppercase;
  color: {RED}; font-size: 0.82rem; margin: 0 0 0.2rem 0; }}
.headline {{ font-family: {DISPLAY}; color: {INK}; font-size: clamp(2.1rem, 4.6vw, 3.3rem); line-height: 0.98;
  letter-spacing: 0.005em; margin: 0 0 0.5rem 0; font-weight: 400; }}
.headline.sm {{ font-size: clamp(1.7rem, 3.4vw, 2.4rem); }}
.dek {{ font-family: {SANS}; color: {MUTED}; font-size: 1.08rem; line-height: 1.5; margin: 0 0 1rem 0; max-width: 62rem; }}
.section {{ margin-top: 2.6rem; }}
.caption {{ font-family: {SANS}; color: {MUTED}; font-size: 0.98rem; line-height: 1.55; margin: 0.2rem 0 0.8rem 0; max-width: 64rem; }}
.source {{ font-family: {MONO}; color: {MUTED}; font-size: 0.8rem; margin-top: 0.4rem; }}

.ticket {{ display: flex; flex-wrap: wrap; background: {TICKET}; color: {ON_RED}; border-radius: 18px;
  position: relative; overflow: hidden; margin: 0 0 1.6rem 0; }}
.ticket .main {{ flex: 1 1 520px; padding: 22px 30px 20px 30px; }}
.ticket .stub {{ flex: 0 0 300px; padding: 22px 26px; border-left: 2px dashed rgba(255,248,239,0.8); position: relative;
  display: flex; gap: 24px; align-items: center; }}
.ticket .stub:before, .ticket .stub:after {{ content: ""; position: absolute; left: -15px; width: 28px; height: 28px;
  border-radius: 50%; background: {PAPER}; }}
.ticket .stub:before {{ top: -14px; }} .ticket .stub:after {{ bottom: -14px; }}
.ticket .kicker {{ font-family: {MONO}; font-weight: 700; letter-spacing: 0.24em; font-size: 0.78rem; text-transform: uppercase; }}
.ticket h1 {{ font-family: {DISPLAY}; font-weight: 400; font-size: clamp(2.1rem, 4.6vw, 3.3rem); line-height: 0.95;
  margin: 10px 0 8px 0; color: {ON_RED}; padding: 0; }}
.ticket .sub {{ font-size: 1rem; margin: 0 0 8px 0; opacity: 0.95; }}
.ticket .names {{ font-weight: 600; font-size: 0.92rem; opacity: 0.95; }}
.ticket .stat {{ margin: 0; }}
.ticket .stat .k {{ font-family: {MONO}; letter-spacing: 0.2em; font-size: 0.72rem; text-transform: uppercase; }}
.ticket .stat .v {{ font-family: {DISPLAY}; font-size: 2.2rem; line-height: 1; }}
@media (max-width: 760px) {{
  .ticket .stub {{ flex: 1 1 100%; border-left: none; border-top: 2px dashed rgba(255,248,239,0.8);
    display: flex; gap: 26px; padding: 14px 24px; }}
  .ticket .stub:before, .ticket .stub:after {{ display: none; }}
  .ticket .main {{ padding: 20px 22px 16px 22px; }}
}}

.grid {{ display: grid; gap: 16px; }}
.g2 {{ grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); }}
.g3 {{ grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); }}
.g4 {{ grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); }}
.card {{ background: {SAND}; border: 1.6px dashed {RED}; border-radius: 12px; padding: 20px 22px; }}
.card.plain {{ border-color: {TAUPE}; }}
.card.paper {{ background: {PAPER}; }}
.card h4 {{ font-family: {SANS}; font-weight: 700; font-size: 1.08rem; margin: 0 0 8px 0; color: {INK}; padding: 0; }}
.card p {{ margin: 0; line-height: 1.55; color: {MUTED}; font-size: 0.98rem; }}
.card .tag {{ font-family: {MONO}; font-weight: 700; letter-spacing: 0.18em; font-size: 0.74rem; color: {RED};
  text-transform: uppercase; margin-bottom: 8px; }}
.card .num {{ font-family: {DISPLAY}; color: {RED}; font-size: 2.6rem; line-height: 1; margin-bottom: 8px; }}
.hl {{ color: {RED}; font-weight: 700; }}

.stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 18px; margin: 0.6rem 0 0.4rem 0; }}
.stats .s {{ border-left: 4px solid {RED}; padding: 2px 0 2px 16px; }}
.stats .v {{ font-family: {DISPLAY}; color: {RED}; font-size: clamp(2.4rem, 4.4vw, 3.4rem); line-height: 1; }}
.stats .l {{ color: {MUTED}; font-size: 0.98rem; line-height: 1.35; margin-top: 4px; }}

.move {{ background: {PAPER}; border: 1.6px dashed {TAUPE}; border-radius: 10px; padding: 12px 16px; margin: 0.4rem 0 0.4rem 0; }}
.move .tag {{ font-family: {MONO}; font-weight: 700; letter-spacing: 0.18em; font-size: 0.72rem; color: {RED}; text-transform: uppercase; }}
.move p {{ margin: 4px 0 0 0; color: {INK}; line-height: 1.5; }}

.banner {{ background: {SAND}; border-left: 5px solid {RED}; border-radius: 6px; padding: 12px 16px; color: {INK}; margin-bottom: 1rem; }}
.banner.slim {{ padding: 8px 14px; font-size: 0.92rem; }}
.banner b {{ font-family: {MONO}; letter-spacing: 0.12em; text-transform: uppercase; color: {RED}; font-size: 0.82rem; }}

table.deck {{ width: 100%; border-collapse: collapse; font-size: 0.98rem; margin: 0.4rem 0 0.6rem 0; }}
table.deck th {{ background: {REDBG}; color: {ON_RED}; font-weight: 600; padding: 12px 12px; text-align: center; border: 1px solid {CELL_LINE}; }}
table.deck th:first-child, table.deck td:first-child {{ text-align: left; }}
table.deck td {{ padding: 11px 12px; text-align: center; border: 1px solid {CELL_LINE}; background: {CELL}; color: {INK}; }}
table.deck tr:nth-child(even) td {{ background: {CELL2}; }}
table.deck tr.best td {{ background: {CELL_BEST}; color: {RED}; font-weight: 700; }}
.tablewrap {{ overflow-x: auto; }}

.range {{ position: relative; height: 26px; background: {PINK}; border-radius: 13px; margin: 22px 8px 8px 8px; }}
.range .dot {{ position: absolute; top: 50%; width: 44px; height: 44px; border-radius: 50%; background: {RED};
  border: 4px solid {PAPER}; transform: translate(-50%, -50%); }}
.range-labels {{ display: flex; justify-content: space-between; font-family: {MONO}; font-weight: 700; color: {MUTED}; font-size: 0.9rem; }}
.range-labels .mid {{ color: {RED}; }}
.big {{ font-family: {DISPLAY}; color: {INK}; font-size: clamp(3rem, 7vw, 5rem); line-height: 0.95; }}
.big.red {{ color: {RED}; }}
.kv {{ font-family: {MONO}; font-weight: 700; letter-spacing: 0.16em; font-size: 0.76rem; color: {RED}; text-transform: uppercase; margin-top: 6px; }}

.card.planner {{ display: grid; grid-template-columns: 1fr 1.25fr 1.35fr; gap: 22px; align-items: start; }}
@media (max-width: 900px) {{ .card.planner {{ grid-template-columns: 1fr; }} }}
.card.planner p {{ margin-top: 2px; }}
.kvgrid {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px 12px; }}
@media (max-width: 520px) {{ .kvgrid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
.flow {{ display: grid; grid-template-columns: 1fr auto 1fr auto 1fr; gap: 12px; align-items: stretch; }}
.flow .arrow {{ align-self: center; color: {RED}; font-size: 1.6rem; }}
.flow .card ul {{ margin: 6px 0 0 0; padding-left: 1.1rem; color: {INK}; }}
@media (max-width: 760px) {{ .flow {{ grid-template-columns: 1fr; }} .flow .arrow {{ transform: rotate(90deg); justify-self: center; }} }}
.timeline {{ display: flex; border-radius: 8px; overflow: hidden; font-family: {MONO}; font-weight: 700; letter-spacing: 0.16em;
  font-size: 0.8rem; text-transform: uppercase; margin-top: 18px; }}
.timeline div {{ padding: 12px 14px; white-space: nowrap; }}

.cal {{ display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 10px; margin: 0.4rem 0 0.6rem 0; }}
@media (max-width: 1000px) {{ .cal {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }} }}
@media (max-width: 520px) {{ .cal {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
.cal .m {{ background: {PAPER}; border: 1.4px solid {RULE}; border-radius: 10px; padding: 10px 12px 12px 12px; }}
.cal .mn {{ font-family: {DISPLAY}; font-size: 1.5rem; line-height: 1; color: {INK}; }}
.cal .t {{ font-weight: 700; font-size: 0.93rem; color: {INK}; margin: 6px 0 4px 0; line-height: 1.25; }}
.cal .d {{ font-size: 0.84rem; color: {MUTED}; line-height: 1.35; }}
.chip {{ display: inline-block; font-family: {MONO}; font-weight: 700; font-size: 0.66rem; letter-spacing: 0.1em;
  text-transform: uppercase; border-radius: 999px; padding: 3px 8px; margin-top: 6px; white-space: nowrap; }}
.chip.up {{ background: {REDBG}; color: {ON_RED}; }}
.chip.promo {{ background: {INK}; color: {PAPER}; }}
.chip.test {{ background: {TAUPE}; color: {ON_RED}; }}
.chip.stand {{ border: 1.5px solid {RED}; color: {RED}; }}
.chip.hold {{ border: 1.5px solid {TAUPE}; color: {MUTED}; }}
.legend-row {{ display: flex; flex-wrap: wrap; gap: 6px 16px; align-items: center; color: {MUTED}; font-size: 0.86rem; }}
.legend-row .chip {{ margin: 0 6px 0 0; }}
.note {{ color: {MUTED}; font-size: 0.9rem; margin: 0.2rem 0 0.6rem 0; }}
.pill-hint {{ font-family: {MONO}; font-size: 0.74rem; color: {MUTED}; letter-spacing: 0.06em; margin: -4px 0 4px 0; }}
.topbar {{ display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 4px 16px;
  margin: -0.6rem 0 0.6rem 0; }}
.topbar .brand {{ font-size: 1.7rem; color: {INK}; letter-spacing: 0.01em; line-height: 1; }}
.topbar .brand .dot {{ display: inline-block; width: 13px; height: 13px; background: {RED}; border-radius: 3px;
  margin-right: 9px; transform: translateY(-2px); }}
.topbar .meta {{ font-size: 0.76rem; color: {MUTED}; letter-spacing: 0.12em; text-transform: uppercase; }}

.fticket {{ display: flex; background: {TICKET}; color: {ON_RED}; border-radius: 16px; position: relative; overflow: hidden; }}
.fticket .fmain {{ flex: 1 1 auto; padding: 18px 22px 16px 22px; min-width: 0; }}
.fticket .fstub {{ flex: 0 0 118px; border-left: 2px dashed rgba(255,248,239,0.85); padding: 18px 12px; position: relative;
  text-align: center; display: flex; flex-direction: column; justify-content: center; }}
.fticket .fstub:before, .fticket .fstub:after {{ content: ""; position: absolute; left: -13px; width: 24px; height: 24px;
  border-radius: 50%; background: {PAPER}; }}
.fticket .fstub:before {{ top: -12px; }} .fticket .fstub:after {{ bottom: -12px; }}
.fticket .k {{ font-weight: 700; font-size: 0.68rem; letter-spacing: 0.16em; text-transform: uppercase; opacity: 0.92; }}
.fticket .fval {{ font-size: clamp(2.8rem, 6vw, 3.8rem); line-height: 1; margin: 4px 0 8px 0; }}
.fticket .trio {{ display: flex; gap: 26px; flex-wrap: wrap; }}
.fticket .v {{ font-size: 1.7rem; line-height: 1.05; }}
.fticket .fnote {{ font-size: 0.9rem; opacity: 0.95; margin-top: 10px; line-height: 1.4; }}
.fticket .fstub .d {{ font-size: 2.3rem; line-height: 1; margin: 4px 0; }}
.fticket .fstub .kind {{ font-size: 0.68rem; letter-spacing: 0.1em; text-transform: uppercase; margin-top: 6px; line-height: 1.3; }}
@media (max-width: 520px) {{ .fticket .fstub {{ flex-basis: 96px; }} .fticket .fmain {{ padding: 16px; }} }}

.jumps {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 0.2rem 0 0.8rem 0; }}
a.jump {{ font-weight: 700; font-size: 0.74rem; letter-spacing: 0.1em; text-transform: uppercase; color: {INK} !important;
  text-decoration: none !important; border: 1.4px dashed {TAUPE}; border-radius: 999px; padding: 5px 12px; background: {SAND}; }}
a.jump:hover {{ border-color: {RED}; color: {RED} !important; }}
[id^="sec-"] {{ scroll-margin-top: 70px; }}

/* Charts: only the clickable ones get a pointer; nothing looks draggable */
.js-plotly-plot .nsewdrag, .js-plotly-plot .drag {{ cursor: default !important; }}
.st-key-fc_chart .nsewdrag, .st-key-season_chart .nsewdrag, .st-key-wi_chart .nsewdrag {{ cursor: pointer !important; }}

/* ---- a little showmanship ---- */
.curtain {{ position: fixed; inset: 0; z-index: 1000000; display: flex; pointer-events: none; }}
.curtain div {{ flex: 1; background: repeating-linear-gradient(90deg, #7E141C 0 22px, #A8262F 22px 46px, #8E1B24 46px 60px);
  box-shadow: inset 0 -10px 0 #C9A24B; animation: curtain-l 1.5s .35s cubic-bezier(.7,0,.25,1) forwards; }}
.curtain .r {{ animation-name: curtain-r; }}
@keyframes curtain-l {{ to {{ transform: translateX(-104%); }} }}
@keyframes curtain-r {{ to {{ transform: translateX(104%); }} }}
.bulbs {{ display: inline-flex; gap: 4px; margin-right: 10px; transform: translateY(-3px); }}
.bulbs i {{ width: 7px; height: 7px; border-radius: 50%; background: #F2C14E; box-shadow: 0 0 6px #F2C14E;
  animation: bulb 1.6s ease-in-out infinite; }}
.bulbs i:nth-child(2) {{ animation-delay: .2s; }} .bulbs i:nth-child(3) {{ animation-delay: .4s; }}
.bulbs i:nth-child(4) {{ animation-delay: .6s; }} .bulbs i:nth-child(5) {{ animation-delay: .8s; }}
@keyframes bulb {{ 0%, 100% {{ opacity: 1; }} 50% {{ opacity: .25; box-shadow: none; }} }}
.stats .s {{ animation: rise .6s cubic-bezier(.2,.8,.2,1) both; }}
.stats .s:nth-child(2) {{ animation-delay: .08s; }} .stats .s:nth-child(3) {{ animation-delay: .16s; }}
.stats .s:nth-child(4) {{ animation-delay: .24s; }}
@keyframes rise {{ from {{ opacity: 0; transform: translateY(12px); }} to {{ opacity: 1; transform: none; }} }}
.cal .m {{ transition: transform .18s ease, box-shadow .18s ease, border-color .18s ease; }}
.cal .m:hover {{ transform: translateY(-3px) rotate(-.6deg); box-shadow: 0 6px 14px {SHADOW}; border-color: {RED}; }}
.shortlist-head {{ display: flex; flex-wrap: wrap; gap: 6px 18px; align-items: baseline; margin: 18px 0 6px 0; }}
.shortlist {{ display: flex; gap: 10px; flex-wrap: wrap; }}
.ministub {{ background: {REDBG}; color: {ON_RED}; border-radius: 10px; padding: 8px 12px; min-width: 128px;
  border-left: 2px dashed rgba(255,248,239,.8); animation: drop .45s cubic-bezier(.2,.8,.2,1) both; }}
.ministub .k {{ font-family: {MONO} !important; font-weight: 700; font-size: .6rem; letter-spacing: .12em; text-transform: uppercase; opacity: .9; }}
.ministub .d {{ font-family: {DISPLAY} !important; font-size: 1.25rem; line-height: 1.1; }}
.ministub .v {{ font-family: {DISPLAY} !important; font-size: 1.5rem; line-height: 1; }}
.ministub .r {{ font-size: .78rem; opacity: .92; }}
@keyframes drop {{ from {{ opacity: 0; transform: translateY(-16px) rotate(-6deg); }} to {{ opacity: 1; transform: none; }} }}
.stats {{ margin-bottom: 1.2rem; }}
@media (max-width: 560px) {{
  .stats {{ grid-template-columns: 1fr 1fr; gap: 14px 12px; }}
  .stats .s {{ padding-left: 10px; border-left-width: 3px; }}
  .stats .v {{ font-size: 2.1rem; }}
  .stats .l {{ font-size: 0.86rem; }}
  .headline {{ font-size: 2rem; }}
  .headline.sm {{ font-size: 1.6rem; }}
  .dek {{ font-size: 1rem; }}
  .card {{ padding: 16px; }}
  table.deck {{ font-size: 0.86rem; }}
  table.deck th, table.deck td {{ padding: 8px 8px; }}
}}
@media (prefers-reduced-motion: reduce) {{
  .curtain {{ display: none; }}
  .bulbs i, .stats .s, .ministub {{ animation: none !important; }}
  .cal .m:hover {{ transform: none; }}
}}

.footer {{ display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; border-top: 2px dashed {RULE};
  margin-top: 3rem; padding-top: 14px; font-family: {MONO}; color: {MUTED}; font-size: 0.82rem; }}
</style>
"""


def inject_css() -> None:
    pal = DARK if IS_DARK else LIGHT
    keys = ("PAPER", "SAND", "TICKET", "RED", "REDBG", "TAUPE", "INK", "MUTED", "RULE", "BLUSH", "PINK",
            "CELL", "CELL2", "CELL_BEST", "CELL_LINE", "SHADOW")
    root = "".join(f"--{k.lower()}: {pal[k]};" for k in keys)
    scheme = "dark" if IS_DARK else "light"
    # color-scheme tells mobile browsers the page handles its own theme, so they don't auto-darken it
    st.html(f'<style>:root {{ {root} color-scheme: {scheme}; }}</style>' + _css())


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------
def section_head(eyebrow: str, headline: str, dek: str = "", small: bool = False, first: bool = False,
                 anchor: str = "") -> None:
    cls = "headline sm" if small else "headline"
    wrap = "" if first else "section"
    ident = f' id="sec-{anchor}"' if anchor else ""
    brow = f'<div class="eyebrow">{eyebrow}</div>' if eyebrow else ""
    html(f"""<div class="{wrap}"{ident}>{brow}<div class="{cls}">{headline}</div>
             {f'<div class="dek">{dek}</div>' if dek else ''}</div>""")


def caption(text: str) -> None:
    html(f'<div class="caption">{text}</div>')


def producer_move(text: str, tag: str = "Producer move") -> None:
    html(f'<div class="move"><div class="tag">{tag}</div><p>{text}</p></div>')


def source(text: str = "Source: Playbill, via Alex Cookson’s Broadway grosses dataset · CPI: US Bureau of Labor Statistics") -> None:
    html(f'<div class="source">{text}</div>')


def stats(items: list[tuple[str, str]]) -> None:
    body = "".join(f'<div class="s"><div class="v">{v}</div><div class="l">{l}</div></div>' for v, l in items)
    html(f'<div class="stats">{body}</div>')


def cards(items: list[dict], cols: str = "g2", style: str = "") -> None:
    out = []
    for it in items:
        parts = []
        if it.get("num"):
            parts.append(f'<div class="num">{it["num"]}</div>')
        if it.get("tag"):
            parts.append(f'<div class="tag">{it["tag"]}</div>')
        if it.get("title"):
            parts.append(f'<h4>{it["title"]}</h4>')
        parts.append(f'<p>{it["body"]}</p>')
        out.append(f'<div class="card {style}">{"".join(parts)}</div>')
    html(f'<div class="grid {cols}">{"".join(out)}</div>')


def table(header: list[str], rows: list[list[str]], best_row: int | None = None) -> None:
    th = "".join(f"<th>{h}</th>" for h in header)
    trs = []
    for i, r in enumerate(rows):
        cls = ' class="best"' if i == best_row else ""
        trs.append(f"<tr{cls}>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>")
    html(f'<div class="tablewrap"><table class="deck"><thead><tr>{th}</tr></thead><tbody>{"".join(trs)}</tbody></table></div>')


# --------------------------------------------------------------------------
# Plotly styling
# --------------------------------------------------------------------------
PLOT_CONFIG = {"displayModeBar": False, "responsive": True}


def style(fig: go.Figure, height: int = 380, y_title: str = "", x_title: str = "",
          legend: bool = True, ypct: bool = False) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=6, r=16, t=36 if legend else 14, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=MONO, color=INK, size=13), showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    font=dict(family=SANS, size=13, color=INK)),
        hoverlabel=dict(bgcolor=PAPER, font=dict(family=SANS, color=INK, size=13), bordercolor=RULE),
        bargap=0.28,
    )
    fig.update_xaxes(title=dict(text=x_title, font=dict(family=SANS, color=MUTED, size=13)),
                     gridcolor="rgba(0,0,0,0)", zeroline=False, showline=False, ticks="",
                     tickfont=dict(family=MONO, color=INK))
    fig.update_yaxes(title=dict(text=y_title, font=dict(family=SANS, color=MUTED, size=13)),
                     gridcolor=RULE, zeroline=False, showline=False, ticks="",
                     tickfont=dict(family=MONO, color=MUTED),
                     ticksuffix="%" if ypct else "")
    return fig


def plot(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG)
