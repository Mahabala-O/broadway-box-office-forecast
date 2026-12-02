"""Tear-off forecast ticket: a small Streamlit custom component (components v2).

The ticket shows a week's forecast. Dragging the stub to the right, tapping it, or
pressing Enter on it tears it off; the component then sends the ticket's id back to
Python as a trigger value so the app can add that week to a shortlist.
Only HTML built by our own code is passed in; no user input is rendered as HTML.
"""

from __future__ import annotations

import streamlit as st

CSS = """
:host { display: block; }
.tk { display: flex; position: relative; color: #FFF8EF; font-family: Inter, system-ui, sans-serif;
      animation: tk-print .55s cubic-bezier(.2,.8,.2,1) both; }
@keyframes tk-print { from { opacity: 0; transform: translateY(-12px); clip-path: inset(0 0 100% 0); }
                      to { opacity: 1; transform: none; clip-path: inset(0 0 0 0); } }
.main { flex: 1 1 auto; min-width: 0; background: #C8323C; border-radius: 16px 0 0 16px;
        padding: 18px 22px 16px 22px; position: relative; }
.main::before, .main::after { content: ""; position: absolute; right: -12px; width: 24px; height: 24px;
        border-radius: 50%; background: var(--paper, #FFF8EF); z-index: 2; }
.main::before { top: -12px; } .main::after { bottom: -12px; }
.stub { flex: 0 0 120px; background: #C8323C; border-radius: 0 16px 16px 0; border-left: 2px dashed rgba(255,248,239,.85);
        padding: 16px 10px; text-align: center; display: flex; flex-direction: column; justify-content: center;
        cursor: grab; user-select: none; touch-action: pan-y; transform-origin: 0% 100%;
        transition: transform .18s ease, filter .18s ease; outline: none; }
.stub:hover { transform: rotate(-3deg) translateX(2px); filter: brightness(1.05); }
.stub:focus-visible { box-shadow: 0 0 0 3px var(--ink, #231A16); }
.stub.grab { cursor: grabbing; transition: none; }
.tk.torn .stub { animation: tk-tear .7s cubic-bezier(.45,.05,.55,.95) forwards; pointer-events: none; }
@keyframes tk-tear { 0% { transform: none; }
                     25% { transform: translate(6px,-6px) rotate(6deg); }
                     100% { transform: translate(90px, 230px) rotate(40deg); opacity: 0; } }
.tk.torn .main { border-radius: 16px; }
.tk.saved .stub { background: #A8262F; cursor: default; }
.tk.saved .stub:hover { transform: none; filter: none; }
.k { font-family: 'Courier Prime', 'Courier New', monospace; font-weight: 700; font-size: .68rem;
     letter-spacing: .16em; text-transform: uppercase; opacity: .92; }
.fval { font-family: 'Bebas Neue', Impact, sans-serif; font-size: clamp(2.8rem, 6vw, 3.8rem); line-height: 1;
        margin: 4px 0 8px 0; }
.trio { display: flex; gap: 26px; flex-wrap: wrap; }
.v { font-family: 'Bebas Neue', Impact, sans-serif; font-size: 1.7rem; line-height: 1.05; }
.fnote { font-size: .9rem; margin-top: 10px; line-height: 1.4; opacity: .95; }
.d { font-family: 'Bebas Neue', Impact, sans-serif; font-size: 1.9rem; line-height: 1; margin: 4px 0; }
.kind { font-family: 'Courier Prime', 'Courier New', monospace; font-size: .64rem; letter-spacing: .1em;
        text-transform: uppercase; margin-top: 6px; line-height: 1.3; }
.hint { margin-top: 10px; font-family: 'Courier Prime', 'Courier New', monospace; font-weight: 700; font-size: .6rem;
        letter-spacing: .12em; text-transform: uppercase; border: 1.4px dashed rgba(255,248,239,.85);
        border-radius: 999px; padding: 4px 6px; animation: tk-nudge 1.6s ease-in-out 1s 2; }
@keyframes tk-nudge { 0%, 100% { transform: none; } 50% { transform: translateX(5px) rotate(2deg); } }
@media (max-width: 520px) { .stub { flex-basis: 98px; } .main { padding: 16px; } }
@media (prefers-reduced-motion: reduce) {
  .tk, .hint { animation: none !important; }
  .tk.torn .stub { animation: none !important; opacity: 0; }
  .stub, .stub:hover { transition: none; transform: none; }
}
"""

JS = """
export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  let root = parentElement.querySelector(".tk-root");
  if (!root) {
    root = document.createElement("div");
    root.className = "tk-root";
    parentElement.appendChild(root);
  }
  if (root.dataset.sig === data.sig) return;          // same ticket: keep whatever state it is in
  root.dataset.sig = data.sig;
  root.innerHTML = data.html;                          // HTML built by the app itself
  const tk = root.querySelector(".tk");
  const stub = root.querySelector(".stub");
  if (!stub || data.saved) return;

  let done = false, x0 = null, moved = 0;
  const tear = () => {
    if (done) return;
    done = true;
    stub.style.transform = "";
    tk.classList.add("torn");
    setTimeout(() => setTriggerValue("torn", data.id), 650);
  };
  stub.addEventListener("pointerdown", (e) => {
    x0 = e.clientX; moved = 0;
    stub.setPointerCapture(e.pointerId);
    stub.classList.add("grab");
  });
  stub.addEventListener("pointermove", (e) => {
    if (x0 === null) return;
    const dx = Math.max(0, e.clientX - x0);
    moved = Math.max(moved, dx);
    stub.style.transform = `translateX(${dx * 0.6}px) rotate(${dx / 9}deg)`;
    if (dx > 70) { x0 = null; stub.classList.remove("grab"); tear(); }
  });
  const release = () => {
    if (x0 === null) return;
    x0 = null;
    stub.classList.remove("grab");
    if (moved < 6) tear(); else stub.style.transform = "";
  };
  stub.addEventListener("pointerup", release);
  stub.addEventListener("pointercancel", () => { x0 = null; stub.classList.remove("grab"); stub.style.transform = ""; });
  stub.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); tear(); }
  });
}
"""

_ticket = st.components.v2.component("broadway_tear_ticket", css=CSS, js=JS)


def tear_ticket(main_html: str, stub_html: str, ticket_id: str, saved: bool, key: str):
    """Render the ticket; returns the component result (``.torn`` holds the id on the run after a tear)."""
    cls = "tk saved" if saved else "tk"
    label = "Saved to your shortlist" if saved else "Tear off this stub to save the week to your shortlist"
    html = (f'<div class="{cls}"><div class="main">{main_html}</div>'
            f'<div class="stub" role="button" tabindex="0" aria-label="{label}">{stub_html}</div></div>')
    return _ticket(data={"html": html, "id": ticket_id, "saved": saved, "sig": f"{ticket_id}|{saved}|{hash(html)}"},
                   key=key, on_torn_change=lambda: None)
