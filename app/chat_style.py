"""Look of the Assistant's chat box: rounded composer, large mic on the right, 'Listening' animation.

Targets Streamlit's data-testid attributes (checked against Streamlit 1.67). If a future version renames them,
the chat box still works and only falls back to the default look.
"""
import html

import streamlit as st

MIC_SIZE_PX = 52  # change this to make the microphone button bigger or smaller

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --pv-mic: __MIC__px; --pv-accent: #4f46e5; --pv-live: #dc2626; --pv-tts: #0f9f8f;
  --pv-surface: #ffffff; --pv-raised: #eceae4; --pv-line: #e2dfd8; --pv-muted: #62646c;
  --pv-user-bg: #16171b; --pv-user-text: #f7f6f3; --pv-speak-bg: #eeedfd; --pv-speak-line: #c9c6f7; --pv-accent-text: #4338ca;
  --pv-ok: #16a34a; --pv-ok-bg: #e7f6ec; --pv-ok-line: #bfe5cb; --pv-ok-text: #166534; }
@media (prefers-color-scheme: dark) { :root {
  --pv-accent: #6359f0; --pv-surface: #1a1c21; --pv-raised: #24272e; --pv-line: #2b2e36; --pv-muted: #9a9da6;
  --pv-user-bg: #2a2d35; --pv-user-text: #ecedef; --pv-speak-bg: #1c1b33; --pv-speak-line: #3b3780; --pv-accent-text: #a9a3ff;
  --pv-ok: #4ade80; --pv-ok-bg: #13261a; --pv-ok-line: #1f4a2c; --pv-ok-text: #86efac; } }
html, body, [data-testid="stApp"] { font-family: Inter, system-ui, sans-serif; }
h1, h2, h3, .pv-brand, .pv-title { font-family: 'Space Grotesk', Inter, sans-serif; }
.pv-mono { font-family: 'JetBrains Mono', ui-monospace, monospace; }

/* header: title + subtitle on the left, status on the right */
.pv-head { display: flex; align-items: center; gap: .8rem; padding: .2rem 0 .9rem; border-bottom: 1px solid var(--pv-line); margin-bottom: .9rem; }
.pv-head .pv-logo { width: 38px; height: 38px; border-radius: 11px; background: var(--pv-accent); display: flex; align-items: center; justify-content: center; flex: none; }
.pv-head .pv-title { margin: 0; font-size: 1.25rem; font-weight: 600; line-height: 1.2; }
.pv-head .pv-sub { font-size: .8rem; color: var(--pv-muted); }
.pv-pill { display: inline-flex; align-items: center; gap: .45rem; margin-left: auto; height: 34px; padding: 0 .9rem; border-radius: 999px; font-size: .8rem; font-weight: 600;
  background: var(--pv-ok-bg); color: var(--pv-ok-text); border: 1px solid var(--pv-ok-line); white-space: nowrap; }
.pv-pill i { width: 8px; height: 8px; border-radius: 50%; background: var(--pv-ok); }
.pv-pill.warn { background: rgba(245,158,11,.16); border-color: rgba(245,158,11,.6); color: inherit; }
.pv-pill.warn i { background: #f59e0b; }

/* bubbles: you on the right in a dark bubble, the assistant on the left with an accent avatar */
[data-testid="stChatMessage"] { background: transparent !important; padding: .3rem 0 !important; gap: .75rem; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { flex-direction: row-reverse; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageAvatarUser"] { display: none; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
  flex: 0 1 auto; max-width: 78%; margin-left: auto; padding: .7rem 1rem; border-radius: 18px 18px 4px 18px;
  background: var(--pv-user-bg); color: var(--pv-user-text); }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] * { color: inherit; }
[data-testid="stChatMessageAvatarAssistant"] { background: var(--pv-accent) !important; color: #fff !important; border-radius: 50% !important; }
[data-testid="stChatMessageAvatarAssistant"] * { color: #fff !important; }

/* reply extras: Text + Voice badge, timing chips, source chips */
.pv-badge { display: inline-flex; align-items: center; gap: .35rem; height: 24px; padding: 0 .65rem; border-radius: 999px; background: var(--pv-raised);
  font-size: .72rem; font-weight: 600; margin-bottom: .35rem; }
.pv-meta { display: flex; flex-wrap: wrap; align-items: center; gap: .45rem; margin: .35rem 0 .2rem; }
.pv-meta .m { display: inline-flex; align-items: center; height: 28px; padding: 0 .65rem; border-radius: 999px; background: var(--pv-raised);
  font-family: 'JetBrains Mono', ui-monospace, monospace; font-size: .72rem; }
.pv-meta .m.fast { background: var(--pv-ok-bg); color: var(--pv-ok-text); font-weight: 500; }
.pv-meta a.m { border: 1px solid var(--pv-line); background: transparent; color: var(--pv-accent-text) !important; font-family: inherit;
  font-size: .78rem; font-weight: 600; text-decoration: none !important; }
.pv-meta a.m:hover { border-color: var(--pv-accent); }

/* the 'Thinking…' progress box becomes a quiet line */
[data-testid="stStatusWidget"], [data-testid="stExpander"] details { border-radius: 14px; }
[data-testid="stChatMessage"] [data-testid="stExpander"] details { border-color: var(--pv-line); background: var(--pv-surface); }

/* toolbar above the chat: voice and the two switches */
[class*="st-key-pv-toolbar"] { padding: .55rem .8rem; border: 1px solid var(--pv-line); border-radius: 16px; background: var(--pv-surface); margin-bottom: .6rem; }

/* status drawer opened from the header pill */
[class*="st-key-pv-status"] [data-testid="stExpander"] details { border-radius: 14px; border-color: var(--pv-line); background: var(--pv-surface); }

/* sidebar: brand, quiet buttons */
[data-testid="stSidebar"] { border-right: 1px solid var(--pv-line); }
.pv-timing { padding: .8rem 1rem; border-radius: 14px; background: var(--pv-surface); border: 1px solid var(--pv-line); margin: .3rem 0 .6rem; }
.pv-timing .t { font-size: .68rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: var(--pv-muted); }
.pv-timing .bar { display: flex; height: 10px; border-radius: 999px; overflow: hidden; background: var(--pv-raised); margin: .5rem 0; }
.pv-timing .bar span:first-child { background: var(--pv-accent); } .pv-timing .bar span:last-child { background: var(--pv-tts); }
.pv-timing .k { display: flex; justify-content: space-between; font-family: 'JetBrains Mono', ui-monospace, monospace; font-size: .7rem; }

/* audio pieces of fast replies are scripts only: take no space */
[class*="st-key-pvsound"] { display: none !important; }

/* link cards: the whole card is clickable */
.pv-cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(190px, 1fr)); gap: .75rem; margin: .4rem 0 .6rem; }
a.pv-card { display: flex; flex-direction: column; gap: .35rem; padding: .7rem; border-radius: 14px; color: inherit !important;
  text-decoration: none !important; border: 1px solid rgba(127,127,127,.28); background: rgba(127,127,127,.05);
  transition: transform .15s, box-shadow .15s, border-color .15s; }
a.pv-card:hover, a.pv-card:focus-visible { transform: translateY(-3px); border-color: var(--pv-accent);
  box-shadow: 0 10px 24px rgba(79,70,229,.20); }
a.pv-card img, a.pv-card .pv-noimg { width: 100%; height: 150px; object-fit: contain; border-radius: 10px; background: #fff; }
a.pv-card .pv-noimg { display: flex; align-items: center; justify-content: center; font-size: 2rem; }
a.pv-card .pv-title { font-weight: 600; line-height: 1.3; display: -webkit-box; -webkit-line-clamp: 2;
  -webkit-box-orient: vertical; overflow: hidden; }
a.pv-card .pv-sub { font-size: .86rem; opacity: .75; }
a.pv-card .pv-go { margin-top: auto; font-weight: 600; font-size: .86rem; color: var(--pv-accent); }

/* composer */
[data-testid="stChatInput"] > div {
  border-radius: 22px; border: 1px solid var(--pv-line); background: var(--pv-surface); padding: .35rem .45rem .35rem .9rem;
  box-shadow: 0 6px 24px rgba(22,23,27,.06); transition: border-color .2s, box-shadow .2s;
}
[data-testid="stChatInput"] > div:focus-within {
  border-color: var(--pv-accent); box-shadow: 0 0 0 4px rgba(79,70,229,.18), 0 8px 28px rgba(17,24,39,.12);
}
/* one row: text on the left, buttons on the right */
[data-testid="stChatInput"] > div > div { background: transparent; flex-direction: row !important;
  flex-wrap: nowrap !important; align-items: center !important; gap: .6rem; }
[data-testid="stChatInput"] > div > div > div:first-child { flex: 1 1 auto; min-width: 0; }
[data-testid="stChatInput"] > div > div > div:last-child { flex: 0 0 auto; width: auto !important; align-items: center; }
[data-testid="stChatInputTextArea"] { font-size: 1.05rem; }

/* microphone */
[data-testid="stChatInputMicButton"] {
  width: var(--pv-mic) !important; height: var(--pv-mic) !important; min-width: var(--pv-mic);
  border-radius: 50% !important; color: #fff !important;
  background: var(--pv-accent) !important;
  box-shadow: 0 4px 14px rgba(79,70,229,.35); transition: transform .15s, box-shadow .15s;
}
[data-testid="stChatInputMicButton"]:hover { transform: scale(1.07); box-shadow: 0 6px 20px rgba(79,70,229,.55); }
[data-testid="stChatInputMicButton"] svg { width: calc(var(--pv-mic) * .48) !important;
  height: calc(var(--pv-mic) * .48) !important; color: #fff !important; fill: currentColor; }
[data-testid="stChatInputSubmitButton"] { width: 40px !important; height: 40px !important; border-radius: 50% !important; }

/* listening: the ✓ (approve) button exists only while recording; the waveform element is always in the page */
[data-testid="stChatInput"]:has([data-testid="stChatInputApproveButton"]) > div {
  border-color: var(--pv-live); animation: pv-glow 1.4s ease-in-out infinite;
}
[data-testid="stChatInput"]:has([data-testid="stChatInputApproveButton"])::before {
  content: "● Listening…  tap ✓ when you finish, ✕ to cancel";
  display: block; width: fit-content; margin: 0 auto .55rem auto; padding: .3rem .95rem; border-radius: 999px;
  font-size: .92rem; font-weight: 600; color: #fff; background: var(--pv-live);
  animation: pv-blink 1.4s ease-in-out infinite;
}
[data-testid="stChatInputApproveButton"], [data-testid="stChatInputCancelButton"] {
  width: 44px !important; height: 44px !important; border-radius: 50% !important;
}
[data-testid="stChatInputApproveButton"] { background: #16a34a !important; color: #fff !important; }
[data-testid="stChatInputApproveButton"] svg { color: #fff !important; fill: currentColor; }
[data-testid="stChatInputCancelButton"] { background: rgba(127,127,127,.18) !important; }

@keyframes pv-glow { 0%,100% { box-shadow: 0 0 0 0 rgba(239,68,68,.45); } 50% { box-shadow: 0 0 0 10px rgba(239,68,68,0); } }
@keyframes pv-blink { 0%,100% { opacity: 1; } 50% { opacity: .65; } }
@media (prefers-reduced-motion: reduce) { [data-testid="stChatInput"] *, [data-testid="stChatInput"]::before { animation: none !important; } }

/* thinking: shown in the reply while the answer is on its way */
.pv-think { display: inline-flex; align-items: center; gap: .7rem; padding: .55rem 1rem; border-radius: 18px 18px 18px 4px;
  background: linear-gradient(110deg, var(--pv-speak-bg) 30%, var(--pv-raised) 50%, var(--pv-speak-bg) 70%);
  background-size: 250% 100%; animation: pv-shimmer 1.8s linear infinite; font-weight: 600; }
.pv-dots { display: inline-flex; gap: 5px; align-items: flex-end; height: 16px; }
.pv-dots i { width: 9px; height: 9px; border-radius: 50%; background: var(--pv-accent);
  animation: pv-bounce 1.1s ease-in-out infinite; }
.pv-dots i:nth-child(2) { animation-delay: .15s; }
.pv-dots i:nth-child(3) { animation-delay: .3s; }
@keyframes pv-bounce { 0%, 60%, 100% { transform: translateY(0); opacity: .55; } 30% { transform: translateY(-7px); opacity: 1; } }
@keyframes pv-shimmer { from { background-position: 120% 0; } to { background-position: -120% 0; } }
@media (prefers-reduced-motion: reduce) { .pv-think, .pv-dots i { animation: none !important; } }
</style>
"""


def thinking(label: str) -> str:
    """HTML for the animated 'thinking' bubble."""
    return (f"<div class='pv-think' role='status'><span class='pv-dots' aria-hidden='true'><i></i><i></i><i></i></span>"
            f"<span>{html.escape(label)}</span></div>")


_WAVE = "M4 10v4M8 7v10M12 4v16M16 7v10M20 10v4"


def header(title: str, subtitle: str, ready: bool, status_text: str) -> None:
    """Page header: logo, title and subtitle on the left, a status pill on the right."""
    st.markdown(
        f"<div class='pv-head'><span class='pv-logo'><svg width='20' height='20' viewBox='0 0 24 24' fill='none' "
        f"stroke='#fff' stroke-width='2.2' stroke-linecap='round' aria-hidden='true'><path d='{_WAVE}'/></svg></span>"
        f"<div><h1 class='pv-title'>{html.escape(title)}</h1><div class='pv-sub'>{html.escape(subtitle)}</div></div>"
        f"<span class='pv-pill{'' if ready else ' warn'}' role='status'><i></i>{html.escape(status_text)}</span></div>",
        unsafe_allow_html=True)


def badge() -> str:
    """HTML for the small 'Text + Voice reply' label above every answer."""
    return ("<span class='pv-badge'>Text <span aria-hidden='true' style='opacity:.5'>+</span> Voice reply</span>")


def meta(first_ms: float | None, total_ms: float | None, voice: str | None, sources) -> str:
    """HTML chips under a finished reply: first-words time, total time, voice used and web sources."""
    chips = []
    if first_ms:
        chips.append(f"<span class='m fast'>first words {first_ms / 1000:.1f}s</span>")
    if total_ms:
        chips.append(f"<span class='m'>total {total_ms / 1000:.1f}s</span>")
    if voice:
        chips.append(f"<span class='m' title='AI-generated voice'>🔊 {html.escape(voice)}</span>")
    for x in sources or []:
        if not str(x.get("url", "")).startswith(("http://", "https://")):  # never turn a scraped link into a script
            continue
        url = html.escape(str(x["url"]), quote=True)
        chips.append(f"<a class='m' href='{url}' target='_blank' rel='noopener noreferrer'>🌐 {html.escape(str(x['name']))}</a>")
    return f"<div class='pv-meta'>{''.join(chips)}</div>" if chips else ""


def timing_card(ms: dict | None) -> str:
    """HTML for the 'Last reply timing' bar: how much of the wait was the LLM and how much the voice."""
    if not ms or not ms.get("total"):
        return ""
    llm, tts_ms = ms.get("llm", 0), ms.get("tts", 0)
    parts = max(llm + tts_ms, 1)
    return (f"<div class='pv-timing'><div class='t'>Last reply timing</div>"
            f"<div class='bar' aria-hidden='true'><span style='width:{llm / parts * 100:.1f}%'></span>"
            f"<span style='width:{tts_ms / parts * 100:.1f}%'></span></div>"
            f"<div class='k'><span>LLM {llm / 1000:.1f}s</span><span>TTS {tts_ms / 1000:.1f}s</span>"
            f"<span>{ms['total'] / 1000:.1f}s</span></div></div>")


def apply() -> None:
    st.markdown(_CSS.replace("__MIC__", str(MIC_SIZE_PX)), unsafe_allow_html=True)
