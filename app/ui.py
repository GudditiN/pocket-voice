"""Shared page setup, theme CSS and small layout helpers."""
from __future__ import annotations

import html
import threading

import pandas  # noqa: F401  # loaded here, before the warm-up thread starts: two threads importing pandas at once fail
import streamlit as st

import auth
import models
import monitor
import store
import tts
from config import get_settings

# Neutral translucent greys keep this readable in both light and dark themes.
_CSS = """
<style>
.block-container { padding-top: 1.6rem; max-width: 1100px; }
footer, [data-testid="stDecoration"] { visibility: hidden; }
.pv-hero { padding: 1.3rem 1.6rem; border-radius: 16px; margin-bottom: 1rem;
  background: linear-gradient(135deg, rgba(79,70,229,.20), rgba(20,184,166,.15));
  border: 1px solid rgba(127,127,127,.22); }
.pv-hero h1 { margin: 0; padding: 0; font-size: 2rem; line-height: 1.2; }
.pv-hero p { margin: .35rem 0 0 0; opacity: .8; font-size: 1.02rem; }
.pv-chip { display: inline-block; padding: .22rem .75rem; margin: 0 .45rem .45rem 0; border-radius: 999px;
  font-size: .85rem; border: 1px solid rgba(127,127,127,.35); background: rgba(127,127,127,.10); }
.pv-ok { background: rgba(34,197,94,.16); border-color: rgba(34,197,94,.55); }
.pv-warn { background: rgba(245,158,11,.16); border-color: rgba(245,158,11,.6); }
.pv-bad { background: rgba(239,68,68,.15); border-color: rgba(239,68,68,.55); }
.pv-flow { display: flex; flex-wrap: wrap; gap: .4rem; align-items: center; margin: .2rem 0 1rem 0; opacity: .9; }
.pv-flow span.step { padding: .25rem .7rem; border-radius: 10px; background: rgba(127,127,127,.10);
  border: 1px solid rgba(127,127,127,.25); font-size: .9rem; }
.pv-flow span.arrow { opacity: .5; }
[data-testid="stMetric"] { background: rgba(127,127,127,.08); border: 1px solid rgba(127,127,127,.22);
  border-radius: 12px; padding: .7rem .9rem; }
[data-testid="stChatMessage"] { background: rgba(127,127,127,.07); border-radius: 14px; padding: .8rem 1rem; }
[data-testid="stSidebar"] .pv-brand { font-weight: 700; font-size: 1.15rem; margin-bottom: .2rem; }
.stButton > button[kind="primary"] { border-radius: 10px; font-weight: 600; }
.stButton > button { border-radius: 10px; transition: transform .12s ease, box-shadow .12s ease; }
.stButton > button:hover { transform: translateY(-1px); box-shadow: 0 4px 14px rgba(79,70,229,.25); }
.pv-steps { display: flex; gap: .5rem; margin: .2rem 0 1.2rem 0; flex-wrap: wrap; }
.pv-step { flex: 1; min-width: 150px; padding: .6rem .9rem; border-radius: 12px; font-size: .92rem;
  border: 1px solid rgba(127,127,127,.25); background: rgba(127,127,127,.07); }
.pv-step b { display: inline-block; width: 1.5rem; height: 1.5rem; line-height: 1.5rem; text-align: center;
  border-radius: 50%; margin-right: .5rem; background: rgba(127,127,127,.25); font-size: .8rem; }
.pv-step.done { border-color: rgba(34,197,94,.55); background: rgba(34,197,94,.10); }
.pv-step.done b { background: #22c55e; color: #fff; }
.pv-step.now { border-color: #4f46e5; background: rgba(79,70,229,.14); font-weight: 600; }
.pv-step.now b { background: #4f46e5; color: #fff; }
.pv-card { display: flex; gap: 1rem; align-items: center; padding: .9rem 1.1rem; border-radius: 16px;
  border: 1px solid rgba(127,127,127,.25); background: rgba(127,127,127,.06); margin-bottom: .2rem; }
.pv-card.default { border-color: #4f46e5; background: linear-gradient(135deg, rgba(79,70,229,.14), rgba(20,184,166,.08)); }
.pv-avatar { width: 52px; height: 52px; border-radius: 50%; display: flex; align-items: center; justify-content: center;
  font-size: 1.4rem; font-weight: 700; color: #fff; flex: none;
  background: linear-gradient(135deg, #4f46e5, #14b8a6); }
.pv-card h4 { margin: 0; font-size: 1.1rem; }
.pv-card small { opacity: .75; }
.pv-ring { text-align: center; }
.pv-ring svg { display: block; margin: 0 auto; }
.pv-ring .cap { font-size: .85rem; opacity: .8; margin-top: .2rem; }
.pv-bar { height: 10px; border-radius: 6px; background: rgba(127,127,127,.2); overflow: hidden; margin: .15rem 0 .5rem 0; }
.pv-bar > div { height: 100%; border-radius: 6px; background: linear-gradient(90deg, #4f46e5, #14b8a6); }
.pv-label { font-size: .85rem; opacity: .85; display: flex; justify-content: space-between; }
.pv-tile { padding: .8rem 1rem; border-radius: 14px; border: 1px solid rgba(127,127,127,.25);
  background: rgba(127,127,127,.06); height: 100%; }
.pv-tile.best { border-color: #22c55e; background: rgba(34,197,94,.10); }
.pv-tile h5 { margin: 0 0 .3rem 0; font-size: 1rem; }
.pv-kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: .7rem; margin: .3rem 0 1rem 0; }
.pv-kpi { padding: .85rem 1rem; border-radius: 14px; border: 1px solid rgba(127,127,127,.25);
  background: rgba(127,127,127,.06); border-top: 4px solid #4f46e5; }
.pv-kpi.good { border-top-color: #22c55e; } .pv-kpi.warn { border-top-color: #f59e0b; }
.pv-kpi.bad { border-top-color: #ef4444; } .pv-kpi.teal { border-top-color: #14b8a6; }
.pv-kpi .k { font-size: .78rem; text-transform: uppercase; letter-spacing: .05em; opacity: .7; }
.pv-kpi .v { font-size: 1.7rem; font-weight: 700; line-height: 1.25; }
.pv-kpi .n { font-size: .82rem; opacity: .7; }
.pv-panel-title { font-weight: 600; margin: .2rem 0 0 0; }
.pv-empty { text-align: center; padding: 2rem 1rem; border-radius: 18px; border: 1.5px dashed rgba(127,127,127,.35);
  background: rgba(127,127,127,.05); margin: 1rem 0; }
.pv-empty .big { font-size: 2.6rem; } .pv-empty h3 { margin: .3rem 0; }
.pv-read { font-size: 1.25rem; line-height: 1.7; margin: 0; }
</style>
"""


@st.cache_resource
def _boot() -> bool:
    store.init()
    store.cleanup()
    monitor.start_sampler()
    if get_settings().warm_up:  # the first question shouldn't wait for the model to load
        threading.Thread(target=tts.warm_up, name="voice-warm-up", daemon=True).start()
    return True


def hero(title: str, subtitle: str) -> None:
    st.markdown(f"<div class='pv-hero'><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>",
                unsafe_allow_html=True)


def chips(items: list[tuple[str, str]]) -> None:
    """items: [(text, kind)] where kind is 'ok', 'warn', 'bad' or ''."""
    st.markdown("".join(f"<span class='pv-chip pv-{k}'>{html.escape(t)}</span>" for t, k in items),
                unsafe_allow_html=True)


def flow(steps: list[str]) -> None:
    body = "<span class='arrow'>→</span>".join(f"<span class='step'>{html.escape(s)}</span>" for s in steps)
    st.markdown(f"<div class='pv-flow'>{body}</div>", unsafe_allow_html=True)


def _signature() -> tuple:
    """A cheap fingerprint of everything other pages show: model, language, voices, default and tuning."""
    voices = tts.list_profiles()

    def tuned_at(name: str) -> float:
        try:
            return tts._tuning_file(name).stat().st_mtime
        except OSError:  # not tuned, or removed a moment ago
            return 0.0

    tuned = tuple((p["name"], tuned_at(p["name"])) for p in voices)
    return (models.signature(), tts.active_profile(), tuple((p["name"], p["created"]) for p in voices), tuned)


@st.fragment(run_every=4)
def _watch() -> None:
    """Runs in the background every few seconds. If something changed (on another page or in another tab), refresh
    this page by itself, so nobody has to reload it by hand."""
    current = _signature()
    if current != st.session_state.get("_seen_signature", current):
        st.session_state["_seen_signature"] = current
        st.rerun()


_throttle = auth.Throttle()


def _password_form(label: str, key: str, accept: tuple[str, ...]) -> None:
    """Ask for a password; on success remember the role and rerun. Wrong guesses are throttled."""
    wait = _throttle.locked_for()
    if wait:
        st.error(f"Too many wrong passwords. Try again in {wait} s.")
        return
    with st.form(key):
        entered = st.text_input(label, type="password")
        submitted = st.form_submit_button("Unlock")
    if submitted and entered:
        role = auth.role_for(entered, get_settings())
        if role in accept:
            _throttle.success()
            st.session_state["authed"] = True
            st.session_state["admin"] = role == "admin"
            st.rerun()
        _throttle.failure()
        st.error("Wrong password.")


def voice_admin() -> bool:
    """True if this visitor may manage voices; otherwise show the admin unlock form."""
    if auth.can_manage_voices(get_settings(), st.session_state.get("admin", False)):
        return True
    with st.expander("🔒 Voice management is locked on the shared link"):
        _password_form("Admin password", "admin_form", ("admin",))
    return False


def setup_page(title: str, icon: str) -> None:
    st.set_page_config(page_title=f"{title} · Pocket Voice", page_icon=icon, layout="wide")
    st.markdown(_CSS, unsafe_allow_html=True)
    s = get_settings()
    if s.exposed and not s.app_password:  # never serve a public link without a password
        st.error("Public sharing is on but APP_PASSWORD is not set. Start the app with `./run.sh --expose`.")
        st.stop()
    if s.app_password and not st.session_state.get("authed"):
        hero("🎙️ Pocket Voice", "Enter the password to continue.")
        _password_form("Password", "login_form", ("user", "admin"))
        st.stop()
    _boot()
    st.session_state["_seen_signature"] = _signature()  # what this page is showing right now
    _watch()
    st.sidebar.markdown("<div class='pv-brand'>🎙️ Pocket Voice</div>", unsafe_allow_html=True)
    st.sidebar.caption("Speech is **AI-generated** in a voice profile made from a recording you provided.")
    if s.exposed:
        st.sidebar.warning("🌐 Shared through a public link" + (" · admin" if st.session_state.get("admin") else ""))
    if store.last_error():
        st.sidebar.warning("Analytics storage unavailable; live features still work.")


def _tone(score: float) -> str:
    return "#22c55e" if score >= 80 else "#4f46e5" if score >= 60 else "#f59e0b" if score >= 40 else "#ef4444"


def ring(score: float | None, caption: str, size: int = 120) -> None:
    """A circular score dial from 0 to 100."""
    if score is None:
        st.markdown(f"<div class='pv-ring'><div class='cap'>{html.escape(caption)}<br>not measured yet</div></div>",
                    unsafe_allow_html=True)
        return
    radius = size / 2 - 10
    circ = 2 * 3.14159265 * radius
    fill = circ * max(0, min(score, 100)) / 100
    st.markdown(
        f"<div class='pv-ring'><svg width='{size}' height='{size}' viewBox='0 0 {size} {size}' role='img' "
        f"aria-label='{html.escape(caption)} {score:.0f} out of 100'>"
        f"<circle cx='{size / 2}' cy='{size / 2}' r='{radius}' fill='none' stroke='rgba(127,127,127,.25)' "
        f"stroke-width='9'/><circle cx='{size / 2}' cy='{size / 2}' r='{radius}' fill='none' "
        f"stroke='{_tone(score)}' stroke-width='9' stroke-linecap='round' stroke-dasharray='{fill:.1f} {circ:.1f}' "
        f"transform='rotate(-90 {size / 2} {size / 2})'/>"
        f"<text x='50%' y='52%' text-anchor='middle' dominant-baseline='middle' fill='currentColor' "
        f"font-size='{size * 0.28:.0f}' font-weight='700'>{score:.0f}</text></svg>"
        f"<div class='cap'>{html.escape(caption)}</div></div>", unsafe_allow_html=True)


def meter(label: str, value: float | None, note: str = "") -> None:
    """A labelled 0-100 bar."""
    shown = "n/a" if value is None else f"{value:.0f}"
    width = 0 if value is None else max(0, min(value, 100))
    st.markdown(f"<div class='pv-label'><span>{html.escape(label)}</span><span>{shown}{html.escape(note)}</span></div>"
                f"<div class='pv-bar'><div style='width:{width}%'></div></div>", unsafe_allow_html=True)


def stepper(steps: list[str], current: int) -> None:
    """Numbered steps; those before `current` (0-based) are ticked."""
    cells = []
    for i, text in enumerate(steps):
        kind = "done" if i < current else "now" if i == current else ""
        mark = "✓" if i < current else str(i + 1)
        cells.append(f"<div class='pv-step {kind}'><b>{mark}</b>{html.escape(text)}</div>")
    st.markdown(f"<div class='pv-steps'>{''.join(cells)}</div>", unsafe_allow_html=True)


def voice_card(name: str, subtitle: str, is_default: bool, chips_html: str = "") -> None:
    st.markdown(
        f"<div class='pv-card{' default' if is_default else ''}'><div class='pv-avatar'>"
        f"{html.escape(name[:1].upper())}</div><div><h4>{html.escape(name)}"
        f"{' · ⭐ default' if is_default else ''}</h4><small>{html.escape(subtitle)}</small>"
        f"<div style='margin-top:.35rem'>{chips_html}</div></div></div>", unsafe_allow_html=True)


def spectrum_chart(original: dict, versions: list[tuple[str, dict]]) -> None:
    """The sound colour of the original and of AI versions, drawn on top of each other."""
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_scatter(x=original["band_hz"], y=original["shape"], name="Original", mode="lines",
                    line=dict(color="#111827", width=3))
    palette = ["#4f46e5", "#14b8a6", "#f59e0b", "#ef4444"]
    for (label, voiceprint), color in zip(versions, palette):
        fig.add_scatter(x=voiceprint["band_hz"], y=voiceprint["shape"], name=label, mode="lines",
                        line=dict(color=color, width=2, dash="dot"))
    fig.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
                      xaxis=dict(title="Pitch of sound (Hz)", type="log", gridcolor="rgba(127,127,127,.2)"),
                      yaxis=dict(title="Strength", gridcolor="rgba(127,127,127,.2)", zeroline=False),
                      legend=dict(orientation="h", y=1.15), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


PALETTE = {"asr": "#4f46e5", "llm": "#f59e0b", "tts": "#14b8a6", "total": "#7c3aed", "ok": "#22c55e", "bad": "#ef4444",
           "sys": "#4f46e5", "app": "#f59e0b", "up": "#14b8a6", "down": "#7c3aed"}


def kpis(items: list[tuple]) -> None:
    """A row of summary tiles. items: (label, value, note, tone) where tone is '', 'good', 'warn', 'bad' or 'teal'."""
    cells = "".join(
        f"<div class='pv-kpi {tone}'><div class='k'>{html.escape(str(label))}</div>"
        f"<div class='v'>{html.escape(str(value))}</div><div class='n'>{html.escape(str(note))}</div></div>"
        for label, value, note, tone in (tuple(i) + ("",) * (4 - len(i)) for i in items))
    st.markdown(f"<div class='pv-kpis'>{cells}</div>", unsafe_allow_html=True)


def style_figure(fig, height: int = 280, legend: bool = True):
    """One look for every chart: transparent background, light grid, legend on top."""
    fig.update_layout(height=height, margin=dict(l=4, r=4, t=28 if legend else 8, b=4), hovermode="x unified",
                      showlegend=legend, legend=dict(orientation="h", y=1.12, x=0),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(size=12))
    fig.update_xaxes(gridcolor="rgba(127,127,127,.15)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(127,127,127,.15)", zeroline=False)
    return fig


def panel(title: str, note: str = "") -> None:
    st.markdown(f"<div class='pv-panel-title'>{html.escape(title)}</div>", unsafe_allow_html=True)
    if note:
        st.caption(note)


def empty_state(icon: str, title: str, text: str) -> None:
    st.markdown(f"<div class='pv-empty'><div class='big'>{icon}</div><h3>{html.escape(title)}</h3>"
                f"<div style='opacity:.75'>{html.escape(text)}</div></div>", unsafe_allow_html=True)


def model_switcher(where: str, compact: bool = False) -> None:
    """Choose the voice model and the language spoken to the assistant. Only admins can change the shared choice.

    A model is downloaded the first time it is chosen (hundreds of MB, into the Hugging Face cache) and replaces
    the previous one in memory. If loading fails, the previous model stays active.
    """
    from errors import AppError

    can_change = auth.can_manage_voices(get_settings(), st.session_state.get("admin", False))
    now = models.current()
    st.markdown(f"**🌐 Voice model:** {html.escape(now['label'])}", unsafe_allow_html=True)
    languages = [models.LANGUAGE_NAMES[c] for c in now["languages"]]
    st.caption("Speaks: " + ", ".join(languages))
    if not can_change:
        return
    keys = list(models.MODELS)
    choice = st.selectbox("Switch model", keys, index=keys.index(now["key"]), key=f"model_pick_{where}",
                          format_func=lambda k: models.MODELS[k]["label"])
    info = models.MODELS[choice]
    if not compact:
        st.caption(f"{info['note']}  \nDownload: {info['size']} · licence {info['license']} · "
                   f"[model page]({info['source']})")
    if choice != now["key"] and st.button(f"Load {choice}", key=f"model_load_{where}", type="primary",
                                          help="Downloads the model the first time, which can take a few minutes."):
        try:
            with st.spinner(f"Loading '{info['label']}'… the first time this downloads {info['size']}."):
                tts.switch_model(choice)
            st.session_state["flash"] = (f"Now using: {info['label']}. Your voices are re-encoded for it "
                                         "automatically the first time they speak.")
            st.rerun()
        except AppError as e:
            st.error(f"{e.message}  \n_Your previous model is still active._")
    if len(now["languages"]) > 1:  # speech recognition: let Whisper detect, or pin one language
        options = [models.AUTO, *now["languages"]]
        current = models.asr_language() or models.AUTO
        picked = st.selectbox("Language you speak", options, index=options.index(current), key=f"asr_lang_{where}",
                              format_func=lambda c: "Detect automatically" if c == models.AUTO else models.LANGUAGE_NAMES[c])
        if picked != current:
            models.set_asr_language(picked)
            st.rerun()
