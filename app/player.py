"""Play audio pieces in the browser as they arrive, one after another without gaps (Web Audio).

Each piece is sent as a tiny script. A short filler ("let me check") is held back briefly and dropped if the
real answer arrives first. Starting a new turn stops whatever was still playing.
"""
from __future__ import annotations

import base64
import json

import streamlit as st

FILLER_DELAY_S = 0.7  # a filler is only heard if the answer isn't ready within this time

_JS = """
(() => {
  const m = __MESSAGE__;
  const w = window;
  const P = w.pvPlayer || (w.pvPlayer = {ctx: null, turn: null, nodes: [], next: 0, seen: new Set(),
                                          chain: Promise.resolve(), filler: null, played: []});
  if (!P.ctx) P.ctx = (() => { try { return new (window.AudioContext || window.webkitAudioContext)({sampleRate: 24000}); } catch (e) { return new (window.AudioContext || window.webkitAudioContext)(); } })();
  if (P.turn !== m.turn) {
    P.nodes.forEach(n => { try { n.stop(); } catch (e) {} });
    Object.assign(P, {turn: m.turn, nodes: [], next: 0, filler: null, played: [], chain: Promise.resolve(), paused: false});
    P.ctx.resume();
  }
  if (P.seen.has(m.id)) return;
  P.seen.add(m.id);
  const bytes = Uint8Array.from(atob(m.audio), c => c.charCodeAt(0)).buffer;
  P.chain = P.chain.then(async () => {
    if (m.turn !== P.turn) return;
    if (!P.paused) await P.ctx.resume();
    const buffer = await P.ctx.decodeAudioData(bytes);
    const source = P.ctx.createBufferSource();
    source.buffer = buffer;
    const live = w.pvLive || {speed: 1, pitch: 0};
    source.playbackRate.value = live.speed;
    source.detune.value = live.pitch * 100 - 1200 * Math.log2(live.speed);  // speed without changing the pitch
    source.connect(P.ctx.destination);
    const now = P.ctx.currentTime;
    if (m.kind !== "filler" && P.filler) {
      if (P.filler.at > now) { try { P.filler.source.stop(); } catch (e) {} P.next = 0; }
      P.filler = null;
    }
    const at = Math.max(now + (m.kind === "filler" ? m.delay : 0.03), P.next);
    source.start(at);
    P.next = at + buffer.duration / live.speed;
    P.nodes.push(source);
    P.played.push({kind: m.kind, at: at, seconds: buffer.duration / live.speed});
    if (m.kind === "filler") P.filler = {source: source, at: at};
  }).catch(e => console.warn("pocket-voice audio", e));
})();
"""


# The model speaks at 24,000 Hz: a player at the same rate does not resample each piece (resampling every piece on its
# own can leave a tick at each join).
_UNLOCK = """
(() => {
  const w = window;
  if (w.pvUnlock) return;
  // Browsers (Safari especially) only allow sound after a tap or key press: switch audio on at the first one.
  w.pvUnlock = () => {
    const P = w.pvPlayer || (w.pvPlayer = {ctx: null, turn: null, nodes: [], next: 0, seen: new Set(),
                                           chain: Promise.resolve(), filler: null, played: []});
    if (!P.ctx) P.ctx = (() => { try { return new (window.AudioContext || window.webkitAudioContext)({sampleRate: 24000}); } catch (e) { return new (window.AudioContext || window.webkitAudioContext)(); } })();
    if (P.ctx.state !== "running" && !P.paused) P.ctx.resume();
  };
  ["pointerdown", "keydown", "touchstart"].forEach(e => document.addEventListener(e, w.pvUnlock, true));
})();
"""


_CONTROLS = """
(() => {
  const w = window, d = document;
  if (w.pvControls) return;
  w.pvControls = true;
  // One floating button: pause or resume the spoken reply. It only changes the audio clock, so the page
  // is not re-run and the answer keeps being written while the voice is on hold.
  const b = d.createElement("button");
  b.type = "button";
  b.setAttribute("aria-live", "polite");
  b.style.cssText = "position:fixed;right:24px;bottom:118px;z-index:1000;display:none;align-items:center;gap:8px;" +
    "height:44px;padding:0 18px;border-radius:999px;border:0;cursor:pointer;font:600 14px Inter,system-ui,sans-serif;" +
    "background:#4f46e5;color:#fff;box-shadow:0 6px 20px rgba(79,70,229,.4)";
  const icon = (paused) => paused
    ? '<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M7 5v14l12-7z"/></svg>Resume voice'
    : '<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M7 5h4v14H7zM13 5h4v14h-4z"/></svg>Pause voice';
  b.onclick = async () => {
    const P = w.pvPlayer;
    if (!P || !P.ctx) return;
    if (P.paused) { P.paused = false; await P.ctx.resume(); }
    else { P.paused = true; await P.ctx.suspend(); }
    show();
  };
  const show = () => {
    const P = w.pvPlayer;
    const live = P && P.ctx && (P.paused || (P.next > P.ctx.currentTime + 0.05));
    b.style.display = live ? "flex" : "none";
    b.innerHTML = icon(!!(P && P.paused));
    b.setAttribute("aria-label", P && P.paused ? "Resume spoken reply" : "Pause spoken reply");
  };
  // Speed and pitch chosen on the page, as changes to what was generated. They reach audio that is playing now,
  // audio still to come, and the players of earlier replies (speed only: a player cannot shift pitch).
  w.pvApplyLive = () => {
    const live = w.pvLive || {speed: 1, pitch: 0}, P = w.pvPlayer;
    const cents = live.pitch * 100 - 1200 * Math.log2(live.speed);
    if (P) P.nodes.forEach(n => { try { n.playbackRate.value = live.speed; n.detune.value = cents; } catch (e) {} });
    d.querySelectorAll("audio").forEach(a => {
      if (a.dataset.pvRate === String(live.speed)) return;
      a.dataset.pvRate = String(live.speed);
      a.preservesPitch = true;
      a.playbackRate = live.speed;
    });
  };
  d.body.appendChild(b);
  setInterval(() => { show(); w.pvApplyLive(); }, 250);
})();
"""


def prepare() -> None:
    """Call once per page render, before any audio is pushed."""
    st.html(f"<script>{_UNLOCK}{_CONTROLS}</script>", unsafe_allow_javascript=True)


def live(speed: float, pitch: float) -> None:
    """Change what is heard right away: `speed` is a factor (1.1 = 10% faster), `pitch` is in semitones. Both are
    relative to how the audio was generated, and reach audio that is already playing."""
    st.html(f"<script>window.pvLive = {{speed: {float(speed):.4f}, pitch: {float(pitch):.3f}}};"
            "window.pvApplyLive && window.pvApplyLive();</script>", unsafe_allow_javascript=True)


def push(wav: bytes, turn: str, number: int, kind: str = "speech") -> None:
    """Queue one WAV piece for playback. Call it while the answer is still being produced."""
    message = {"turn": turn, "id": f"{turn}-{kind}-{number}", "kind": kind, "delay": FILLER_DELAY_S,
               "audio": base64.b64encode(wav).decode("ascii")}  # base64 and a hex turn id: safe inside the script
    st.html(f"<script>{_JS.replace('__MESSAGE__', json.dumps(message))}</script>", unsafe_allow_javascript=True)
