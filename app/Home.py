"""Voice assistant: type or speak in one chat box, hear the answer in your voice profile."""
import time
import uuid

import plotly.graph_objects as go
import streamlit as st

import auth
import cards
import chat_style
import effects
import models
import pipeline
import player
import store
import tts
import ui
from config import get_settings

ui.setup_page("Assistant", "🎙️")
chat_style.apply()
s = get_settings()


def secs(ms):
    return "n/a" if ms is None else f"{ms / 1000:.1f} s"


ready = tts.profile_exists() and bool(s.groq_api_key)
chat_style.header("Voice assistant", "Type or talk · every reply comes as text + voice", ready,
                  "All systems ready" if ready else "Setup needed")
if "flash" in st.session_state:
    st.success(st.session_state.pop("flash"))
with st.container(key="pv-status"):
    with st.expander("System status & today", expanded=False):
        today = store.summarize(store.query_requests(time.time() - 86400))
        ui.kpis([
            ("Asked today", today["total"], f"{today['failed']} failed" if today["failed"] else "all answered", "good"),
            ("Avg response", secs(today["avg_total_ms"]), "last 24 hours", ""),
            ("First word", secs(today["avg_first_audio_ms"]), "fast replies", "teal"),
            ("Voices", len(tts.list_profiles()), "profiles ready" if tts.profile_exists() else "create one first",
             "" if tts.profile_exists() else "warn"),
        ])
        ui.chips([
            ("Voice profile ready", "ok") if tts.profile_exists() else ("No voice profile yet", "warn"),
            ("Groq key set", "ok") if s.groq_api_key else ("Groq key missing", "bad"),
            (f"Model: {models.current()['key']}", ""), (f"ASR {s.asr_model_label}", ""), (f"LLM {s.llm_model}", ""),
            (f"TTS {tts.MODEL_NAME}", ""),
        ])

ss = st.session_state
ss.setdefault("history", [])  # [{'role','content'}] for the LLM
ss.setdefault("turns", [])  # display records incl. audio bytes
ss.setdefault("prompt", s.system_prompt)

voices = [p["name"] for p in tts.list_profiles()]
voice = None
with st.container(key="pv-toolbar"):
    voice_col, web_col, fast_col = st.columns([1.3, 1, 1.4], vertical_alignment="center")
    with voice_col:
        if voices:
            # Each visitor picks a voice for their own session; it does not change the default for others.
            preferred = ss.get("chosen_voice") if ss.get("chosen_voice") in voices else tts.active_profile()
            voice = st.selectbox("🔊 Answer in this voice", voices, index=voices.index(preferred))
            ss["chosen_voice"] = voice
        else:
            st.caption("No voice yet")
    with web_col:
        use_web = st.toggle("🌐 Web search", value=ss.get("use_web", s.live_data),
                            help="Searches and reads web pages, news, market prices and weather. Your search words are "
                                 "sent to those services. Answers take a little longer.")
    with fast_col:
        fast = st.toggle("⚡ Fast reply", value=ss.get("fast", s.fast_reply),
                         help="Start talking while the answer is still being written.")
ss["use_web"] = use_web
ss["fast"] = fast
with st.container(key="pvsound-unlock"):  # replies are played by the browser player, fast or not
    player.prepare()

lang_voices = store.language_voices()  # {language code: voice}, saved in the database
with st.sidebar:
    with st.expander("🌐 Voice model & language", expanded=False):
        ui.model_switcher("home", compact=True)
    if len(voices) > 1 and len(models.current()["languages"]) > 1:
        with st.expander("🗣️ Voice for each language", expanded=False):
            can_pick = auth.can_manage_voices(s, ss.get("admin", False))
            st.caption("Some voices sound worse in some languages. Pick the voice you like best for each one; it is "
                       "saved. Languages left on *Same as above* use the voice picked above."
                       + ("" if can_pick else " Only the admin can change these on a shared link."))
            same = "Same as above"
            for code in models.current()["languages"]:
                current = lang_voices.get(code)
                options = [same, *voices]
                picked = st.selectbox(models.LANGUAGE_NAMES[code], options, key=f"lang_voice_{code}",
                                      index=options.index(current) if current in voices else 0, disabled=not can_pick)
                if can_pick and picked != (current if current in voices else same):
                    store.set_language_voice(code, None if picked == same else picked)
                    if picked == same:
                        lang_voices.pop(code, None)
                    else:
                        lang_voices[code] = picked
    with st.expander("🧪 Test the same question in every language", expanded=False):
        st.caption("One question about Docker, asked in each language. Tap one, then compare how the voice sounds.")
        ready = bool(voices and s.groq_api_key)
        for code in models.current()["languages"]:
            if st.button(models.LANGUAGE_NAMES[code], key=f"test_q_{code}", use_container_width=True, disabled=not ready,
                         help=models.TEST_QUESTION[code]):
                ss["pending"] = models.TEST_QUESTION[code]
                st.rerun()
    with st.expander("🎚️ Speed, pitch and clarity", expanded=False):
        base = tts.get_tuning(voice) if voice else dict(tts.DEFAULT_TUNING)
        tag = voice or "none"  # each voice keeps its own sliders for this session
        speed = st.slider("Speed", 0.75, 1.3, float(base["speed"]), 0.05, format="%.2f×", key=f"ctl_speed_{tag}",
                          help="Faster or slower speech, same pitch.")
        pitch = st.slider("Pitch", -6.0, 6.0, float(base["pitch"]), 0.5, format="%+.1f", key=f"ctl_pitch_{tag}",
                          help="Semitones: negative is deeper, positive is higher.")
        clean = st.select_slider("Clarity", options=list(range(len(effects.CLEAN_LEVELS))), value=int(base["clean"]),
                                 format_func=lambda i: effects.CLEAN_LEVELS[i].capitalize(), key=f"ctl_clean_{tag}",
                                 help="Cleans hiss and noise from the speech. If the voice turns muffled, go lower.")
        # Speed and pitch are applied in the browser, so they reach audio that is playing now. Clarity is noise cleanup
        # of the generated audio: it applies to the next reply.
        controls = {"clean": clean} if clean != base["clean"] else {}
        changed = bool(controls) or speed != base["speed"] or pitch != base["pitch"]
        live_speed, live_pitch = speed / base["speed"], pitch - base["pitch"]
        can_save = bool(voice) and auth.can_manage_voices(s, ss.get("admin", False))
        st.caption("Speed and pitch change what you hear right away, even a reply that is still playing. Clarity applies "
                   "to the next reply. Save keeps these for the voice; otherwise they last for this session."
                   if changed else "These are this voice's saved settings.")
        if changed:
            reset_col, save_col = st.columns(2)
            if reset_col.button("↩ Reset", key=f"ctl_reset_{tag}", use_container_width=True,
                                help="Go back to the saved settings."):
                for k in ("speed", "pitch", "clean"):
                    ss.pop(f"ctl_{k}_{tag}", None)
                st.rerun()
            if can_save and save_col.button("💾 Save", key=f"ctl_save_{tag}", use_container_width=True, type="primary",
                                            help="Keep these as this voice's settings. Reset then comes back to them."):
                tts.save_tuning({**base, "speed": speed, "pitch": pitch, "clean": clean}, voice=voice)
                ss["flash"] = f"Saved speed, pitch and clarity for '{voice}'."
                st.rerun()
    st.subheader("Settings")
    if auth.can_manage_voices(s, ss.get("admin", False)):  # visitors on a public link keep the default prompt
        ss["prompt"] = st.text_area("System prompt", ss["prompt"], height=140)
    timed = [t["ms"] for t in ss["turns"] if t.get("ms")]
    if timed:
        st.markdown(chat_style.timing_card(timed[-1]), unsafe_allow_html=True)
        st.markdown("**This session**")
        fig = go.Figure()
        for key, label, colour in (("asr", "Listen", ui.PALETTE["asr"]), ("llm", "Think", ui.PALETTE["llm"]),
                                   ("tts", "Speak", ui.PALETTE["tts"])):
            fig.add_bar(x=list(range(1, len(timed) + 1)), y=[m.get(key, 0) / 1000 for m in timed], name=label,
                        marker_color=colour)
        ui.style_figure(fig, 190)
        fig.update_layout(barmode="stack", hovermode="closest")
        fig.update_xaxes(title="question", dtick=1)
        fig.update_yaxes(title="seconds")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.caption(f"{len(timed)} questions · average {sum(m['total'] for m in timed) / len(timed) / 1000:.1f} s")
    if st.button("＋ New chat", use_container_width=True):
        ss["history"], ss["turns"] = [], []
        st.rerun()

with st.container(key="pvsound-live"):  # speed and pitch from the sidebar, applied to what is playing
    player.live(live_speed, live_pitch)

if not voices:
    st.warning("No voice profile yet. Create one on the **Voice Setup** page first.")
if not s.groq_api_key:
    st.error("GROQ_API_KEY is not set. Add it as an environment variable or Codespaces secret, then restart.")

# Pinned to the bottom of the page: text box with the microphone on its right.
message = st.chat_input("Type a message, or tap the mic to speak…", accept_audio=True, key="composer")

def reply_area(turn_id: str):
    """The top of an assistant reply. Live and past replies share this layout, so nothing is left behind on screen."""
    st.markdown(chat_style.badge(), unsafe_allow_html=True)
    text_slot = st.empty()
    sound = st.container(key=f"pvsound-{turn_id}")  # hidden: holds the audio pieces of a fast reply
    status = st.status("Thinking…", expanded=False)
    return text_slot, sound, status


def reply_end(turn: dict, autoplay: bool = False) -> None:
    cards.show(turn.get("cards"), turn.get("images"))  # links first, then the player
    st.audio(turn["wav"], format="audio/wav", autoplay=autoplay)
    ms = turn.get("ms") or {}
    st.markdown(chat_style.meta(turn.get("first_ms"), ms.get("total"), turn.get("voice"), turn.get("sources")),
                unsafe_allow_html=True)


for turn in ss["turns"]:
    with st.chat_message("user"):
        st.write(turn["q"])
    with st.chat_message("assistant"):
        text_slot, _, status = reply_area(turn["id"])
        text_slot.write(turn["a"])
        status.update(label=turn["timing"], state="complete")
        reply_end(turn)


def timing_line(result) -> str:
    t = result.timings_ms
    parts = ([f"ASR {t['asr'] / 1000:.1f}s"] if "asr" in t else []) + \
            [f"LLM {t.get('llm', 0) / 1000:.1f}s", f"TTS {t.get('tts', 0) / 1000:.1f}s"]
    first = f"first words after {result.first_audio_ms / 1000:.1f}s · " if result.first_audio_ms else ""
    return f"{first}total {t['total'] / 1000:.1f}s ({' · '.join(parts)})"


def process(audio_bytes=None, text=None):
    """Run one turn, showing (and in fast mode speaking) the reply as it is produced."""
    turn_id = uuid.uuid4().hex[:10]
    pieces = {"n": 0}
    with st.chat_message("user"):
        question_slot = st.empty()
        question_slot.write(text if text else "🎙️ …")
    with st.chat_message("assistant"):
        answer_slot, sound, status = reply_area(turn_id)
        writing = {"started": False}

        def think(label: str):  # animated bubble until the first words of the answer appear
            answer_slot.markdown(chat_style.thinking(label), unsafe_allow_html=True)

        def show_text(so_far: str):
            writing["started"] = True
            answer_slot.write(so_far)

        def on_status(label: str):
            status.update(label=label + ("…" if label not in ("Completed", "Failed") else ""))
            waiting = {"Transcribing": "Listening to you…", "Generating speech": "Getting my voice ready…",
                       "Generating response": "Searching and thinking…" if use_web else "Thinking…"}
            if label in waiting and not writing["started"]:
                think(waiting[label])

        think("Listening to you…" if audio_bytes is not None else "Thinking…")

        def say(wav: bytes, kind: str = "speech"):
            pieces["n"] += 1
            with sound:
                player.push(wav, turn_id, pieces["n"], kind)

        if fast and s.fillers:  # heard only if the answer takes longer than a moment
            phrase = tts.filler("search" if use_web else "think", voice)
            if phrase:
                say(phrase, "filler")
        result = pipeline.run_turn(
            audio_bytes, ss["history"], ss["prompt"], text=text, profile=voice, use_web=use_web,
            on_status=on_status,
            on_audio=say if fast else None, on_text=show_text, on_question=question_slot.write,
            voices=lang_voices, controls=controls,
        )
        if result.status != "success":
            if not writing["started"]:
                answer_slot.empty()  # stop the thinking animation
            status.update(label=f"Failed: {result.error_message}", state="error", expanded=True)
            st.error(f"{result.error_message}  \n_Category: `{result.error_category}`_")
            return
        timing = timing_line(result)
        status.update(label=timing, state="complete")
        answer_slot.write(result.answer)
        turn = {"id": turn_id, "q": result.question, "a": result.answer, "wav": result.audio_wav, "voice": result.voice or voice,
                "timing": timing, "ms": dict(result.timings_ms), "first_ms": result.first_audio_ms, "sources": result.sources, "cards": result.cards, "images": result.images}
        if not fast:  # fast mode has already played it piece by piece; otherwise play the whole reply now
            say(result.audio_wav)
        reply_end(turn)  # the player below is for replaying
    ss["history"] += [{"role": "user", "content": result.question},
                      {"role": "assistant", "content": result.answer}]
    ss["turns"].append(turn)


STARTERS = ["Who is the Prime Minister of India?", "What's the weather in Hyderabad today?",
            "Tell me today's top news in India.", "Explain how a rainbow forms in two sentences."]
if models.speaks("hi"):  # the multilingual model: offer Hindi and mixed questions too
    STARTERS = STARTERS[:2] + ["भारत के प्रधानमंत्री कौन हैं?", "आज हैदराबाद का मौसम कैसा है?"]
pending = ss.pop("pending", None)
if pending:
    process(text=pending)
elif message:
    if message.audio is not None:  # a recording wins over any text typed with it
        process(audio_bytes=message.audio.getvalue())
    elif message.text.strip():
        process(text=message.text)
elif not ss["turns"]:
    ui.empty_state("🎙️", "Ready when you are", "Type below or tap the mic. Or try one of these:")
    if voices and s.groq_api_key:
        for column, text in zip(st.columns(len(STARTERS)), STARTERS):
            if column.button(text, key=f"starter_{text}", use_container_width=True):
                ss["pending"] = text
                st.rerun()
