"""System + voice analytics. Live values come from psutil (no DB); history from memory/SQLite."""
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import monitor
import store
import ui

ui.setup_page("Dashboard", "📊")
ui.hero("📊 Dashboard", "How healthy the app is, and where the time goes on every voice request.")

RANGES = {"15 min": 900, "1 hour": 3600, "24 hours": 86400}
C = ui.PALETTE


def mb(b):
    return "n/a" if b is None else (f"{b / 1024**3:.2f} GB" if b >= 1024**3 else f"{b / 1024**2:.0f} MB")


def rate(bps):
    return "n/a" if bps is None else f"{bps / 1024:.1f} KB/s"


def pct(v):
    return "n/a" if v is None else f"{v:.0f}%"


def secs(ms):
    return "n/a" if ms is None else f"{ms / 1000:.2f} s"


def to_df(rows):
    df = pd.DataFrame(rows)
    if not df.empty:
        df["time"] = pd.to_datetime(df["ts"], unit="s")  # UTC
    return df


def line_chart(df, series, ytitle):
    """series: {column: (label, colour)}. One y-axis, smooth thin lines, legend for 2+ series."""
    fig = go.Figure()
    for col, (label, colour) in series.items():
        if col in df and df[col].notna().any():
            fig.add_scatter(x=df["time"], y=df[col], name=label, mode="lines", line=dict(width=2.5, color=colour,
                            shape="spline", smoothing=0.6), hovertemplate=f"{label}: %{{y:.1f}}<extra></extra>")
    ui.style_figure(fig, 260, legend=len(series) > 1)
    fig.update_yaxes(title=ytitle, rangemode="tozero")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def tone(value, warn, bad):
    return "bad" if value is not None and value >= bad else "warn" if value is not None and value >= warn else "good"


def system_tab(rng_s):
    d = monitor.snapshot()
    st.caption(f"ℹ️ {d['env']}")
    up = d["proc"]["uptime_s"]
    ui.kpis([
        ("CPU · system", pct(d["cpu"]["pct"]), f"this app {pct(d['cpu']['proc_pct'])}", tone(d["cpu"]["pct"], 60, 85)),
        ("Memory · system", pct(d["mem"]["pct"]), f"{mb(d['mem']['used'])} of {mb(d['mem']['total'])}",
         tone(d["mem"]["pct"], 70, 90)),
        ("App memory", mb(d["proc"]["rss"]), f"peak {mb(d['mem']['peak_rss'])}", "teal"),
        ("Disk", "n/a" if not d["disk"] else pct(d["disk"]["pct"]),
         "" if not d["disk"] else f"{mb(d['disk']['free'])} free", tone(d["disk"] and d["disk"]["pct"], 75, 90)),
        ("Uptime", f"{int(up // 3600)}h {int(up % 3600 // 60)}m", f"{d['proc']['threads']} threads", ""),
    ])

    hist = to_df(monitor.history(rng_s))
    if hist.empty:
        st.info("Collecting samples… charts appear after a few seconds.")
    else:
        a, b = st.columns(2)
        with a:
            ui.panel("CPU", f"average {hist['cpu'].mean():.0f}% · peak {hist['cpu'].max():.0f}% (system)")
            line_chart(hist, {"cpu": ("System", C["sys"]), "proc_cpu": ("This app", C["app"])}, "% of all cores")
        with b:
            ui.panel("Memory", "share of total RAM")
            line_chart(hist, {"mem_pct": ("System", C["sys"]), "proc_mem_pct": ("This app", C["app"])}, "% of RAM")
        ui.panel("Network", "system-wide KB/s; per-process network isn't available")
        net = hist.assign(up=hist["net_up_bps"] / 1024, down=hist["net_down_bps"] / 1024)
        line_chart(net, {"up": ("Sent", C["up"]), "down": ("Received", C["down"])}, "KB/s")

    with st.expander("Details"):
        a, b, c3 = st.columns(3)
        with a:
            st.markdown("**CPU**")
            st.write(f"Cores visible: {d['cpu']['cores']}")
            if d["container"]["cpu_limit"]:
                st.write(f"Container CPU limit: {d['container']['cpu_limit']:.1f} cores")
            st.write("Per core: " + ", ".join(f"{x:.0f}%" for x in d["cpu"]["per_core"]))
            st.markdown("**Process**")
            p = d["proc"]
            st.write(f"PID {p['pid']} · {p['status']} · {p['threads']} threads")
            st.write(f"RSS {mb(p['rss'])} · VMS {mb(p['vms'])}")
        with b:
            st.markdown("**Memory**")
            m = d["mem"]
            st.write(f"Available {mb(m['available'])} · swap {m['swap_pct']:.0f}%")
            st.write(f"Peak system {m['peak_pct']:.0f}% · peak app RSS {mb(m['peak_rss'])}")
            if d["container"]["mem_limit"]:
                st.write(f"Container limit {mb(d['container']['mem_limit'])}, in use {mb(d['container']['mem_used'])}")
            st.markdown("**GPU**")
            g = d["gpu"]
            st.write("Unavailable (none detected)" if not g else
                     f"{g['name']} · {g['util_pct']:.0f}% · {g['mem_used_mb']:.0f}/{g['mem_total_mb']:.0f} MB")
        with c3:
            st.markdown("**Disk**")
            dk = d["disk"]
            if dk:
                st.write(f"{mb(dk['used'])} used of {mb(dk['total'])} ({dk['pct']:.0f}%)")
            st.write(f"App data dir: {mb(d['data_dir_bytes'])}")
            st.write(f"Model cache: {mb(d['model_cache_bytes'])}")
            st.markdown("**Network totals since boot (system-wide)**")
            st.write(f"Sent {mb(d['net']['sent'])} · received {mb(d['net']['recv'])}")


def donut(labels, values, colours, centre):
    fig = go.Figure(go.Pie(labels=labels, values=values, hole=.62, marker=dict(colors=colours), sort=False,
                           textinfo="percent", hovertemplate="%{label}: %{value:.2f}<extra></extra>"))
    ui.style_figure(fig, 260)
    fig.update_layout(hovermode="closest", legend=dict(orientation="h", y=-0.05, x=0.1),
                      annotations=[dict(text=centre, x=.5, y=.5, showarrow=False, font=dict(size=16))])
    return fig


def voice_tab(rng_s):
    since = time.time() - rng_s
    rows = store.query_requests(since)
    if store.last_error():
        st.warning(f"Analytics storage unavailable ({store.last_error()}). Live system metrics still work.")
    if not rows:
        ui.empty_state("🎙️", "No voice requests in this time range yet",
                       "Ask the assistant a question on the Assistant page and the charts fill in here.")
        return
    s = store.summarize(rows)
    rate_ok = 100 * s["success"] / s["total"]
    ui.kpis([
        ("Questions", s["total"], f"{s['success']} answered · {s['failed']} failed", "bad" if s["failed"] else ""),
        ("Success rate", f"{rate_ok:.0f}%", "of requests in range", "good" if rate_ok >= 95 else "warn"),
        ("First spoken word", secs(s["avg_first_audio_ms"]), "average, fast replies", "teal"),
        ("Response time", secs(s["avg_total_ms"]), f"median {secs(s['median_total_ms'])}"
                                                    + ("" if s["p95_total_ms"] is None else f" · p95 {secs(s['p95_total_ms'])}"), ""),
        ("Audio spoken", "n/a" if s["total_audio_out_s"] is None else f"{s['total_audio_out_s']:.0f} s", "generated", "teal"),
        ("Tokens", "n/a" if s["total_tokens"] is None else f"{s['total_tokens']:,}", "prompt + answer", ""),
    ])

    df = to_df(rows)
    for k in ("asr_ms", "llm_ms", "tts_ms", "total_ms"):
        df[k] = df[k] / 1000
    ok = df[df["status"] == "success"]

    a, b, c = st.columns([1.1, 1.1, 1.3])
    with a:
        ui.panel("Where the time goes", "average per request")
        parts = [("Transcription", s["avg_asr_ms"], C["asr"]), ("Groq LLM", s["avg_llm_ms"], C["llm"]),
                 ("Speech (TTS)", s["avg_tts_ms"], C["tts"])]
        parts = [p for p in parts if p[1]]
        if parts:
            st.plotly_chart(donut([p[0] for p in parts], [p[1] / 1000 for p in parts], [p[2] for p in parts],
                                  secs(s["avg_total_ms"])), use_container_width=True, config={"displayModeBar": False})
        else:
            st.caption("No successful requests yet.")
    with b:
        ui.panel("Success vs failed")
        st.plotly_chart(donut(["Answered", "Failed"], [s["success"], s["failed"]], [C["ok"], C["bad"]],
                              f"{rate_ok:.0f}%"), use_container_width=True, config={"displayModeBar": False})
    with c:
        ui.panel("Response time spread", "how long requests took (s)")
        if ok.empty:
            st.caption("No successful requests yet.")
        else:
            fig = go.Figure(go.Histogram(x=ok["total_ms"], marker_color=C["total"], nbinsx=12,
                                         hovertemplate="%{x} s: %{y} requests<extra></extra>"))
            ui.style_figure(fig, 260, legend=False)
            fig.update_layout(bargap=.08)
            fig.update_yaxes(title="requests", dtick=1)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    a, b = st.columns(2)
    with a:
        ui.panel("Latency per request", "stacked: each bar is one request, split by stage (s)")
        if ok.empty:
            st.caption("No successful requests yet.")
        else:
            recent = ok.sort_values("ts").tail(40)
            fig = go.Figure()
            for col, label, colour in (("asr_ms", "Transcription", C["asr"]), ("llm_ms", "Groq LLM", C["llm"]),
                                       ("tts_ms", "Speech", C["tts"])):
                if recent[col].notna().any():
                    fig.add_bar(x=recent["time"], y=recent[col], name=label, marker_color=colour)
            ui.style_figure(fig, 280)
            fig.update_layout(barmode="stack")
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with b:
        ui.panel("Requests over time")
        bucket = "1min" if rng_s <= 900 else ("5min" if rng_s <= 3600 else "1h")
        vol = df.set_index("time").groupby([pd.Grouper(freq=bucket), "status"]).size().unstack(fill_value=0)
        fig = go.Figure()
        for status, colour in (("success", C["ok"]), ("failed", C["bad"])):
            if status in vol:
                fig.add_bar(x=vol.index, y=vol[status], name=status.capitalize(), marker_color=colour)
        ui.style_figure(fig, 280)
        fig.update_layout(barmode="stack")
        fig.update_yaxes(title="requests", dtick=1)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    errs = store.query_errors(since, 50)
    a, b = st.columns(2)
    with a:
        ui.panel("Errors by type")
        if errs:
            counts = pd.DataFrame(errs)["category"].value_counts().sort_values()
            fig = go.Figure(go.Bar(x=counts.values, y=counts.index, orientation="h", marker_color=C["bad"]))
            ui.style_figure(fig, 240, legend=False)
            fig.update_layout(hovermode="closest")
            fig.update_xaxes(dtick=1)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        else:
            st.success("No errors in this range. 🎉")
    with b:
        ui.panel("Models used")
        usage = df.groupby(["asr_model", "llm_model", "tts_model"]).size().reset_index(name="requests")
        st.dataframe(usage, hide_index=True, use_container_width=True)

    with st.expander("Recent requests"):
        recent = df.sort_values("ts", ascending=False).head(15)[
            ["time", "id", "status", "error_cat", "asr_ms", "llm_ms", "tts_ms", "total_ms", "in_audio_s", "out_audio_s"]]
        st.dataframe(recent.round({c: 2 for c in recent.select_dtypes("number").columns}), hide_index=True,
                     use_container_width=True)
    if errs:
        with st.expander("Recent error messages"):
            e = pd.DataFrame(errs).head(10)
            e["time"] = pd.to_datetime(e["ts"], unit="s")
            st.dataframe(e[["time", "category", "message"]], hide_index=True, use_container_width=True)


@st.fragment(run_every=5)
def page():
    label = st.segmented_control("Time range", list(RANGES), default="1 hour", key="range") or "1 hour"
    rng_s = RANGES[label]
    t1, t2 = st.tabs(["🎙️ Voice & usage", "🖥️ System"])
    with t1:
        voice_tab(rng_s)
    with t2:
        system_tab(rng_s)


page()
