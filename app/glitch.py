"""Find the faults a listener hears as 'breaking up': clicks, dropouts in the middle of words, and clipping.

Plain numpy on the finished audio. 100 means clean; every fault found takes points off and is named in `issues`.
"""
from __future__ import annotations

import numpy as np

FRAME_S = 0.01
DEAD_RMS = 0.0015  # below this a frame is digital silence, not a quiet breath
MAX_GAP_S = 0.12  # a dead gap shorter than this, between speech, is a dropout (breaths and commas are longer)


def _frames(x: np.ndarray, size: int) -> np.ndarray:
    n = x.size // size
    return x[: n * size].reshape(n, size) if n else np.zeros((0, size), dtype=np.float32)


def analyse(samples: np.ndarray, rate: int) -> dict:
    """Score audio 0-100 for cleanliness. Returns {"score", "clicks", "dropouts", "clipped_pct", "issues"}."""
    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    if x.size < rate // 4:
        return {"score": 0, "clicks": 0, "dropouts": 0, "clipped_pct": 0.0, "issues": ["Almost no sound came out."]}
    size = max(1, int(rate * FRAME_S))
    rms = np.sqrt((_frames(x, size) ** 2).mean(axis=1))
    typical = float(np.percentile(rms, 90)) or 1e-6

    # clicks: a sample far off the smooth line through its neighbours (second difference), much larger than the
    # voice's own roughest moments
    bend = np.abs(x[2:] - 2 * x[1:-1] + x[:-2])
    limit = max(0.12, 10.0 * float(np.percentile(bend, 99.5)))
    jumps = np.flatnonzero(bend > limit)
    clicks = int(np.sum(np.diff(jumps, prepend=-10_000) > size)) if jumps.size else 0

    # dropouts: dead-silent stretches shorter than a natural pause, with speech on both sides
    voiced = rms > max(DEAD_RMS * 4, typical * 0.1)
    dead = rms < DEAD_RMS
    dropouts, i, n = 0, 0, rms.size
    while i < n:
        if dead[i]:
            j = i
            while j < n and dead[j]:
                j += 1
            inside = i > 0 and j < n and voiced[max(0, i - 3):i].any() and voiced[j:j + 3].any()
            if inside and (j - i) * FRAME_S <= MAX_GAP_S:
                dropouts += 1
            i = j
        else:
            i += 1

    clipped = 100.0 * float(np.mean(np.abs(x) >= 0.999))
    seconds = x.size / rate
    score, issues = 100.0, []
    if clicks:
        score -= min(45, 12 * clicks / max(seconds / 5, 1))
        issues.append(f"{clicks} click{'s' * (clicks != 1)}")
    if dropouts:
        score -= min(45, 15 * dropouts / max(seconds / 5, 1))
        issues.append(f"{dropouts} break{'s' * (dropouts != 1)} inside words")
    if clipped > 0.05:
        score -= min(25, clipped * 20)
        issues.append("distortion from clipping")
    return {"score": max(0, round(score)), "clicks": clicks, "dropouts": dropouts,
            "clipped_pct": round(clipped, 3), "issues": issues}


def analyse_wav(wav: bytes) -> dict:
    from audio import _mono_samples  # noqa: PLC0415  (kept local: audio imports heavy modules)
    samples, rate = _mono_samples(wav)
    return analyse(samples, rate)
