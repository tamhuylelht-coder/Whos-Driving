"""Team-radio audio in data/clean: one folder per session, checked, durations filled in.

data/raw/radio_audio is laid out by source (OpenF1 session_key, FastF1-mirror path,
TracingInsights event). This step puts every MP3 at the `audio_path` of its clip in
radio/radio_clips (radio_audio/<season>/<session_id>/<file>.mp3), as a hard link so no
space is used twice, then opens each file to check that it decodes and to read its length.
Probe results are cached in data/processed, so a rebuild only probes new files.
"""
from __future__ import annotations

import os
import shutil
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from .common import CLEAN, log, write

RAW_AUDIO = CLEAN.parent / "raw" / "radio_audio"
CACHE = CLEAN.parent / "processed" / "radio_audio_probe.parquet"


def _place(src, dst) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:  # other drive or no hard links: copy
        shutil.copy2(src, dst)


def _probe(path) -> tuple[bool, float | None]:
    """(decodes, duration in s). A file is OK when its first audio frame decodes."""
    import av

    try:
        with av.open(str(path)) as c:
            dur = c.duration / 1e6 if c.duration else None
            next(c.decode(audio=0))
        return True, dur
    except Exception:
        return False, None


def build_audio(workers: int = 8) -> dict:
    radio = pd.read_parquet(CLEAN / "radio" / "radio_clips.parquet")
    src = {p.name: p for p in RAW_AUDIO.rglob("*.mp3")}  # one name in two folders is the same clip
    todo = radio.dropna(subset=["audio_path"])
    for name, rel in zip(todo.audio_file, todo.audio_path):
        _place(src[name], CLEAN / rel)

    cache = pd.read_parquet(CACHE) if CACHE.exists() else pd.DataFrame(columns=["audio_path", "audio_ok", "duration_s"])
    new = sorted(set(todo.audio_path) - set(cache.audio_path))
    if new:
        with ThreadPoolExecutor(workers) as ex:
            res = list(ex.map(lambda r: _probe(CLEAN / r), new))
        cache = pd.concat([cache, pd.DataFrame({"audio_path": new, "audio_ok": [a for a, _ in res],
                                                "duration_s": [d for _, d in res]})], ignore_index=True)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        cache.to_parquet(CACHE, index=False)
    p = cache.set_index("audio_path")
    radio["audio_ok"] = radio.audio_path.map(p.audio_ok).astype("boolean")
    radio["audio_duration_s"] = radio.audio_duration_s.fillna(radio.audio_path.map(p.duration_s)).astype("float32")
    write(radio, "radio/radio_clips.parquet")

    stats = {"radio_audio_files": int(radio.audio_path.notna().sum()),
             "radio_audio_unreadable": int((radio.audio_ok == False).sum()),  # noqa: E712 (nullable)
             "radio_audio_hours": round(float(radio.audio_duration_s.where(radio.audio_ok.fillna(False)).sum()) / 3600, 1)}
    log.info("radio audio: %s (%d probed this run)", stats, len(new))
    return stats
