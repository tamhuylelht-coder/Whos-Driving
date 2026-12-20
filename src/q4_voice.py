"""Q4, voice: find the driver's speech in each radio clip and measure pitch, loudness and speaking rate.

Usage:  python -m src.q4_voice [--workers 8]        (about 10 minutes on a laptop, no GPU)

One clip often holds both the race engineer and the driver, so the voice is measured per piece of
speech, and each piece is given to one of the two:
  1. Silero VAD (inside faster-whisper) finds speech; long stretches are cut into pieces of ~2 s.
  2. A speaker-recognition model turns every piece into a vector (same voice -> similar vectors).
  3. The pieces of one driver in one season are grouped into voices. The words of the clip tell which
     voice is the driver: an engineer says the driver's name, a driver says "my tyres", "I have no grip".

Output (data/processed/, not in git):
  q4_speech.parquet   one row per piece: audio_file, start_s, end_s, pitch_hz, loudness_db, syll_per_s, vector
  q4_voice.parquet    the same without the vector, plus role (driver / engineer / unsure)
"""
from __future__ import annotations

import argparse
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src.data.common import ROOT, setup_logging, write_parquet
from src.q4_radio import CLEAN, PROCESSED, race_clips

MODEL = ROOT / "data" / "cache" / "models" / "campplus_voxceleb.onnx"  # 28 MB, WeSpeaker CAM++ (VoxCeleb)
MODEL_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
             "wespeaker_en_voxceleb_CAM++.onnx")
RATE = 16000
PIECE_S, MIN_S = 2.0, 0.6     # target length of a piece; shorter speech is skipped
SAME_VOICE = 0.45             # two voices closer than this (cosine) are merged
SAME_DRIVER = 0.60            # a voice this close to the driver's reference voice is the driver
MARGIN = 0.10                 # a piece must be this much closer to one voice than to the other
MIN_PIECES = 30               # driver-seasons with fewer pieces are left 'unsure'
_model = None


# --- step 1 and 2: pieces of speech, with their measures and their voice vector ------------------
def measure(sound: np.ndarray) -> dict:
    """Pitch (median of voiced frames), loudness (mean dB) and syllables per second of one piece."""
    import parselmouth

    snd = parselmouth.Sound(sound.astype("float64"), RATE)
    pitch = snd.to_pitch_ac(pitch_floor=75, pitch_ceiling=400, voicing_threshold=0.5)
    f0 = pitch.selected_array["frequency"]
    voiced = f0 > 0
    inten = snd.to_intensity(minimum_pitch=75, time_step=0.01)
    db, t = inten.values[0], inten.xs()
    # syllables = loudness peaks in voiced speech that rise at least 2 dB above the dip before them
    is_voiced = np.interp(t, pitch.xs(), voiced.astype(float)) > 0.5
    peaks, low = 0, np.inf
    for i in range(1, len(db) - 1):
        low = min(low, db[i])
        if db[i] >= db[i - 1] and db[i] > db[i + 1] and db[i] - low > 2 and is_voiced[i] and db[i] > np.median(db) - 5:
            peaks, low = peaks + 1, db[i]
    return {"pitch_hz": float(np.median(f0[voiced])) if voiced.sum() >= 15 else np.nan,
            "loudness_db": float(np.mean(db)) if len(db) else np.nan,
            "syll_per_s": peaks / (len(sound) / RATE)}


def clip_pieces(job: tuple[str, str]) -> list[dict]:
    global _model
    from faster_whisper.audio import decode_audio
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    if _model is None:
        import sherpa_onnx
        _model = sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(MODEL), num_threads=1))
    audio_file, path = job
    sound = decode_audio(str(CLEAN / path), sampling_rate=RATE)
    rows = []
    for s in get_speech_timestamps(sound, VadOptions(min_silence_duration_ms=200, speech_pad_ms=50)):
        n = max(1, round((s["end"] - s["start"]) / RATE / PIECE_S))
        edges = np.linspace(s["start"], s["end"], n + 1).astype(int)
        for a, b in zip(edges, edges[1:]):
            if (b - a) / RATE < MIN_S:
                continue
            stream = _model.create_stream()
            stream.accept_waveform(RATE, sound[a:b])
            stream.input_finished()
            if not _model.is_ready(stream):
                continue
            v = np.asarray(_model.compute(stream), dtype="float32")
            rows.append({"audio_file": audio_file, "start_s": a / RATE, "end_s": b / RATE,
                         **measure(sound[a:b]), "vector": v / np.linalg.norm(v)})
    return rows


# --- step 3: which voice is the driver? ----------------------------------------------------------
FIRST_PERSON = re.compile(r"\b(I'm|I am|I have|I've|I can't|I can|I don't|I need|I think|I was|I got|my|me)\b", re.I)
ENGINEER = re.compile(r"\b(box(ing)? this lap|box,? box|target|plan [A-D]\b|strat|laps? (to go|remaining)|gap (to|behind|ahead)|"
                      r"behind you|ahead of you|we are happy|we're happy|keep pushing|mode \w+|good job|head down|"
                      r"last lap|overtake (is )?available|we need|please)\b", re.I)


def word_score(text: str, names: list[str]) -> float:
    """> 0: sounds like the driver, < 0: sounds like the engineer. Only used summed over many clips."""
    named = any(re.search(rf"\b{re.escape(n)}\b", text, re.I) for n in names)
    return min(len(FIRST_PERSON.findall(text)), 3) - 2 * named - min(len(ENGINEER.findall(text)), 3)


def voices(vec: np.ndarray) -> np.ndarray:
    """Group the pieces of one driver-season into voices (average-linkage clustering, cosine distance)."""
    from sklearn.cluster import AgglomerativeClustering

    return AgglomerativeClustering(n_clusters=None, distance_threshold=1 - SAME_VOICE, metric="cosine",
                                   linkage="average").fit_predict(vec)


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def assign_roles(pieces: pd.DataFrame, clips: pd.DataFrame, log) -> pd.DataFrame:
    """The words decide first. Then the driver's own voice, taken from the seasons where the words are
    clear, settles the rest: a driver sounds the same every year, while engineers differ between teams."""
    drivers = pd.read_parquet(CLEAN / "reference" / "drivers.parquet").set_index("driver_id")
    p = pieces.merge(clips[["audio_file", "driver_id", "season", "transcription"]], on="audio_file")
    p["role"], p["margin"] = "unsure", np.nan

    # voices of every driver-season: centre, size and word score
    found = {}
    for (driver, season), g in p.groupby(["driver_id", "season"]):
        if len(g) < MIN_PIECES:
            continue
        vec = np.stack(g.vector)
        lab = voices(vec)
        size = pd.Series(lab).value_counts()
        names = [str(drivers.given_name.get(driver, driver)), str(drivers.family_name.get(driver, driver))]
        score = g.groupby("audio_file").transcription.first().map(lambda t: word_score(t, names))
        share = pd.crosstab(g.audio_file, lab, normalize="index")
        found[driver, season] = [{"centre": unit(vec[lab == k].mean(0)), "n": int(n),
                                  "words": float(np.average(score, weights=share[k] ** 2 + 1e-9))}
                                 for k, n in size.items() if n >= max(5, 0.03 * len(g))]

    for driver in p.driver_id.unique():
        seasons = {s: v for (d, s), v in found.items() if d == driver and len(v) >= 2}
        # reference voice: the most driver-like voice of the seasons with a clear difference in words
        clear = [max(v, key=lambda x: x["words"]) for v in seasons.values()
                 if max(x["words"] for x in v) - min(x["words"] for x in v) > 0.6 and max(x["words"] for x in v) > 0]
        ref = unit(sum(x["centre"] * x["n"] for x in clear)) if clear else None
        for s, v in seasons.items():
            for x in v:
                x["like_ref"] = float(x["centre"] @ ref) if ref is not None else np.nan
            if ref is None:
                continue  # no season of this driver has two clearly different voices
            drv = [x for x in v if x["like_ref"] > SAME_DRIVER]
            eng = [x for x in v if x["like_ref"] <= SAME_DRIVER]
            if not drv or not eng:
                log.info("%s %s: only one voice found, left unsure", driver, s)
                continue
            idx = p.index[(p.driver_id == driver) & (p.season == s)]
            vec = np.stack(p.loc[idx, "vector"])
            m = (np.max([vec @ x["centre"] for x in drv], axis=0) - np.max([vec @ x["centre"] for x in eng], axis=0))
            p.loc[idx, "margin"] = m
            p.loc[idx, "role"] = np.select([m > MARGIN, m < -MARGIN], ["driver", "engineer"], "unsure")
            log.info("%s %s: %d pieces, driver %s, pit wall %s, driver share %.0f%%", driver, s, len(idx),
                     [(x["n"], round(x["words"], 1), round(x["like_ref"], 2)) for x in drv],
                     [(x["n"], round(x["words"], 1), round(x["like_ref"], 2)) for x in eng], 100 * (m > MARGIN).mean())
    return p.drop(columns=["vector", "transcription"])


def main(workers: int) -> None:
    log = setup_logging("q4_voice")
    clips, _ = race_clips()
    path = PROCESSED / "q4_speech.parquet"
    if not MODEL.exists():
        import requests
        MODEL.parent.mkdir(parents=True, exist_ok=True)
        MODEL.write_bytes(requests.get(MODEL_URL, timeout=300).content)
    if path.exists():
        pieces = pd.read_parquet(path)
    else:
        jobs = list(zip(clips.audio_file, clips.audio_path))
        with ProcessPoolExecutor(workers) as pool:
            pieces = pd.DataFrame([r for rows in pool.map(clip_pieces, jobs, chunksize=20) for r in rows])
        write_parquet(pieces, path)
    log.info("%d pieces of speech from %d clips", len(pieces), pieces.audio_file.nunique())
    voice = assign_roles(pieces, clips, log)
    write_parquet(voice, PROCESSED / "q4_voice.parquet")
    log.info("roles: %s", voice.role.value_counts(normalize=True).round(3).to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    main(ap.parse_args().workers)
