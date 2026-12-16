"""Build the team-radio transcript tables for every radio clip of 2020-2026, all session types:
use the HF MikCil transcription where one exists, otherwise download the MP3 and transcribe it
locally with faster-whisper (CPU, int8). The clip lists come from OpenF1 (2023+), the FastF1
mirror (2021-22) and TracingInsights (2020).

Usage:  python -m src.data.radio_fill [--wait]                          2021-2026, races/quali/sprints
        python -m src.data.radio_fill --practice-backfill transcribe    practice and testing clips
        python -m src.data.radio_fill --year-2020                       2020 clips
        python -m src.data.radio_fill --missing-audio                   MP3s of the clips HF transcribed

  --wait   keep going until OpenF1 has team_radio files for every finished session
           (re-checks every 10 min), so it can be started while openf1.py is still running.

Output:
  data/raw/radio_audio/<session_key>/<file>.mp3         audio (2021-22: mirror/<session>/,
                                                        2020: tracinginsights/2020/...)
  data/raw/radio_transcripts/<session_key>.parquet      one row per OpenF1 clip:
      session_key, meeting_key, driver_number, date, recording_url, transcription,
      transcription_source ('hf_mikcil' | 'whisper:<model>' | None), and for Whisper rows
      audio_duration_s, avg_logprob, no_speech_prob (confidence, for filtering later)
  data/raw/radio_transcripts_2021_2022/<session>.parquet   same, with session_path as the session key
  data/raw/radio_transcripts_2020/<session>.parquet        same, with session_stem as the session key
F1 deleted almost all 2022 audio (HTTP 403), and the HF table skips 2022: those clips keep their
index row without text. Anything else that cannot be downloaded or transcribed is also left NULL.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

from .common import RAW, parse_years, setup_logging, write_parquet

O = RAW / "openf1"
AUDIO = RAW / "radio_audio"
OUT = RAW / "radio_transcripts"
OUT_MIRROR = RAW / "radio_transcripts_2021_2022"
MIRROR = "https://livetiming-mirror.fastf1.dev/static"
LIVETIMING = "https://livetiming.formula1.com/static"
log = setup_logging("radio_fill")
# Same order as openf1.PRIORITY (not imported: importing openf1 would redirect this log).
PRIORITY = ["Race", "Qualifying", "Sprint", "Sprint Qualifying", "Sprint Shootout",
            "Practice 3", "Practice 2", "Practice 1"]
# Biases Whisper toward F1 vocabulary; it does not appear in the output.
PROMPT = ("Formula 1 team radio between driver and race engineer. Box, box. Copy. Safety car, VSC. "
          "Hards, mediums, softs, inters. DRS, deg, undercut, overcut. Verstappen, Hamilton, Leclerc, "
          "Norris, Piastri, Russell, Antonelli, Sainz, Alonso.")


def hf_transcripts() -> pd.DataFrame:
    h = pd.read_parquet(RAW / "external" / "hf_team_radio.parquet")
    h["racing_number"] = pd.to_numeric(h["racing_number"], errors="coerce")
    return h.dropna(subset=["racing_number"]).sort_values("message_timestamp")


def attach_hf(clips: pd.DataFrame, hf: pd.DataFrame) -> pd.DataFrame:
    """Same car, timestamps within 10 s (validated: 100% of HF clips match an OpenF1 clip)."""
    m = pd.merge_asof(clips.sort_values("date"), hf[["message_timestamp", "racing_number", "transcription"]],
                      left_on="date", right_on="message_timestamp", left_by="driver_number",
                      right_by="racing_number", tolerance=pd.Timedelta(seconds=10), direction="nearest")
    m["transcription_source"] = m["transcription"].notna().map({True: "hf_mikcil", False: None})
    return m.drop(columns=["message_timestamp", "racing_number"])


def download(url: str, path) -> bool:
    if path.exists():
        return True
    for attempt in range(4):  # network blips: retry before leaving the clip NULL
        try:
            r = requests.get(url, timeout=60)
            break
        except requests.RequestException as e:
            if attempt == 3:
                log.warning("download failed %s: %s", url, e)
                return False
            time.sleep(15 * (attempt + 1))
    if r.status_code != 200:
        log.warning("HTTP %s for %s", r.status_code, url)
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(r.content)
    time.sleep(0.2)
    return True


def transcribe(model, path) -> dict:
    segs, info = model.transcribe(str(path), language="en", beam_size=5, vad_filter=True, initial_prompt=PROMPT)
    segs = list(segs)
    text = " ".join(s.text.strip() for s in segs).strip()
    return {"transcription": text or None,
            "audio_duration_s": info.duration,
            "avg_logprob": sum(s.avg_logprob for s in segs) / len(segs) if segs else None,
            "no_speech_prob": max((s.no_speech_prob for s in segs), default=None)}


def is_practice(session_name: str) -> bool:
    """Practice and testing sessions. A normal run saves only their clip index (who radioed when),
    because transcribing them takes ~23 h on CPU; --practice includes them, --practice-backfill
    adds them afterwards (this is how the current dataset got them)."""
    return bool(re.search(r"Practice|Day \d|Test", session_name))


def process_session(key: int, hf: pd.DataFrame, model, model_name: str, transcribe_it: bool = True) -> None:
    clips = pd.read_parquet(O / "team_radio" / f"{key}.parquet")
    fill(clips, hf, model, model_name, AUDIO / str(key), OUT / f"{key}.parquet", str(key), transcribe_it)


def audio_available(urls: list[str]) -> bool:
    """Probe first/middle/last clip: F1 deleted most 2022 audio (S3 answers 403 for every clip
    from 2022 Bahrain qualifying on), so don't try thousands of dead URLs one by one."""
    probes = {urls[0], urls[len(urls) // 2], urls[-1]}
    for _ in range(5):
        try:
            return any(requests.get(u, headers={"Range": "bytes=0-100"}, timeout=60).status_code in (200, 206)
                       for u in probes)
        except requests.RequestException as e:  # network down: wait instead of crashing the job
            log.warning("audio probe failed (%s), retrying in 60 s", type(e).__name__)
            time.sleep(60)
    return True  # still unsure: let download() try each clip and leave failures NULL


def fill(clips: pd.DataFrame, hf: pd.DataFrame, model, model_name: str, audio_dir, out_path, label: str,
         transcribe_it: bool = True) -> None:
    if clips.empty:
        write_parquet(clips, out_path)
        return
    df = attach_hf(clips, hf)
    todo = df.index[df["transcription"].isna()] if transcribe_it else []
    if len(todo) and not audio_available(list(df.loc[todo, "recording_url"])):
        log.warning("%s: audio no longer on the server, %d clips left NULL", label, len(todo))
        todo = []
    for i in todo:
        url = df.at[i, "recording_url"]
        path = audio_dir / url.rsplit("/", 1)[-1]
        if download(url, path):
            try:
                res = transcribe(model, path)
            except Exception as e:  # corrupt / empty audio
                log.warning("transcription failed %s: %s", path, e)
                continue
            for k, v in res.items():
                df.at[i, k] = v
            if res["transcription"]:
                df.at[i, "transcription_source"] = f"whisper:{model_name}"
    write_parquet(df, out_path)
    log.info("session %s: %d clips, %d from HF, %d transcribed, %d still NULL", label, len(df),
             (df.transcription_source == "hf_mikcil").sum(),
             df.transcription_source.fillna("").str.startswith("whisper").sum(), df.transcription.isna().sum())


def mirror_clips(session_path: str) -> pd.DataFrame:
    """Radio clip index of a 2021-2022 session from the FastF1 mirror's TeamRadio stream
    (lines of 'HH:MM:SS.mmm{json}', Captures given as a list or as a dict)."""
    r = requests.get(f"{MIRROR}/{session_path}TeamRadio.jsonStream", timeout=60)
    if r.status_code != 200:
        return pd.DataFrame()
    rows = []
    for line in r.content.decode("utf-8-sig").splitlines():
        if "{" not in line:
            continue
        caps = json.loads(line[line.index("{"):]).get("Captures", [])
        for c in caps.values() if isinstance(caps, dict) else caps:
            rows.append({"date": c["Utc"], "driver_number": int(c["RacingNumber"]),
                         "recording_url": f"{LIVETIMING}/{session_path}{c['Path']}"})
    df = pd.DataFrame(rows).drop_duplicates("recording_url")
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"], utc=True, format="ISO8601")
        df.insert(0, "session_path", session_path)
    return df


def fill_mirror_years(years: list[int], hf: pd.DataFrame, model, model_name: str, practice: bool) -> None:
    for year in years:
        idx = None
        for _ in range(10):  # network can drop for minutes at a time; wait instead of crashing
            try:
                idx = json.loads(requests.get(f"{MIRROR}/{year}/Index.json", timeout=60).content.decode("utf-8-sig"))
                break
            except requests.RequestException as e:
                log.warning("mirror index %s unreachable (%s), retrying in 60 s", year, type(e).__name__)
                time.sleep(60)
        if idx is None:
            continue  # try again on the next pass
        for m in idx["Meetings"]:
            for s in m["Sessions"]:
                path = s.get("Path")
                if not path:
                    continue
                stem = path.rstrip("/").replace("/", "__")
                out = OUT_MIRROR / f"{stem}.parquet"
                if not out.exists():
                    try:
                        fill(mirror_clips(path), hf, model, model_name, AUDIO / "mirror" / stem, out, stem,
                             practice or not is_practice(path))
                    except Exception:
                        log.exception("session %s failed; it will be retried on the next pass", stem)
                        time.sleep(60)


def expected_sessions() -> set[int]:
    s = pd.read_parquet(O / "sessions.parquet")
    done = s["date_end"] < datetime.now(timezone.utc) - timedelta(hours=3)
    if "is_cancelled" in s.columns:
        done &= ~s["is_cancelled"].fillna(False).astype(bool)
    return set(s.loc[done, "session_key"].astype(int))


def run(model_name: str, wait: bool, mirror_years: list[int], practice: bool) -> None:
    from faster_whisper import WhisperModel

    model = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=10)
    hf = hf_transcripts()
    while True:
        available = {int(p.stem) for p in (O / "team_radio").glob("*.parquet")}
        todo = available - {int(p.stem) for p in OUT.glob("*.parquet")}
        # Same order as the OpenF1 download: races first, then qualifying, sprints, practice.
        s = pd.read_parquet(O / "sessions.parquet")
        s = s[s.session_key.isin(todo)].assign(_prio=lambda d: d.session_name.map(
            {n: i for i, n in enumerate(PRIORITY)}).fillna(len(PRIORITY)))
        for key, name in s.sort_values(["_prio", "date_start"])[["session_key", "session_name"]].itertuples(index=False):
            try:
                process_session(int(key), hf, model, model_name, practice or not is_practice(name))
            except Exception:  # one bad session (or a network outage) must not stop the whole job
                log.exception("session %s failed; it will be retried on the next pass", key)
                time.sleep(60)
        missing = expected_sessions() - available
        if todo:
            continue  # re-list: OpenF1 may have added sessions meanwhile; 2023+ comes first
        # 2021-2022 (before OpenF1) only once every listed OpenF1 session is done.
        fill_mirror_years(mirror_years, hf, model, model_name, practice)
        if not wait or not missing:
            break
        log.info("waiting for OpenF1 team_radio of %d more sessions", len(missing))
        time.sleep(600)
    log.info("done")


def practice_files() -> list[tuple]:
    """(transcript file, audio folder) of every practice/testing session saved as index only."""
    names = pd.read_parquet(O / "sessions.parquet").set_index("session_key").session_name
    out = [(f, AUDIO / f.stem) for f in OUT.glob("*.parquet") if is_practice(str(names.get(int(f.stem), "")))]
    out += [(f, AUDIO / "mirror" / f.stem) for f in OUT_MIRROR.glob("*.parquet") if is_practice(f.stem)]
    return sorted(out)


def practice_backfill(model_name: str, transcribe_it: bool, shard: tuple[int, int] = (0, 1),
                      threads: int = 10) -> None:
    """Fill in practice radio skipped earlier: download every clip's MP3 (F1 already deleted the
    2022 audio, so keep a copy), then optionally transcribe and update the session file.
    shard=(i, n) processes every n-th session starting at i, so n processes can share the work
    (one Whisper process does not use 16 threads efficiently; two with 8 each go faster)."""
    model = None
    if transcribe_it:
        from faster_whisper import WhisperModel
        model = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=threads)
    shard_i, shard_n = shard
    for f, audio_dir in practice_files()[shard_i::shard_n]:
        df = pd.read_parquet(f)
        if df.empty or "recording_url" not in df:
            continue
        if "transcription" not in df:
            df["transcription"] = None
        todo = df.index[df.transcription.isna()]
        if not len(todo) or not audio_available(list(df.loc[todo, "recording_url"])):
            continue  # nothing left, or the audio was deleted (2022)
        got = 0
        for i in todo:
            url = df.at[i, "recording_url"]
            path = audio_dir / url.rsplit("/", 1)[-1]
            if not download(url, path):
                continue
            got += 1
            if model is None:
                continue
            try:
                res = transcribe(model, path)
            except Exception as e:
                log.warning("transcription failed %s: %s", path, e)
                continue
            for k, v in res.items():
                df.at[i, k] = v
            if res["transcription"]:
                df.at[i, "transcription_source"] = f"whisper:{model_name}"
        if model is not None:
            write_parquet(df, f)
        log.info("practice %s: %d clips, %d audio saved%s", f.stem, len(df), got,
                 f", {df.transcription.notna().sum()} transcribed" if model is not None else "")
    log.info("practice backfill done%s", f" (shard {shard_i}/{shard_n})" if shard_n > 1 else "")


OUT_2020 = RAW / "radio_transcripts_2020"


def fill_2020(model_name: str, shard: tuple[int, int] = (0, 1), threads: int = 10) -> None:
    """2020 has no OpenF1 index: take TracingInsights' clip list (audio already saved under
    radio_audio/tracinginsights/2020), use the HF transcription where one exists (race clips),
    transcribe the rest with Whisper. One file per session in radio_transcripts_2020/."""
    from faster_whisper import WhisperModel

    model = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=threads)
    hf = hf_transcripts()
    audio = {p.name: p for p in (AUDIO / "tracinginsights" / "2020").rglob("*.mp3")}
    files = sorted((RAW / "tracinginsights" / "team_radio").glob("2020__*.parquet"))
    shard_i, shard_n = shard
    for f in files[shard_i::shard_n]:
        out = OUT_2020 / f.name
        if out.exists():
            continue
        t = pd.read_parquet(f)
        clips = pd.DataFrame({"session_stem": f.stem, "date": pd.to_datetime(t.date, utc=True, format="ISO8601"),
                              "driver_number": pd.to_numeric(t.dNum, errors="coerce"), "recording_url": t.url})
        df = attach_hf(clips.dropna(subset=["driver_number"]).astype({"driver_number": int}), hf)
        for i in df.index[df.transcription.isna()]:
            path = audio.get(df.at[i, "recording_url"].rsplit("/", 1)[-1])
            if path is None:
                continue
            try:
                res = transcribe(model, path)
            except Exception as e:
                log.warning("transcription failed %s: %s", path, e)
                continue
            for k, v in res.items():
                df.at[i, k] = v
            if res["transcription"]:
                df.at[i, "transcription_source"] = f"whisper:{model_name}"
        write_parquet(df, out)
        log.info("2020 %s: %d clips, %d from HF, %d transcribed, %d still NULL", f.stem, len(df),
                 (df.transcription_source == "hf_mikcil").sum(),
                 df.transcription_source.fillna("").str.startswith("whisper").sum(), df.transcription.isna().sum())
    log.info("2020 radio done%s", f" (shard {shard_i}/{shard_n})" if shard_n > 1 else "")


def download_missing_audio() -> None:
    """Save the MP3 of clips that were transcribed from the HF table (no audio was needed then),
    so voice features can be computed for every clip. 2022 audio is gone (HTTP 403); 2021 came
    back online in Oct 2026, so the mirror sessions are tried as well."""
    got = failed = 0
    files = [(f, AUDIO / f.stem) for f in sorted(OUT.glob("*.parquet"))]
    files += [(f, AUDIO / "mirror" / f.stem) for f in sorted(OUT_MIRROR.glob("*.parquet"))]
    for f, audio_dir in files:
        df = pd.read_parquet(f)
        if df.empty or "recording_url" not in df:
            continue
        missing = [u for u in df.recording_url if not (audio_dir / u.rsplit("/", 1)[-1]).exists()]
        if not missing or not audio_available(missing):
            continue
        for u in missing:
            ok = download(u, audio_dir / u.rsplit("/", 1)[-1])
            got, failed = got + ok, failed + (not ok)
        log.info("audio %s: %d missing clips fetched (total %d saved, %d failed)", f.stem, len(missing), got, failed)
    log.info("missing audio done: %d saved, %d failed", got, failed)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Benchmarked on 30 clips vs the HF transcripts (CPU int8): small.en WER 0.20 at 4.8x realtime,
    # medium.en 0.18 at 1.9x, large-v3-turbo 0.135 at 1.6x.
    ap.add_argument("--model", default="large-v3-turbo")
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--mirror-years", default="2021-2022", help="pre-OpenF1 years read from the FastF1 mirror")
    ap.add_argument("--practice", action="store_true", help="also transcribe practice/testing radio (~23 h on CPU)")
    ap.add_argument("--practice-backfill", choices=["download", "transcribe"],
                    help="revisit practice sessions saved as index only: 'download' saves every MP3, "
                         "'transcribe' also transcribes them (uses saved MP3s)")
    ap.add_argument("--shard", default="0/1", help="i/n: this process takes every n-th practice session from i")
    ap.add_argument("--threads", type=int, default=10, help="CPU threads for Whisper")
    ap.add_argument("--year-2020", action="store_true", help="transcribe the 2020 clips (TracingInsights index)")
    ap.add_argument("--missing-audio", action="store_true", help="download MP3s of HF-transcribed clips")
    args = ap.parse_args()
    if args.year_2020:
        i, n = (int(x) for x in args.shard.split("/"))
        fill_2020(args.model, (i, n), args.threads)
    elif args.missing_audio:
        download_missing_audio()
    elif args.practice_backfill:
        i, n = (int(x) for x in args.shard.split("/"))
        practice_backfill(args.model, args.practice_backfill == "transcribe", (i, n), args.threads)
    else:
        run(args.model, args.wait, parse_years(args.mirror_years), args.practice)
