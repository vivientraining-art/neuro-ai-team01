"""Team 01 - Vivien Strudel
Question: can heart rate and breathing tell whether a 10 s video activated someone?

Step 1 (this file): for every emotion-video trial, extract
  - the heart-rate curve second by second, from 3 s before to 10 s after video onset
  - breathing rate and breathing amplitude, before and during the video
  - simple signal-quality checks
and write one row per trial in trials.csv.

Step 2 (analysis.py, called at the end): cleaning, statistics, models and figures,
written to out/results/. The same analysis can be re-run locally:
    python analysis.py trials.csv results/
"""

import json
import os
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import mne
import neurokit2 as nk
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- settings
TASK = "emotion-video"          # which recording to read
TRIAL_TYPE = "emotion_video"    # which events are trials
FS = 1000                       # sampling rate of ECG and respiration (Hz)
PRE_S = 3                       # seconds before onset used as baseline (preparation screen)
RESP_PRE_S = 5                  # breathing needs a longer baseline: one breath is ~3-4 s
VIDEO_S = 10                    # video duration
MAX_FILES = int(os.environ.get("MAX_FILES", "0"))   # 0 = all files (put "5" for a quick test)
WORKERS = int(os.environ.get("WORKERS", str(min(32, os.cpu_count() or 1))))


def heart_and_breath(bdf: Path):
    """Read only the ECG and Resp channels, clean them, return 1 kHz series."""
    raw = mne.io.read_raw_bdf(bdf, include=["ECG", "Resp"], preload=True, verbose="ERROR")
    ecg = raw.get_data(picks="ECG")[0]
    resp = raw.get_data(picks="Resp")[0]

    ecg_sig, ecg_info = nk.ecg_process(ecg, sampling_rate=FS)
    rsp_sig, _ = nk.rsp_process(resp, sampling_rate=FS)

    return {
        "hr": ecg_sig["ECG_Rate"].to_numpy(),          # beats per minute, interpolated
        "rpeaks": np.asarray(ecg_info["ECG_R_Peaks"]),  # sample index of each beat
        "rsp_rate": rsp_sig["RSP_Rate"].to_numpy(),    # breaths per minute
        "rsp_amp": rsp_sig["RSP_Amplitude"].to_numpy(),
        "n": len(ecg),
    }


def window_mean(x, start_s, end_s):
    a, b = int(round(start_s * FS)), int(round(end_s * FS))
    if a < 0 or b > len(x) or b <= a:
        return np.nan
    return float(np.nanmean(x[a:b]))


def beat_quality(rpeaks, start_s, end_s):
    """Share of beat-to-beat intervals that are physiologically plausible (300-2000 ms)."""
    p = rpeaks[(rpeaks >= start_s * FS) & (rpeaks < end_s * FS)]
    if len(p) < 3:
        return 0.0
    rr = np.diff(p) / FS * 1000
    return float(np.mean((rr > 300) & (rr < 2000)))


def one_recording(bdf: Path) -> list[dict]:
    meta_file = bdf.parent / bdf.name.replace(f"_task-{TASK}_multimodal.bdf", "_metadata.json")
    meta = json.loads(meta_file.read_text())
    origin = meta["dataset_export"]["segments"][TASK]["metadata_time_origin_s"]
    participant = meta["dataset_export"]["participant_id"]
    day = meta["dataset_export"]["day"]

    s = heart_and_breath(bdf)
    duration = s["n"] / FS

    rows = []
    trials = [e for e in meta["events"] if e.get("trial_type") == TRIAL_TYPE]
    for i, ev in enumerate(trials):
        t0 = ev["onset_s"] - origin              # onset inside this recording
        if t0 - RESP_PRE_S < 0 or t0 + VIDEO_S > duration:
            continue                             # no room for baseline or video: skip
        row = {
            "participant_id": participant,
            "day": day,
            "trial_index": i,
            "marker_id": ev.get("marker_id"),
            "video": ev.get("media_file"),
            "emotion_label_meta": ev.get("emotion_label"),
            "arousal_meta": ev.get("arousal_score"),
            "valence_meta": ev.get("valence_score"),
            "onset_in_file_s": round(t0, 3),
        }
        # heart-rate curve, 1 value per second, from -3 s to +10 s
        for k in range(-PRE_S, VIDEO_S):
            row[f"hr_{k:+d}"] = window_mean(s["hr"], t0 + k, t0 + k + 1)
        row["hr_pre"] = window_mean(s["hr"], t0 - PRE_S, t0)
        row["hr_video"] = window_mean(s["hr"], t0, t0 + VIDEO_S)
        # breathing
        row["rsp_rate_pre"] = window_mean(s["rsp_rate"], t0 - RESP_PRE_S, t0)
        row["rsp_rate_video"] = window_mean(s["rsp_rate"], t0, t0 + VIDEO_S)
        row["rsp_amp_pre"] = window_mean(s["rsp_amp"], t0 - RESP_PRE_S, t0)
        row["rsp_amp_video"] = window_mean(s["rsp_amp"], t0, t0 + VIDEO_S)
        # quality
        row["beat_quality"] = beat_quality(s["rpeaks"], t0 - PRE_S, t0 + VIDEO_S)
        rows.append(row)
    return rows


def process(data_dir: Path, out_dir: Path) -> None:
    files = sorted(data_dir.glob(f"CURATED/P*/P*_task-{TASK}_multimodal.bdf"))
    if MAX_FILES:
        files = files[:MAX_FILES]
    print(f"{len(files)} {TASK} recording(s), {WORKERS} workers", flush=True)

    rows, errors = [], []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        jobs = {pool.submit(one_recording, f): f for f in files}
        for n, job in enumerate(as_completed(jobs), 1):
            f = jobs[job]
            try:
                r = job.result()
                rows.extend(r)
                print(f"[{n}/{len(files)}] {f.name}: {len(r)} trials", flush=True)
            except Exception as exc:  # one bad file must not stop the run
                errors.append({"file": f.name, "error": repr(exc)})
                print(f"[{n}/{len(files)}] {f.name}: ERROR {exc!r}", flush=True)
                traceback.print_exc()
            if n % 25 == 0:  # save progress in case the 1 h limit is hit
                pd.DataFrame(rows).to_csv(out_dir / "trials_partial.csv", index=False)

    trials = pd.DataFrame(rows)
    # Ratings come from the session metadata (arousal_score, valence_score). Where the trial can be
    # matched to labels_train.csv the two agree (r = 0.9995); the marker join itself is not reliable.
    trials.to_csv(out_dir / "trials.csv", index=False)
    pd.DataFrame(errors).to_csv(out_dir / "errors.csv", index=False)
    print(f"wrote trials.csv: {len(trials)} trials from {len(files) - len(errors)} recordings, "
          f"{len(errors)} errors", flush=True)

    # Step 2: analysis (skipped on the sample, which has no emotion-video recordings)
    if len(trials) and trials["participant_id"].nunique() >= 20:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from analysis import run
        run(out_dir / "trials.csv", out_dir / "results")
