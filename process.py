"""Team 01 - Vivien Strudel
Question: during a 10-second video, does lower valence reduce heart rate?

Step 1 (this file): for every emotion-video trial, extract
  - the heart-rate curve second by second, from 3 s before to 10 s after video onset
  - breathing rate and breathing amplitude, before and during the video
  - for the brief comparison with other modalities, with the same windows:
      skin conductance (GSR, microsiemens), pupil diameter (mm, both eyes),
      posterior EEG alpha power (8-12 Hz, channels O1 O2 POz PO3 PO4 PO7 PO8)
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
from scipy.signal import welch

# ---------------------------------------------------------------- settings
TASK = "emotion-video"          # which recording to read
TRIAL_TYPE = "emotion_video"    # which events are trials
FS = 1000                       # sampling rate of ECG and respiration (Hz)
PRE_S = 3                       # seconds before onset used as baseline (preparation screen)
RESP_PRE_S = 5                  # breathing needs a longer baseline: one breath is ~3-4 s
VIDEO_S = 10                    # video duration
MAX_FILES = int(os.environ.get("MAX_FILES", "0"))   # 0 = all files (put "5" for a quick test)
WORKERS = int(os.environ.get("WORKERS", str(min(16, os.cpu_count() or 1))))  # ~1 GB RAM per worker
EEG_POSTERIOR = ["O1", "O2", "POz", "PO3", "PO4", "PO7", "PO8"]
ALPHA = (8, 12)          # Hz
BROAD = (1, 40)          # Hz, used to flag artefacts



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


def other_signals(bdf: Path):
    """Skin conductance, pupil and posterior EEG, read with the HABS loader.

    The loader converts GSR to microsiemens and places the lower-rate eye-tracking
    samples on the 1 kHz timeline (NaN between eye-tracking samples)."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from bdf_loader import load_bdf
    _, df, _ = load_bdf(bdf)
    gsr = np.array(df["GSR"], dtype=float, copy=True)
    gsr = nk.signal_filter(np.nan_to_num(gsr, nan=np.nanmedian(gsr)), sampling_rate=FS, highcut=3, method="butterworth", order=4)
    eeg = df[[c for c in EEG_POSTERIOR if c in df.columns]].to_numpy(dtype=float).T
    if {"pupildiameter_le", "pupildiameter_ri"} <= set(df.columns):
        left, right = (np.array(df[c], dtype=float, copy=True) for c in ("pupildiameter_le", "pupildiameter_ri"))
        n_eye = np.sum(~np.isnan(left))
        left[(left <= 0.5) | (left > 9)] = np.nan          # blinks and tracking losses
        right[(right <= 0.5) | (right > 9)] = np.nan
        with np.errstate(all="ignore"):
            pupil = np.nanmean(np.vstack([left, right]), axis=0)
        eye_rate = n_eye / (len(df) / FS) if len(df) else np.nan
    else:                                                 # some recordings have no eye tracking
        pupil, eye_rate = np.full(len(df), np.nan), np.nan
    del df
    return {"gsr": gsr, "pupil": pupil, "eeg": eeg, "eye_rate": eye_rate}


def band_power(eeg, start_s, end_s, band):
    """log10 mean power in a frequency band, averaged over channels (Welch, 1 s segments)."""
    a, b = int(round(start_s * FS)), int(round(end_s * FS))
    if a < 0 or b > eeg.shape[1] or b - a < FS:
        return np.nan
    seg = eeg[:, a:b]
    if np.isnan(seg).any():
        return np.nan
    f, p = welch(seg - seg.mean(axis=1, keepdims=True), fs=FS, nperseg=FS, axis=1)
    m = (f >= band[0]) & (f <= band[1])
    return float(np.log10(p[:, m].mean()))


def valid_share(x, start_s, end_s, rate):
    a, b = int(round(start_s * FS)), int(round(end_s * FS))
    if a < 0 or b > len(x) or not rate:
        return 0.0
    return float(np.sum(~np.isnan(x[a:b])) / ((end_s - start_s) * rate))


def window_max(x, start_s, end_s):
    a, b = int(round(start_s * FS)), int(round(end_s * FS))
    if a < 0 or b > len(x) or b <= a:
        return np.nan
    return float(np.nanmax(x[a:b]))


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
    o = other_signals(bdf)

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
        # skin conductance (microsiemens): tonic change and largest rise (phasic response)
        row["gsr_pre"] = window_mean(o["gsr"], t0 - PRE_S, t0)
        row["gsr_video"] = window_mean(o["gsr"], t0 + 1, t0 + VIDEO_S)
        row["gsr_max_video"] = window_max(o["gsr"], t0 + 1, t0 + VIDEO_S)
        # pupil diameter (mm), mean of both eyes
        row["pupil_pre"] = window_mean(o["pupil"], t0 - PRE_S, t0)
        row["pupil_video"] = window_mean(o["pupil"], t0 + 1, t0 + VIDEO_S)
        row["pupil_valid_pre"] = valid_share(o["pupil"], t0 - PRE_S, t0, o["eye_rate"])
        row["pupil_valid_video"] = valid_share(o["pupil"], t0 + 1, t0 + VIDEO_S, o["eye_rate"])
        # posterior EEG, log10 power
        row["alpha_pre"] = band_power(o["eeg"], t0 - PRE_S, t0, ALPHA)
        row["alpha_video"] = band_power(o["eeg"], t0 + 1, t0 + VIDEO_S, ALPHA)
        row["broad_pre"] = band_power(o["eeg"], t0 - PRE_S, t0, BROAD)
        row["broad_video"] = band_power(o["eeg"], t0 + 1, t0 + VIDEO_S, BROAD)
        # quality
        row["beat_quality"] = beat_quality(s["rpeaks"], t0 - PRE_S, t0 + VIDEO_S)
        rows.append(row)
    return rows


def process(data_dir: Path, out_dir: Path) -> None:
    import time
    start = time.time()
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

    # Step 2: analysis (skipped on the sample, which has no emotion-video recordings, and skipped
    # when the extraction took so long that the 1 h job limit could be reached; then run
    # "python analysis.py trials.csv results/" separately)
    elapsed_min = (time.time() - start) / 60
    if elapsed_min > 30:
        print(f"extraction took {elapsed_min:.0f} min: analysis skipped to stay under the time limit", flush=True)
    elif len(trials) and trials["participant_id"].nunique() >= 20:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from analysis import run
        run(out_dir / "trials.csv", out_dir / "results")
