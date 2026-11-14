# Do unpleasant videos slow down the heart?

**Neuro-AI Hackathon 2026 · Team 01 (Multimodal AI) · Vivien Strudel**

## The question

> **Do unpleasant videos slow down the heart more than calm videos?**
> Secondary: **do activating videos change the breathing rate?**

We use only heart rate (ECG) and breathing, because they can be measured with simple, cheap sensors (a chest strap, a watch).

**Short answer: yes.** With an unpleasant video (fear, disgust, anger), heart rate drops **1.1 bpm more** than with a calm video (relaxation, neutral) — 95% CI 0.9 to 1.3 bpm, p < 0.001, 337 participants. Pleasant and activating videos (joy, excitement) make breathing slow down **0.4 breaths/min less** than calm videos (p < 0.001).
But the effect is too small to be seen in one person watching one video.

## Data

- HABS multimodal dataset, `emotion-video` task, all available recordings (read on the HABS platform at `/data`).
- Signals used: **ECG** (1 kHz) and **respiration belt** (1 kHz). No EEG, no skin conductance, no eye tracking.
- Labels: the participant's own ratings after each video: **arousal** (1 = calm, 9 = very activated) and **valence** (1 = unpleasant, 9 = pleasant), taken from the session metadata.
- After quality control: **27,204 trials, 337 participants, 559 sessions** (from 29,474 extracted trials; every exclusion rule is counted in `results/summary.json`).

## Method

1. **Extraction** (`process.py`). For each video trial:
   - heart rate second by second, from 3 s before to 10 s after video onset (R-peak detection with NeuroKit2);
   - breathing rate and breathing amplitude, 5 s before vs during the video;
   - a beat-quality score (share of plausible beat-to-beat intervals).
2. **Quality control** (`analysis.py`). Trials removed if: beat quality < 95%, heart rate outside 40–180 bpm, breathing rate outside 4–40 breaths/min, missing rating, or session with fewer than 20 trials.
3. **Features**, all relative to the 3 s before the video: mean heart-rate change, deepest deceleration (1–7 s), late change (6–10 s), breathing-rate change, breathing-amplitude ratio.
4. **Main question**: for each participant, mean heart-rate and breathing change for unpleasant (fear, disgust, anger), pleasant & activating (joy, excitement) and calm (relaxation, neutral) videos; differences between types, averaged over participants (t-test, 95% CI).
5. **Check — prediction**: high vs low arousal (split at each session's own median, because people use the scale differently). Logistic regression. **Always tested on participants never seen in training** (5-fold GroupKFold by participant). 95% confidence intervals by bootstrap over participants.
6. **Baselines**: chance (AUC 0.5) and a **video-only reference** — predicting from how activating the same video was for the training participants, with no physiology at all.
7. **Physiology**: average heart-rate curves by type of video; within-person correlations; video-level correlations (each video averaged over ~100 people); a control for breathing.

## Results

### Main answer: unpleasant videos slow the heart more

Each participant is compared with himself (mean change during seconds 1–10 vs the 3 s before the video), then differences are averaged over 337 participants.

| Comparison | Heart rate | Breathing rate |
|---|---|---|
| Unpleasant − calm | **−1.08 bpm** [−1.29, −0.86], p < 0.001 | +0.07 /min [−0.11, 0.25], n.s. |
| Unpleasant − pleasant & activating | **−0.72 bpm** [−0.94, −0.50], p < 0.001 | −0.29 /min [−0.46, −0.12], p < 0.001 |
| Pleasant & activating − calm | −0.36 bpm [−0.59, −0.13], p = 0.003 | **+0.36 /min** [0.17, 0.55], p < 0.001 |

So it is not "strong emotion" that slows the heart most: it is **unpleasantness**. Breathing, on the other hand, reacts to **pleasant activation**.

### The heart-rate curve: why the heart slows down

![heart rate curve](results/fig1_heart_rate_curve.png)

After video onset, heart rate drops by 1.5–3 bpm. This is the **orienting response**: attention to a new stimulus, with vagal (parasympathetic) slowing of the heart.
The drop is larger for unpleasant videos (fear, disgust, anger). This fits the **defense cascade model** (Lang, Bradley & Cuthbert, 1997): in front of a threat that cannot be escaped — here, a seated participant watching a screen — the body freezes and observes, with **fear bradycardia**. Greater deceleration for unpleasant than for pleasant or neutral pictures was reported by Bradley, Codispoti, Cuthbert & Lang (2001); we find the same pattern with 10-second videos in 337 people.

### Video level: heart follows pleasantness, breathing follows activation

![video level](results/fig2_video_level.png)

Averaged per video (246 videos with ≥ 30 viewers):
- deeper heart-rate deceleration ↔ **more unpleasant** videos (Spearman ρ = +0.31, p < 0.001);
- smaller drop in breathing rate ↔ **more activating** videos (ρ = +0.32, p < 0.001), while breathing is not related to pleasantness (ρ = +0.03, n.s.).

Within each person the same directions are found, but the effects are tiny (median ρ ≈ 0.05; p < 0.001 across 337 participants). This explains check 1: **the information exists, but it is too weak to read in one person over 10 seconds; it only appears when averaging over many people.**

### Check 1. Is the effect big enough to read one person? No

![prediction](results/fig3_prediction_auc.png)

| Model | AUC [95% CI] |
|---|---|
| Heart (mean change) | 0.50 [0.50–0.51] |
| Heart (curve shape) | 0.50 [0.49–0.51] |
| Breathing | 0.52 [0.51–0.53] |
| Heart + breathing | 0.51 [0.51–0.52] |
| **Video only (no physiology)** | **0.73 [0.72–0.75]** |

Physiology is at chance level. The video-only reference shows that the ratings are **not** noise: people mostly agree on which videos are activating. The weak point is the signal, not the labels.

### Check 2. Is the heart effect just breathing? No

Breathing changes heart rate mechanically (respiratory sinus arrhythmia), so we controlled for it.
- Within each person, the link between unpleasantness and deceleration is **unchanged** after removing the effect of breathing (median ρ = 0.053, p < 0.001).
- At video level, breathing explains a large part of the deceleration (standardized β = 0.40 for breathing-rate change), but valence stays significant (β = 0.14, p = 0.03).

So the deceleration has **two additive sources**: breathing, and the emotional reaction itself.

## Limits

- 10-second windows are short for cardiac measures; heart-rate variability was not used for this reason.
- Ratings were taken after each video and once per video; they may not reflect the moment-to-moment state.
- The laboratory context (seated, passive viewing) favours freezing. In real life, when one can act, fear usually **accelerates** the heart.
- Skin conductance — usually the best marker of arousal — was deliberately not used, to stay with signals a simple wearable can record.
- Participant IDs may not be unique people across cohorts (dataset documentation); this could slightly inflate the number of independent participants.

## Take-home message

Heart rate and breathing carry real emotional information — the heart tracks unpleasantness (freezing), breathing tracks activation — **but the effect is far too small to read one person's emotion from one short event**. A simple cardio sensor measures trends across time and across groups, not an instantaneous emotional state.

## Why it matters for HABS

- **Panels, not individuals.** Content testing (HABS Insights) works on panels. At group level, a simple chest strap already ranks videos by unpleasantness (heart) and by activation (breathing).
- **Scaling.** It tells which questions cheap sensors can answer, and where EEG and multimodal recordings are needed: reading one person, in real time.
- **No over-promising.** Heart rate alone cannot give an individual emotional state over 10 seconds.
- **Dataset validation.** A classic psychophysiology effect (Bradley et al., 2001) is replicated in the HABS data: the recordings measure what they should.

## Reproduce

```bash
# On the HABS platform: Actions -> HABS -> Run workflow
#   process.py extracts trials.csv from /data, then analysis.py writes out/results/
# Locally, from trials.csv:
pip install -r requirements.txt
python analysis.py trials.csv results/
```

| File | Role |
|---|---|
| `process.py` | Extraction: heart rate and breathing per trial → `trials.csv`, then calls the analysis |
| `analysis.py` | Cleaning, statistics, prediction, figures → `results/` |
| `results/summary.json` | Every number in this README |

## Use of AI tools

The code was written with the help of an AI assistant (Claude). The research question, the physiological interpretation and all choices were reviewed and are owned by the author.

## References

- Lang, P. J., Bradley, M. M., & Cuthbert, B. N. (1997). Motivated attention: Affect, activation, and action. In *Attention and orienting*.
- Bradley, M. M., Codispoti, M., Cuthbert, B. N., & Lang, P. J. (2001). Emotion and motivation I: Defensive and appetitive reactions in picture processing. *Emotion*, 1(3), 276–298.
- Roelofs, K. (2017). Freeze for action: neurobiological mechanisms in animal and human freezing. *Phil. Trans. R. Soc. B*, 372.
- Makowski, D. et al. (2021). NeuroKit2: A Python toolbox for neurophysiological signal processing. *Behavior Research Methods*.
