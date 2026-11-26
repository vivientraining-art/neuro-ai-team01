# Effect of emotional valence on heart rate during 10-second videos

**Neuro-AI Hackathon 2026 · Team 01 (Multimodal AI) · Vivien Strudel**

## Deliverables

- Short paper: [`submission/Team01_short_paper.pdf`](submission/Team01_short_paper.pdf)
- Slides: [`submission/Team01_slides.pdf`](submission/Team01_slides.pdf)
- Code: `process.py` (extraction on HABS), `analysis.py` (statistics and figures); results in `results/`

## The question

After each 10-second video, participants rated two things:
- **valence**: how pleasant it felt (1 = very unpleasant, 9 = very pleasant);
- **arousal**: how activating it felt (1 = calm, 9 = very activated).

> **Does negative emotional valence slow the heart down?**
> Valence is how pleasant or unpleasant a video feels.
> We look at 10-second clips. Arousal has well-known bodily markers (skin conductance, pupil, breathing); valence has far fewer. So we start from arousal and ask which signal carries valence.

We focus on **heart rate** (ECG) and **breathing**, two signals a simple chest strap can record, and briefly compare them with skin conductance, pupil diameter and EEG.

**Short answer: yes, it does.**
- Unpleasant videos slow the heart **1.1 bpm more** than calm videos (95% CI 0.9–1.3, p < 0.001; 337 participants, 27,204 trials): small in bpm, but a drop twice as deep (−2.0 vs −1.0 bpm).
- The effect lies in the **content of the videos**: each point lost on a video's mean valence brings an extra drop of **0.089 bpm** (p = 0.0004). Intense, **activating** videos deepen the slowdown as well (p = 0.004).
- **Within a video**, a viewer who finds it harsher than others does **not** show a slower heart (p = 0.36).
- The effect starts **2 seconds** after onset and is unchanged when breathing is controlled.
- **Breathing** follows arousal. Among five signals, **the heart is the only one that clearly tracks valence**; breathing, skin conductance, pupil and EEG alpha track arousal.
- The effect is real across people, but **too small to read one person's feeling from one video**, even with all five signals combined.

## Data

- HABS multimodal dataset, `emotion-video` task, all available recordings, read on the HABS platform (`/data`).
- 355 participants, 1 to 3 sessions each; about 50 videos per session, drawn from **252 videos** in 12 balanced emotion categories; each video was seen by about 117 people.
- Main signals: **ECG** and **respiration belt** (1 kHz). Comparison signals: **skin conductance** (GSR, µS), **pupil diameter** (mm, both eyes), **posterior EEG** (O1, O2, POz, PO3, PO4, PO7, PO8).
- Ratings: valence and arousal given by the participant after each video (session metadata).
- After quality control: **27,204 trials, 337 participants, 559 sessions** (from 29,474 extracted trials; every exclusion is counted in `results/summary.json`). 18 of the 355 recorded participants had no usable session, mostly because the breathing belt or the ECG was unusable.

## Method

1. **Extraction** (`process.py`). For each trial: heart rate second by second from 3 s before to 10 s after onset. The ECG is high-pass filtered (0.5 Hz, Butterworth order 5) and notch-filtered at 50 Hz, R-peaks are detected with NeuroKit2, heart rate = 60 / RR interval, averaged in 1-s bins. A trial is kept if at least 95% of RR intervals lie in 300–2000 ms and heart rate stays in 40–180 bpm; breathing rate and amplitude, 5 s before vs during the video; skin conductance, pupil diameter and posterior EEG alpha power (8–12 Hz), 3 s before vs 1–10 s after onset.
2. **Quality control** (`analysis.py`). Trials removed if beat quality < 95%, heart rate outside 40–180 bpm, breathing rate outside 4–40 /min, missing rating, or session with < 20 trials. The share kept does not depend on valence (91–93% at every level). Comparison signals have their own rules (clamped GSR, eye-tracking validity, EEG broadband artefacts) and never remove heart-rate trials.
3. **Main measure**: heart-rate change = mean of seconds 1–10 after onset minus the 3 s before onset.
4. **Each participant is compared with himself**: outcomes are centred (or standardised) inside each participant.
5. **Content vs personal feeling.** Each rating is split into a **between-video** part (the video's mean rating across viewers) and a **within-video** part (this viewer's rating minus that mean). Mixed model with a random intercept for videos: `heart-rate change ~ valence(between) + valence(within) + arousal(between) + arousal(within)`.
6. **Other analyses**: contrasts between video categories, dose-response by valence level, time course second by second (Bonferroni over 13 seconds), breathing control, and the same model for every signal on standardised outcomes (multimodal map).
7. **Check — prediction**: guess one person's rating for one video (logistic regression, **tested on participants never seen in training**, 5-fold GroupKFold). Baselines: chance (AUC 0.5) and **video only** (how the same video was rated by the training participants).

## Results

### 1. Heart rate drops after every video, more when it is unpleasant

![heart rate curve](results/fig1_heart_rate_curve.png)

After every video, heart rate drops by 1.5–3 bpm. Unpleasant videos (fear, disgust, anger) slow the heart by **an extra 1.08 bpm compared with calm videos** (a drop twice as deep: −2.0 vs −1.0 bpm) (95% CI 0.86–1.29, p < 0.001) and 0.72 bpm more than pleasant activating videos (0.50–0.94, p < 0.001). In effect-size terms (unpleasant vs calm), Cohen's d was 0.20 for a single trial (small: about 1 bpm against a trial-to-trial spread of 5 bpm) but 0.54 for a participant's average over many videos (medium). The effect is small in one trial and clear once several trials are averaged.

### 2. The more unpleasant the video, the slower the heart

![dose response](results/fig4_valence_dose_response.png)

Heart-rate change vs each participant's own average: −0.35 bpm for ratings 1–2, −0.19 for 3–4, and +0.11 to +0.19 for 5 to 9. Breathing rate is almost flat across valence levels (right panel).

### 3. Content, not personal feeling

| Heart-rate change (bpm per rating point) | Between videos (the video's mean rating) | Within a video (this viewer vs others) |
|---|---|---|
| **Valence** | **+0.089**, p = 0.0004 | +0.016, p = 0.36 |
| **Arousal** | **−0.144**, p = 0.004 | +0.005, p = 0.72 |

Videos that are, on average, unpleasant **or** intense deepen the slowdown. Within the same video, however, a viewer who rates it differently from others shows no different heart response. The heart reacts to **what the video is**, not to each viewer's nuance of feeling. This explains why individual prediction fails (check 2).

| Mean heart-rate change (bpm) | Calm (arousal < 5) | Activating (arousal ≥ 5) |
|---|---|---|
| **Pleasant** (valence ≥ 5) | −1.27 | −1.51 |
| **Unpleasant** (valence < 5) | **−1.72** | **−2.06** |

A simpler model with one rating term and crossed random effects for participants and videos gives +0.055 bpm per valence point (p = 0.0002) and no arousal effect (p = 0.59): it mixes the between- and within-video parts, which hides the arousal effect. We therefore use the decomposition.

### 4. The timing: from 2 seconds after onset

![time course](results/fig5_valence_time_course.png)

Before the video, valence has no effect (as expected: the video is not known yet — a sanity check). The effect appears at **2 s**, is full at **3–4 s**, and stays until the end. Seconds 3 to 7 and 9 remain significant after Bonferroni correction (p < 0.004).

### 5. Breathing follows arousal

![video level](results/fig2_video_level.png)

Breathing rate decreases during videos on average (−0.45 breaths/min), and less so for activating videos: **+0.196 /min per point of the video's mean arousal** (p < 10⁻⁸); valence has a much smaller effect (+0.041, p = 0.01). At video level (246 videos with ≥ 30 viewers): heart-rate deceleration ↔ unpleasantness (ρ = 0.32) and arousal (ρ = −0.25); breathing ↔ arousal (ρ = 0.31), not valence (ρ = 0.03, n.s.).

### 6. Multimodal map: what each signal carries

![multimodal map](results/fig6_multimodal_map.png)

Same windows and same model for every signal, on outcomes standardised inside each participant (between-video effects, SD per rating point):

| Signal | Valence | Arousal |
|---|---|---|
| **Heart rate** | **+0.023, p < 0.001** | −0.032, p = 0.008 |
| Breathing rate | +0.013, p = 0.007 | **+0.062, p < 0.001** |
| Skin conductance | +0.002, n.s. | **+0.050, p < 0.001** (also within a video, p < 0.001) |
| Pupil diameter | −0.007, n.s. | +0.019, p = 0.016 |
| EEG alpha power | +0.008, n.s. | **−0.056, p < 0.001** |

The heart is the only signal that clearly carries **valence**. Breathing, skin conductance, pupil and EEG alpha carry **arousal**; skin conductance is the only one that also follows each viewer's own arousal within a video. EEG alpha falls further for activating videos, a classic sign of increased attention.

### Check 1. Is it just breathing? No

With breathing rate and amplitude change added to the model, the between-video effects stay: valence **+0.084** (p = 0.0005), arousal −0.133 (p = 0.006).

### Check 2. Can we read one person from one video? No

![prediction](results/fig3_prediction_auc.png)

| Guess for one person, one video | Valence AUC [95% CI] | Arousal AUC [95% CI] |
|---|---|---|
| Heart | 0.53 [0.53–0.54] | 0.50 [0.50–0.51] |
| Breathing | 0.52 [0.51–0.53] | 0.52 [0.51–0.52] |
| Heart + breathing | 0.53 [0.52–0.54] | 0.52 [0.51–0.52] |
| All five signals (trials with all signals) | 0.54 | 0.54 |
| **Video only (no physiology)** | **0.91 [0.90–0.92]** | **0.73 [0.72–0.75]** |

All signals stay close to chance; combining five signals barely helps. The video-only reference shows that the ratings are reliable. The limit is the signal: an effect of about 1 bpm is hidden in one person's normal beat-to-beat variation, and the heart follows the video's content rather than each viewer's own rating.

## Interpretation

After every video the heart slows: the classic orienting account of attentive intake (Graham & Clifton, 1966), although the exact link to the orienting reflex has been debated. The deceleration is deeper for unpleasant and for activating videos. This fits the **defense cascade** and **motivated attention** (Lang, Bradley & Cuthbert, 1997): content that is threatening or intense captures more attention; a seated viewer who cannot act stays in a freezing-like phase, an attentive immobility with parasympathetic dominance and net cardiac deceleration (Roelofs, 2017). Bradley et al. (2001) found the deepest deceleration for unpleasant, highly arousing pictures; we find the same pattern with 10-second videos. Film studies agree: surgery or accident clips slow the heart (Palomba et al., 2000; Hagenaars et al., 2014), whereas longer threat films can speed it up (Palomba et al., 2000). In our clips, fear (−2.1 bpm), disgust (−2.0) and anger (−1.9) give the deepest decelerations, neutral clips the smallest (−0.8). The drop in EEG alpha for activating videos points the same way: more attention.

**What heart rate alone cannot tell:** a slower heart can come from more vagal braking or from less sympathetic drive (for disgust, sympathetic withdrawal has been proposed; Kreibig, 2010). Skin conductance rose with arousal while the heart slowed, suggesting sympathetic co-activation for intense videos. Blood catecholamines are too slow for 10-s trials; future work should add the pre-ejection period (sympathetic) and respiratory sinus arrhythmia over longer windows (vagal). Fear is often associated with heart-rate increase in longer films and imagery (Kreibig, 2010); our short clips behave like the picture-viewing paradigm. Breathing is regulated in the brainstem but strongly modulated by emotional centres such as the amygdala (Homma & Masaoka, 2008); it follows arousal, as in film-clip studies (Gomez et al., 2005).

**Heart and breathing part ways:** with higher arousal the heart slows more while breathing slows less. Cardiac deceleration reflects vagal braking for attention, whereas respiration follows the response demands of the situation (Boiten et al., 1994): freezing is an attentive pause that prepares action (Roelofs, 2017).

**Why one person cannot be read:** in the taxonomy of Cacioppo & Tassinary (1990), reading a mental state from the body needs a one-to-one relation (a *marker*). Here the relation is many-to-many: unpleasant content, intense content, attention and breathing all slow the heart, and one emotion moves several signals. Cardiac deceleration is an *outcome*: it reliably follows unpleasant content in this context, but cannot reveal the emotion on its own. This explains the near-chance prediction, and why knowing the video (the context) predicts so well.

## Limits

- 10-second windows are short for cardiac measures; heart-rate variability was not used.
- One rating per video, given after the video; it may partly reflect the viewer's own bodily reaction, so causality is not proven.
- Laboratory context (seated, passive viewing) favours freezing.
- Pupil diameter also depends on the luminance of each video; the random effect for videos absorbs part of this, not all.
- Some recordings have no eye tracking or clamped skin conductance; comparison signals use fewer trials (18,078 for skin conductance).
- Participant IDs may not be unique people across cohorts (dataset documentation).

## Take-home message

**The heart slows down when a video feels unpleasant**, and intense videos deepen this slowdown: a freezing-like, attention-driven response that starts 2 s after onset and is shared by viewers. The heart is the only one of five signals that carries valence; the others carry arousal. These effects are clear across hundreds of people but far too small to read one person's feeling from one video.

## Why it matters for HABS

- **Panels, not individuals.** The heart responds to the content, in the same way across viewers: exactly what content testing on a panel needs. A simple chest strap already tells which content feels unpleasant (heart) and which is activating (breathing).
- **Complementary modalities.** Heart rate carries valence; skin conductance, breathing, pupil and EEG carry arousal.
- **No over-promising.** No signal, alone or combined, reads one person over 10 seconds.
- **Dataset validation.** A classic psychophysiology effect is replicated in the HABS data.

## Reproduce

```bash
# On the HABS platform: Actions -> HABS -> Run workflow
#   process.py extracts trials.csv from /data, then analysis.py writes out/results/
#   (if the extraction takes more than 30 min, run the analysis separately)
# Locally, from trials.csv:
pip install -r requirements.txt
python analysis.py trials.csv results/
```

| File | Role |
|---|---|
| `process.py` | Extraction: heart rate, breathing, skin conductance, pupil, EEG alpha per trial → `trials.csv` |
| `analysis.py` | Cleaning, statistics, models, figures → `results/` |
| `bdf_loader.py` | HABS loader (used for skin conductance, pupil and EEG) |
| `results/summary.json` | Every number in this README |

## Use of AI tools

An AI assistant (Claude) wrote the code and helped draft the text of the paper and the slides. The research question, the choice of signals, the physiological interpretation (freezing, brake vs accelerator, outcome vs marker) and the next steps (PEP and RSA) come from the author, a strength and conditioning coach and Master's student in sport sciences, together with feedback from the referent and the mentor.

## References

- Cacioppo, J. T., & Tassinary, L. G. (1990). Inferring psychological significance from physiological signals. *American Psychologist*, 45(1), 16–28.
- Boiten, F. A., Frijda, N. H., & Wientjes, C. J. E. (1994). Emotions and respiratory patterns: Review and critical analysis. *International Journal of Psychophysiology*, 17(2), 103–128.
- Bradley, M. M., Codispoti, M., Cuthbert, B. N., & Lang, P. J. (2001). Emotion and motivation I: Defensive and appetitive reactions in picture processing. *Emotion*, 1(3), 276–298.
- Gomez, P., Zimmermann, P., Guttormsen-Schär, S., & Danuser, B. (2005). Respiratory responses associated with affective processing of film stimuli. *Biological Psychology*, 68(3), 223–235.
- Graham, F. K., & Clifton, R. K. (1966). Heart-rate change as a component of the orienting response. *Psychological Bulletin*, 65(5), 305–320.
- Hagenaars, M. A., Roelofs, K., & Stins, J. F. (2014). Human freezing in response to affective films. *Anxiety, Stress, & Coping*, 27(1), 27–37.
- Homma, I., & Masaoka, Y. (2008). Breathing rhythms and emotions. *Experimental Physiology*, 93(9), 1011–1021.
- Kreibig, S. D. (2010). Autonomic nervous system activity in emotion: A review. *Biological Psychology*, 84(3), 394–421.
- Lang, P. J., Greenwald, M. K., Bradley, M. M., & Hamm, A. O. (1993). Looking at pictures: Affective, facial, visceral, and behavioral reactions. *Psychophysiology*, 30(3), 261–273.
- Lang, P. J., Bradley, M. M., & Cuthbert, B. N. (1997). Motivated attention: Affect, activation, and action. In *Attention and orienting* (pp. 97–135). Erlbaum.
- Makowski, D. et al. (2021). NeuroKit2: A Python toolbox for neurophysiological signal processing. *Behavior Research Methods*, 53, 1689–1696.
- Palomba, D., Sarlo, M., Angrilli, A., Mini, A., & Stegagno, L. (2000). Cardiac responses associated with affective processing of unpleasant film stimuli. *International Journal of Psychophysiology*, 36(1), 45–57.
- Roelofs, K. (2017). Freeze for action: neurobiological mechanisms in animal and human freezing. *Phil. Trans. R. Soc. B*, 372, 20160206.
