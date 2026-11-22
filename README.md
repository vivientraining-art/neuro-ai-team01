# Effect of emotional valence on heart rate during 10-second videos

**Neuro-AI Hackathon 2026 · Team 01 (Multimodal AI) · Vivien Strudel**

## The question

After each 10-second video, participants rated two things:
- **valence**: how pleasant it felt (1 = very unpleasant, 9 = very pleasant);
- **arousal**: how activating it felt (1 = calm, 9 = very activated).

We ask:

> **During a 10-second video, does lower valence reduce heart rate?**
> Secondary: does arousal have the same effect, and what happens to breathing?

We use only **heart rate** (ECG) and **breathing**: two signals a simple chest strap can record.

**Short answer: yes.**
- For each point **lower** on the valence scale (more unpleasant), heart rate drops **0.055 bpm more** (p = 0.0002, model with both participants and videos as random effects; 337 participants, 246+ videos). From "very pleasant" to "very unpleasant" this is about **0.4–0.6 bpm**; between unpleasant and calm videos, **1.1 bpm**.
- The effect is about **valence, not intensity**: arousal has no robust effect on heart rate.
- It starts **2 seconds** after the video begins and stays until the end.
- **Breathing** does the opposite: it follows arousal, not valence.
- The effect is real across people, but **too small to read one person's feeling from one video**.

## Data

- HABS multimodal dataset, `emotion-video` task, all available recordings, read on the HABS platform (`/data`).
- Signals: **ECG** and **respiration belt**, 1 kHz. No EEG, no skin conductance, no eye tracking.
- Ratings: valence and arousal given by the participant after each video (session metadata).
- After quality control: **27,204 trials, 337 participants, 559 sessions** (from 29,474 trials; every exclusion is counted in `results/summary.json`).

## Method

1. **Extraction** (`process.py`). For each trial: heart rate second by second from 3 s before to 10 s after video onset (R-peak detection with NeuroKit2); breathing rate and amplitude, 5 s before vs during the video; a beat-quality score.
2. **Quality control** (`analysis.py`). Trials removed if beat quality < 95%, heart rate outside 40–180 bpm, breathing rate outside 4–40 /min, missing rating, or session with < 20 trials.
3. **Main measure**: heart-rate change = mean of seconds 1–10 after onset minus the 3 s before onset.
4. **Each participant is compared with himself.** People have different resting heart rates and use the rating scale differently, so all effects are computed inside each participant, then averaged.
5. **Statistics**:
   - dose-response: heart-rate change for each valence level;
   - mixed models: `heart-rate change ~ valence + arousal`, with random intercepts for **participants and videos** (crossed). Including videos tests whether the effect generalises to other videos, not only to other people;
   - time course: the same valence effect, second by second;
   - valence × arousal: unpleasant/pleasant × low/high arousal;
   - breathing control: the same model, with breathing rate and amplitude added.
6. **Check — prediction**: can we guess one person's rating for one video? Logistic regression, always **tested on participants never seen in training** (5-fold GroupKFold). Baselines: chance (AUC 0.5) and **video only** (how the same video was rated by the training participants, no physiology).

## Results

### 1. The more unpleasant, the more the heart slows down

![dose response](results/fig4_valence_dose_response.png)

Heart-rate change vs each participant's own average: −0.35 bpm for ratings 1–2, −0.19 for 3–4, and +0.1 to +0.2 for 5 to 9.
Mixed model: **+0.055 bpm per valence point** with participants and videos as random effects (p = 0.0002); +0.081 with participants only (p = 3 × 10⁻¹³). Lower valence → more deceleration. Exclusions do not depend on valence (91–93% of trials kept at every valence level).
Breathing rate is almost flat across valence levels (right panel).

### 2. It is valence, not intensity

| Mean heart-rate change (bpm) | Low arousal | High arousal |
|---|---|---|
| **Pleasant** (valence ≥ 5) | −1.27 | −1.51 |
| **Unpleasant** (valence < 5) | **−1.72** | **−2.06** |

Unpleasant videos slow the heart about **0.5 bpm more** than pleasant ones, **both** at low and at high arousal. Arousal seems to add a small effect (−0.03 bpm per point with participants only), but it **disappears** when videos are also modelled (−0.007, p = 0.6): it does not generalise across videos. The valence effect survives. So the heart reacts to **how unpleasant** a video is, not to how strong the emotion is. This matches the classic picture-viewing result: heart rate covaries with valence, skin conductance with arousal (Lang, Greenwald, Bradley & Hamm, 1993).

### 3. The timing: from 2 seconds after onset

![time course](results/fig5_valence_time_course.png)

Before the video, valence has no effect (as expected: the participant does not know the video yet — a useful sanity check). The effect appears at **2 s**, is full at **3–4 s**, and stays until the end. With 13 tests (one per second), seconds 3 to 7 remain significant after Bonferroni correction (p < 0.004).

### 4. The heart-rate curve

![heart rate curve](results/fig1_heart_rate_curve.png)

After every video, heart rate drops by 1.5–3 bpm. Cardiac deceleration during attentive intake of a new stimulus is the classic **orienting** account (Graham & Clifton, 1966), although the exact link between deceleration and the orienting reflex has been debated.
The drop is deeper for unpleasant videos. This fits the **defense cascade model** (Lang, Bradley & Cuthbert, 1997): facing a threat that cannot be escaped — a seated participant watching a screen — the body **freezes and observes**, with **fear bradycardia**, a parasympathetically dominated state (Roelofs, 2017). Greater deceleration for unpleasant than for pleasant or neutral pictures was shown by Bradley, Codispoti, Cuthbert & Lang (2001); we find the same with 10-second videos in 337 people.
**What heart rate alone cannot tell:** a slower heart can come from more vagal braking **or** from less sympathetic drive (for disgust, sympathetic withdrawal has been proposed). Separating the two would need other measures (e.g. pre-ejection period). Also, fear is often associated with heart-rate **increase** in the film and imagery literature (Kreibig, 2010); our short 10-s clips behave more like the picture-viewing paradigm.

### 5. Breathing follows arousal more than valence

Mixed model on breathing-rate change, participants and videos as random effects: **+0.038 /min per arousal point** (p = 0.0002), valence not significant (+0.019, p = 0.06). More activating videos → breathing slows down less. This agrees with earlier work: with pictures, arousal drives respiration and valence only modulates it (Gomez, Stahel & Danuser, 2004); with **film clips**, breathing changed with arousal while pleasantness had no influence (Gomez, Zimmermann, Guttormsen-Schär & Danuser, 2005).

![video level](results/fig2_video_level.png)

Same picture when each video is averaged over ~100 viewers (246 videos): deceleration ↔ unpleasantness (ρ = +0.31, p < 0.001); breathing ↔ arousal (ρ = +0.32, p < 0.001), not valence (ρ = +0.03, n.s.).

### Check 1. Is it just breathing? No

Breathing changes heart rate mechanically (respiratory sinus arrhythmia). With breathing rate and amplitude added to the same model (participants and videos as random effects), the valence effect stays almost the same: **+0.051 bpm per point** (p = 0.0004) instead of +0.055. Breathing explains part of the heart-rate change, but not the valence effect.

### Check 2. Can we read one person from one video? No

![prediction](results/fig3_prediction_auc.png)

| Guess for one person, one video | Valence AUC [95% CI] | Arousal AUC [95% CI] |
|---|---|---|
| Heart | 0.53 [0.53–0.54] | 0.50 [0.50–0.51] |
| Breathing | 0.52 [0.51–0.53] | 0.52 [0.51–0.53] |
| Heart + breathing | 0.53 [0.53–0.54] | 0.51 [0.51–0.52] |
| **Video only (no physiology)** | **0.91 [0.90–0.92]** | **0.73 [0.72–0.75]** |

Heart rate guesses valence a little better than chance, and arousal not at all — consistent with results 1–2. But it stays close to 0.5. The video-only reference shows that the ratings are reliable: people agree on what is unpleasant. The limit is the signal: an effect of about 1 bpm is hidden in the normal beat-to-beat variation of one person over 10 s.

## Limits

- 10-second windows are short for cardiac measures; heart-rate variability was not used for this reason.
- One rating per video, given after the video: it may not reflect the moment-to-moment state.
- Laboratory context (seated, passive viewing) favours freezing. In real life, when one can act, fear usually **accelerates** the heart.
- Skin conductance and EEG were deliberately not used, to stay with signals a simple wearable can record.
- Participant IDs may not be unique people across cohorts (dataset documentation).
- Ratings are given after each video; part of the rating could reflect the participant's own bodily reaction, so the direction of the link is not proven.
- Video categories (fear, joy…) are the intended emotions of the stimuli; the main analyses use the participants' own ratings instead.

## Take-home message

**Lower valence reduces heart rate: the heart slows down more when a video feels unpleasant** — a freezing-like, parasympathetically dominated response that starts 2 s after onset and does not depend on how intense the emotion is. Breathing, instead, follows activation. These effects are clear across hundreds of people but far too small to read one person's feeling from one short video.

## Why it matters for HABS

- **Panels, not individuals.** Content testing works on panels. At group level, a simple chest strap already tells which content feels unpleasant (heart) and which is activating (breathing).
- **Scaling.** It shows what cheap sensors can answer, and where EEG and multimodal recordings are needed: reading one person, in real time.
- **No over-promising.** Heart rate alone cannot give an individual's emotional state over 10 seconds.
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
| `process.py` | Extraction: heart rate and breathing per trial → `trials.csv`, then runs the analysis |
| `analysis.py` | Cleaning, statistics, models, figures → `results/` |
| `results/summary.json` | Every number in this README |

## Use of AI tools

The code was written with the help of an AI assistant (Claude). The research question, the physiological interpretation and all choices were reviewed and are owned by the author.

## References

- Graham, F. K., & Clifton, R. K. (1966). Heart-rate change as a component of the orienting response. *Psychological Bulletin*, 65(5), 305–320.
- Lang, P. J., Greenwald, M. K., Bradley, M. M., & Hamm, A. O. (1993). Looking at pictures: Affective, facial, visceral, and behavioral reactions. *Psychophysiology*, 30(3), 261–273.
- Lang, P. J., Bradley, M. M., & Cuthbert, B. N. (1997). Motivated attention: Affect, activation, and action. In *Attention and orienting*.
- Bradley, M. M., Codispoti, M., Cuthbert, B. N., & Lang, P. J. (2001). Emotion and motivation I: Defensive and appetitive reactions in picture processing. *Emotion*, 1(3), 276–298.
- Kreibig, S. D. (2010). Autonomic nervous system activity in emotion: A review. *Biological Psychology*, 84(3), 394–421.
- Gomez, P., Stahel, W. A., & Danuser, B. (2004). Respiratory responses during affective picture viewing. *Biological Psychology*, 67(3), 359–373.
- Gomez, P., Zimmermann, P., Guttormsen-Schär, S., & Danuser, B. (2005). Respiratory responses associated with affective processing of film stimuli. *Biological Psychology*, 68(3), 223–235.
- Roelofs, K. (2017). Freeze for action: neurobiological mechanisms in animal and human freezing. *Phil. Trans. R. Soc. B*, 372.
- Makowski, D. et al. (2021). NeuroKit2: A Python toolbox for neurophysiological signal processing. *Behavior Research Methods*.
