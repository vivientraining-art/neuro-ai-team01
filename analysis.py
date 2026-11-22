"""Team 01 - Vivien Strudel - analysis of trials.csv

Reproduces every number and figure of the report from trials.csv
(trials.csv is produced by process.py, one row per video trial).

Run locally:   python analysis.py trials.csv results/
Run on HABS:   process.py calls run() automatically after the extraction.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HR = [f"hr_{k:+d}" for k in range(-3, 10)]          # heart rate, 1 value per second, -3 s .. +10 s
SEED = 0


# ----------------------------------------------------------------- 1. cleaning
def clean(t: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove trials with bad signals. Every rule is counted and reported."""
    log = {"trials_extracted": len(t)}
    n = len(t)
    t = t.dropna(subset=["arousal_meta", "valence_meta"]); log["missing_rating"] = n - len(t); n = len(t)
    t = t[t.beat_quality >= 0.95]; log["bad_beat_detection"] = n - len(t); n = len(t)
    t = t[((t[HR] >= 40) & (t[HR] <= 180)).all(axis=1)]; log["heart_rate_outside_40_180"] = n - len(t); n = len(t)
    rr = ["rsp_rate_pre", "rsp_rate_video"]
    t = t[((t[rr] >= 4) & (t[rr] <= 40)).all(axis=1) & (t.rsp_amp_pre > 0) & (t.rsp_amp_video > 0)]
    log["breathing_outside_4_40"] = n - len(t); n = len(t)
    t = t.assign(session=t.participant_id + "_" + t.day.astype(str))
    g = t.groupby("session").arousal_meta
    t = t[(g.transform("size") >= 20) & (g.transform("std") > 0)]
    log["session_too_short_or_constant_ratings"] = n - len(t)
    log["trials_kept"] = len(t)
    log["share_kept_by_valence"] = {}  # filled in run(): exclusions must not depend on valence
    log["participants_kept"] = int(t.participant_id.nunique())
    log["sessions_kept"] = int(t.session.nunique())
    return t.copy(), log


# ----------------------------------------------------------------- 2. features
def add_features(t: pd.DataFrame) -> pd.DataFrame:
    base = t[["hr_-3", "hr_-2", "hr_-1"]].mean(axis=1)          # 3 s before the video
    curve = t[HR].sub(base, axis=0)                             # change vs baseline, bpm
    t["d_hr_mean"] = curve[[f"hr_{k:+d}" for k in range(0, 10)]].mean(axis=1)
    t["d_hr_min"] = curve[[f"hr_{k:+d}" for k in range(1, 7)]].min(axis=1)    # deepest deceleration
    t["d_hr_late"] = curve[[f"hr_{k:+d}" for k in range(6, 10)]].mean(axis=1)
    t["d_rsp_rate"] = t.rsp_rate_video - t.rsp_rate_pre
    t["r_rsp_amp"] = np.log(t.rsp_amp_video / t.rsp_amp_pre)
    # high vs low arousal, relative to each session's own median (people use the scale differently)
    t["d_hr_1_10"] = curve[[f"hr_{k:+d}" for k in range(1, 10)]].mean(axis=1)   # main heart-rate measure
    t["high_arousal"] = (t.arousal_meta > t.groupby("session").arousal_meta.transform("median")).astype(int)
    t["low_valence"] = (t.valence_meta < t.groupby("session").valence_meta.transform("median")).astype(int)
    for c in HR:
        t["c" + c] = curve[c]
    return t


def within_person_spearman(t, feature, rating):
    """Correlation computed inside each participant, then tested across participants."""
    r = t.groupby("participant_id").apply(
        lambda d: stats.spearmanr(d[feature], d[rating]).statistic if d[rating].std() > 0 else np.nan,
        include_groups=False).dropna()
    return {"median_rho": float(r.median()), "p_wilcoxon": float(stats.wilcoxon(r).pvalue), "n": int(len(r))}


# ----------------------------------------------------------------- 2b. main question: increase or decrease?
VIDEO_TYPES = {"calm": ["relaxation", "neutre"],
               "pleasant_activating": ["joie", "excitation"],
               "unpleasant": ["peur", "degout", "colere"]}


def contrasts(t: pd.DataFrame) -> dict:
    """Main question. Each participant is compared with himself: mean change for one type of video
    minus mean change for another type. Then the differences are averaged over participants."""
    t = t.assign(video_type=t.emotion_label_meta.map({e: k for k, v in VIDEO_TYPES.items() for e in v}))
    out = {}
    for metric, unit in [("d_hr_1_10", "bpm"), ("d_rsp_rate", "breaths/min")]:
        pp = t.groupby(["participant_id", "video_type"])[metric].mean().unstack()
        for a, b in [("unpleasant", "calm"), ("unpleasant", "pleasant_activating"), ("pleasant_activating", "calm")]:
            d = (pp[a] - pp[b]).dropna()
            ci = 1.96 * d.std() / np.sqrt(len(d))
            out[f"{metric}: {a} - {b}"] = {"difference": float(d.mean()), "ci95_low": float(d.mean() - ci),
                                           "ci95_high": float(d.mean() + ci), "unit": unit,
                                           "p_ttest": float(stats.ttest_1samp(d, 0).pvalue), "n": int(len(d))}
    return out


# ----------------------------------------------------------------- 2c. digging into valence
VALENCE_BINS = [0, 2.5, 4.5, 5.5, 7.5, 9]
VALENCE_LABELS = ["1-2", "3-4", "5", "6-7", "8-9"]


def valence_analysis(t: pd.DataFrame) -> dict:
    """How heart rate and breathing change with the valence rating (1 = unpleasant, 9 = pleasant)."""
    import statsmodels.formula.api as smf
    out = {}
    t = t.assign(vbin=pd.cut(t.valence_meta, VALENCE_BINS, labels=VALENCE_LABELS))
    # (a) dose-response: each participant centred on his own mean, then averaged per valence level
    dose = {}
    for f in ["d_hr_1_10", "d_rsp_rate"]:
        c = t[f] - t.groupby("participant_id")[f].transform("mean")
        pp = c.groupby([t.participant_id, t.vbin], observed=True).mean().unstack()
        dose[f] = {k: {"mean": float(pp[k].mean()), "ci95": float(1.96 * pp[k].std() / np.sqrt(pp[k].count()))}
                   for k in VALENCE_LABELS}
    out["dose_response_vs_own_mean"] = dose
    # (b) mixed models: one intercept per participant; effect of +1 point of valence and of arousal
    models = {"d_hr_1_10 ~ valence + arousal": "d_hr_1_10 ~ valence_meta + arousal_meta",
              "d_hr_1_10 ~ valence + arousal + breathing": "d_hr_1_10 ~ valence_meta + arousal_meta + d_rsp_rate + r_rsp_amp",
              "d_rsp_rate ~ valence + arousal": "d_rsp_rate ~ valence_meta + arousal_meta"}
    out["mixed_models"] = {}
    for name, formula in models.items():
        m = smf.mixedlm(formula, t, groups=t.participant_id).fit()
        out["mixed_models"][name] = {k: {"coef_per_point": float(m.params[k]), "p": float(m.pvalues[k])}
                                     for k in m.params.index if k not in ("Intercept", "Group Var")}
    # (b2) crossed random effects: participants AND videos. Tests whether the effect generalises
    # to other videos, not only to other people (the stimulus is a random sample too).
    import statsmodels.api as sm
    crossed = {"d_hr_1_10 ~ valence + arousal, crossed participant + video": "d_hr_1_10 ~ valence_meta + arousal_meta",
               "d_hr_1_10 ~ valence + arousal + breathing, crossed participant + video":
                   "d_hr_1_10 ~ valence_meta + arousal_meta + d_rsp_rate + r_rsp_amp",
               "d_rsp_rate ~ valence + arousal, crossed participant + video": "d_rsp_rate ~ valence_meta + arousal_meta"}
    for name, formula in crossed.items():
        m = sm.MixedLM.from_formula(formula, groups=np.ones(len(t)),
                                    vc_formula={"participant": "0 + C(participant_id)", "video": "0 + C(video)"},
                                    data=t).fit(method="lbfgs")
        out["mixed_models"][name] = {
            k: {"coef_per_point": float(m.params[k]), "p": float(m.pvalues[k])} for k in ["valence_meta", "arousal_meta"]}
    # (c) time course: second by second, slope of heart-rate change on valence inside each participant
    tc = []
    for k in range(-3, 10):
        col = f"chr_{k:+d}"
        sl = t.groupby("participant_id").apply(
            lambda g: np.polyfit(g.valence_meta, g[col], 1)[0] if g.valence_meta.std() > 0 else np.nan,
            include_groups=False).dropna()
        tc.append({"second": k, "slope_bpm_per_point": float(sl.mean()),
                   "ci95": float(1.96 * sl.std() / np.sqrt(len(sl))), "p": float(stats.ttest_1samp(sl, 0).pvalue)})
    out["time_course"] = tc
    # (d) valence x arousal: is it valence or intensity?
    q = t.assign(V=np.where(t.valence_meta < 5, "unpleasant", "pleasant"),
                 A=np.where(t.arousal_meta >= 5, "high_arousal", "low_arousal"))
    pp = q.groupby(["participant_id", "V", "A"]).d_hr_1_10.mean().unstack([1, 2])
    out["valence_x_arousal_bpm"] = {f"{v}/{a}": {"mean": float(pp[(v, a)].mean()),
                                                 "ci95": float(1.96 * pp[(v, a)].std() / np.sqrt(pp[(v, a)].count())),
                                                 "n": int(pp[(v, a)].count())} for v, a in pp.columns}
    return out


# ----------------------------------------------------------------- 3. prediction
def zscore_within(t, cols):
    return t.groupby("participant_id")[cols].transform(lambda s: (s - s.mean()) / (s.std() + 1e-9))


def predict(t: pd.DataFrame, target: str = "high_arousal") -> pd.DataFrame:
    """High vs low arousal (or low vs high valence), always tested on participants never seen in training (GroupKFold)."""
    feature_sets = {
        "heart (mean)": ["d_hr_mean"],
        "heart (curve shape)": ["d_hr_mean", "d_hr_min", "d_hr_late"],
        "breathing": ["d_rsp_rate", "r_rsp_amp"],
        "heart + breathing": ["d_hr_mean", "d_hr_min", "d_hr_late", "d_rsp_rate", "r_rsp_amp"],
    }
    y, groups = t[target].to_numpy(), t.participant_id.to_numpy()
    folds = list(GroupKFold(n_splits=5).split(t, y, groups))
    preds = {}
    for name, cols in feature_sets.items():
        X = zscore_within(t, cols).to_numpy()
        p = np.zeros(len(t))
        for tr, te in folds:
            model = make_pipeline(StandardScaler(), LogisticRegression()).fit(X[tr], y[tr])
            p[te] = model.predict_proba(X[te])[:, 1]
        preds[name] = p
    # reference without physiology: how activating was this video for the training participants?
    p = np.zeros(len(t))
    for tr, te in folds:
        video_mean = t.iloc[tr].groupby("video")[target].mean()
        p[te] = t.iloc[te].video.map(video_mean).fillna(y[tr].mean()).to_numpy()
    preds["video only (no physiology)"] = p

    rng = np.random.default_rng(SEED)
    parts = np.unique(groups)
    index = {q: np.where(groups == q)[0] for q in parts}
    rows = []
    for name, p in preds.items():
        boots = []
        for _ in range(300):                                    # bootstrap over participants
            idx = np.concatenate([index[q] for q in rng.choice(parts, len(parts))])
            boots.append(roc_auc_score(y[idx], p[idx]))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({"model": name, "auc": roc_auc_score(y, p), "ci_low": lo, "ci_high": hi})
    per = t.assign(p=preds["heart + breathing"]).groupby("participant_id").apply(
        lambda d: roc_auc_score(d[target], d.p) if d[target].nunique() == 2 else np.nan,
        include_groups=False).dropna()
    return pd.DataFrame(rows), per


# ----------------------------------------------------------------- 4. video level + breathing control
def video_level(t: pd.DataFrame) -> pd.DataFrame:
    v = t.groupby("video").agg(d_hr_min=("d_hr_min", "mean"), d_rsp_rate=("d_rsp_rate", "mean"),
                               r_rsp_amp=("r_rsp_amp", "mean"), valence=("valence_meta", "mean"),
                               arousal=("arousal_meta", "mean"), n=("video", "size"))
    return v[v.n >= 30]


def ols(y, X):
    """Ordinary least squares with standardized variables; returns betas and p-values."""
    z = lambda s: (s - s.mean()) / s.std()
    Xz = np.column_stack([np.ones(len(X))] + [z(X[c]) for c in X])
    yz = z(y).to_numpy()
    beta, *_ = np.linalg.lstsq(Xz, yz, rcond=None)
    resid = yz - Xz @ beta
    dof = len(yz) - Xz.shape[1]
    se = np.sqrt(np.diag(resid @ resid / dof * np.linalg.inv(Xz.T @ Xz)))
    p = 2 * stats.t.sf(np.abs(beta / se), dof)
    return {c: {"beta": float(b), "p": float(pp)} for c, b, pp in zip(X.columns, beta[1:], p[1:])}


def breathing_control(t, v):
    def resid(d, y, xs):
        X = np.c_[np.ones(len(d)), d[xs].to_numpy()]
        b = np.linalg.lstsq(X, d[y].to_numpy(), rcond=None)[0]
        return d[y] - X @ b
    r = []
    for _, d in t.groupby("participant_id"):
        if d.valence_meta.std() > 0:
            r.append(stats.spearmanr(resid(d, "d_hr_min", ["d_rsp_rate", "r_rsp_amp"]), d.valence_meta).statistic)
    r = np.array(r)
    return {
        "within_person_decel_vs_valence_controlling_breathing":
            {"median_rho": float(np.median(r)), "p_wilcoxon": float(stats.wilcoxon(r).pvalue), "n": int(len(r))},
        "video_level_decel_regression":
            ols(v.d_hr_min, v[["valence", "arousal", "d_rsp_rate", "r_rsp_amp"]]),
    }


# ----------------------------------------------------------------- 5. figures
SURF, T1, T2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]


def style():
    plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRID,
                         "axes.labelcolor": T2, "xtick.color": T2, "ytick.color": T2,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 11,
                         "axes.titlesize": 13, "axes.titlecolor": T1, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": .6})


def figures(t, v, auc, out):
    style()
    # Figure 1: heart-rate curve by type of video
    groups = {"Calm (relaxation, neutral)": ["relaxation", "neutre"],
              "Pleasant & activating (joy, excitement)": ["joie", "excitation"],
              "Unpleasant (fear, disgust, anger)": ["peur", "degout", "colere"]}
    cols = ["c" + c for c in HR]
    x = np.arange(-3, 10) + 0.5
    fig, ax = plt.subplots(figsize=(9, 5))
    for (lab, em), c in zip(groups.items(), COLORS):
        pm = t[t.emotion_label_meta.isin(em)].groupby("participant_id")[cols].mean()
        m, se = pm.mean(), pm.std() / np.sqrt(len(pm))
        ax.plot(x, m, color=c, lw=2, marker="o", ms=5, label=lab)
        ax.fill_between(x, m - 1.96 * se, m + 1.96 * se, color=c, alpha=.15, lw=0)
        ax.annotate(lab.split(" (")[0], (x[-1], m.iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=T1, fontsize=10)
    ax.axvline(0, color=T2, ls="--", lw=1)
    ax.text(0.15, 1.25, "video starts", color=T2, fontsize=9)
    ax.set_xlim(-3, 13.5)
    ax.set_xlabel("Time from video onset (s)")
    ax.set_ylabel("Heart rate vs before the video (bpm)")
    ax.set_title("Heart rate slows down after every video, more when it is unpleasant", loc="left")
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    fig.text(0.01, 0.01, f"{t.participant_id.nunique()} participants - mean of individual curves - band = 95% CI",
             color=T2, fontsize=8)
    plt.tight_layout(rect=(0, 0.03, 1, 1)); plt.savefig(out / "fig1_heart_rate_curve.png", dpi=130); plt.close()

    # Figure 2: video level
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, (f, lab, yl, tit, xl) in zip(axs, [
            ("d_hr_min", "valence", "Deepest heart-rate deceleration (bpm)", "Heart <-> pleasantness",
             "Mean valence (1 = unpleasant, 9 = pleasant)"),
            ("d_rsp_rate", "arousal", "Change in breathing rate (breaths/min)", "Breathing <-> activation",
             "Mean arousal (1 = calm, 9 = very activated)")]):
        ax.scatter(v[lab], v[f], s=22, color=COLORS[0], alpha=.7, edgecolor=SURF, linewidth=1)
        b = np.polyfit(v[lab], v[f], 1)
        xx = np.linspace(v[lab].min(), v[lab].max(), 10)
        ax.plot(xx, np.polyval(b, xx), color=T1, lw=1.5)
        r = stats.spearmanr(v[lab], v[f])
        ax.set_xlabel(xl); ax.set_ylabel(yl)
        ax.set_title(f"{tit}   (rho = {r.statistic:+.2f}, p = {r.pvalue:.1g})", loc="left", fontsize=12)
    fig.text(0.01, 0.01, f"One dot = one video ({len(v)} videos), averaged over ~100 participants each",
             color=T2, fontsize=8)
    plt.tight_layout(rect=(0, 0.04, 1, 1)); plt.savefig(out / "fig2_video_level.png", dpi=130); plt.close()

    # Figure 3: prediction, valence and arousal side by side
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.3), sharey=True)
    for ax, (key, title) in zip(axs, [("valence", "Low vs high VALENCE"), ("arousal", "High vs low AROUSAL")]):
        a = auc[key].iloc[::-1].reset_index(drop=True)
        y = np.arange(len(a))
        ax.set_axisbelow(True)
        ax.barh(y, a.auc - 0.5, left=0.5, height=.55, color=[T2 if "video" in m else COLORS[0] for m in a.model])
        ax.errorbar(a.auc, y, xerr=[a.auc - a.ci_low, a.ci_high - a.auc], fmt="none", ecolor=T1, lw=1, capsize=3)
        for yi, val, hi in zip(y, a.auc, a.ci_high):
            ax.text(min(hi + 0.006, 0.93), yi, f"{val:.2f}", va="center", color=T1, fontsize=10)
        ax.set_yticks(y, [m[0].upper() + m[1:] for m in a.model]); ax.set_ylim(-0.9, len(a) - 0.5)
        ax.axvline(0.5, color=T1, lw=1); ax.text(0.502, -0.75, "chance", color=T2, fontsize=9)
        ax.set_xlim(0.48, 0.97); ax.grid(axis="y", visible=False)
        ax.set_xlabel("AUC, participants never seen in training (0.5 = chance)")
        ax.set_title(title, loc="left", fontsize=12)
    fig.suptitle("Guessing one person's rating for one video", x=0.01, ha="left", fontsize=13, color=T1)
    plt.tight_layout(); plt.savefig(out / "fig3_prediction_auc.png", dpi=130); plt.close()


def valence_figures(va, out):
    style()
    # Figure 4: dose-response
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    x = np.arange(len(VALENCE_LABELS))
    for ax, (f, yl, tit) in zip(axs, [("d_hr_1_10", "Heart-rate change vs own average (bpm)",
                                       "Heart: the more unpleasant, the more it slows"),
                                      ("d_rsp_rate", "Breathing-rate change vs own average (/min)",
                                       "Breathing: almost flat with valence")]):
        d = va["dose_response_vs_own_mean"][f]
        m = np.array([d[k]["mean"] for k in VALENCE_LABELS]); ci = np.array([d[k]["ci95"] for k in VALENCE_LABELS])
        ax.axhline(0, color=T2, lw=.8)
        ax.errorbar(x, m, yerr=ci, color=COLORS[0], lw=2, marker="o", ms=7, capsize=4)
        ax.set_xticks(x, VALENCE_LABELS)
        ax.set_xlabel("Valence rating (1 = very unpleasant, 9 = very pleasant)")
        ax.set_ylabel(yl); ax.set_title(tit, loc="left", fontsize=12)
    lo = min(axs[0].get_ylim()[0], axs[1].get_ylim()[0]); hi = max(axs[0].get_ylim()[1], axs[1].get_ylim()[1])
    for ax in axs:
        ax.set_ylim(lo, hi)
    fig.text(0.01, 0.01, "Each participant compared with his own average - mean over participants - bars = 95% CI",
             color=T2, fontsize=8)
    plt.tight_layout(rect=(0, 0.04, 1, 1)); plt.savefig(out / "fig4_valence_dose_response.png", dpi=130); plt.close()

    # Figure 5: time course of the valence effect
    tc = pd.DataFrame(va["time_course"])
    fig, ax = plt.subplots(figsize=(9, 4.4))
    xs = tc.second + 0.5
    ax.axhline(0, color=T2, lw=.8); ax.axvline(0, color=T2, ls="--", lw=1)
    ax.fill_between(xs, tc.slope_bpm_per_point - tc.ci95, tc.slope_bpm_per_point + tc.ci95, color=COLORS[0],
                    alpha=.15, lw=0)
    ax.plot(xs, tc.slope_bpm_per_point, color=COLORS[0], lw=2, marker="o", ms=5)
    ax.text(0.15, ax.get_ylim()[1] * 0.92, "video starts", color=T2, fontsize=9)
    ax.set_xlabel("Time from video onset (s)")
    ax.set_ylabel("Heart rate per +1 point of valence (bpm)")
    ax.set_title("When does valence reach the heart? From about 2 s after onset", loc="left")
    fig.text(0.01, 0.01, "Slope of heart-rate change on valence, inside each participant, averaged - band = 95% CI. "
             "Above 0 = slower heart for more unpleasant videos.", color=T2, fontsize=8)
    plt.tight_layout(rect=(0, 0.04, 1, 1)); plt.savefig(out / "fig5_valence_time_course.png", dpi=130); plt.close()


# ----------------------------------------------------------------- main
def run(trials_csv: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(trials_csv)
    t, log = clean(raw.copy())
    kept = raw.index.isin(t.index)
    vb = pd.cut(raw.valence_meta, VALENCE_BINS, labels=VALENCE_LABELS)
    log["share_kept_by_valence"] = {str(k): float(v) for k, v in pd.Series(kept).groupby(vb, observed=True).mean().items()}
    t = add_features(t)

    summary = {"cleaning": log}
    summary["main_question_contrasts"] = contrasts(t)
    summary["mean_curve_bpm"] = t.groupby("high_arousal")[["c" + c for c in HR]].mean().round(3).to_dict("index")
    summary["within_person"] = {f"{f}_vs_{r}": within_person_spearman(t, f, r)
                                for f in ["d_hr_mean", "d_hr_min", "d_hr_late", "d_rsp_rate", "r_rsp_amp"]
                                for r in ["valence_meta", "arousal_meta"]}
    summary["by_emotion"] = (t.groupby("emotion_label_meta")
                             .agg(d_hr_min=("d_hr_min", "mean"), valence=("valence_meta", "mean"),
                                  arousal=("arousal_meta", "mean"), n=("d_hr_min", "size"))
                             .round(3).to_dict("index"))
    summary["valence"] = valence_analysis(t)
    auc, summary["prediction"], summary["per_participant_auc"] = {}, {}, {}
    for key, target in [("valence", "low_valence"), ("arousal", "high_arousal")]:
        auc[key], per = predict(t, target)
        auc[key].to_csv(out / f"prediction_auc_{key}.csv", index=False)
        per.rename("auc").to_csv(out / f"prediction_auc_per_participant_{key}.csv")
        summary["prediction"][key] = auc[key].round(4).to_dict("records")
        summary["per_participant_auc"][key] = {"median": float(per.median()), "q25": float(per.quantile(.25)),
                                               "q75": float(per.quantile(.75))}
    v = video_level(t)
    v.to_csv(out / "video_level.csv")
    summary["video_level_spearman"] = {
        f"{f}_vs_{r}": {"rho": float(stats.spearmanr(v[f], v[r]).statistic),
                        "p": float(stats.spearmanr(v[f], v[r]).pvalue)}
        for f in ["d_hr_min", "d_rsp_rate"] for r in ["valence", "arousal"]}
    summary["breathing_control"] = breathing_control(t, v)
    figures(t, v, auc, out)
    valence_figures(summary["valence"], out)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ["cleaning", "prediction"]}, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2] if len(sys.argv) > 2 else "results"))
