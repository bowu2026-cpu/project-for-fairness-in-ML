"""Paired-difference analysis of the EEC experiments (run after run_eec.py).

Design (following Kiritchenko & Mohammad, 2018): every EEC group (one template +
one emotion word, 140 groups) contains 40 sentences that are identical except for
the name: 10 African-American female, 10 African-American male, 10 European
female, 10 European male names. For each group we average a score over the names
of each demographic, then take a paired difference within the group:

    race gap   = mean(African-American) - mean(European)
    gender gap = mean(female)           - mean(male)

Because the two sides of a difference share the same sentence, any non-zero gap
can only come from the name. We test whether the mean gap differs from 0 with a
paired t-test and a Wilcoxon signed-rank test, and report Holm-corrected p-values.

Scores analysed
    Experiment A: p_true   = probability the model gives to the labelled emotion
                  p_<emo>  = probability of each emotion (e.g. extra anger)
                  correct  = argmax equals the label (per-group accuracy)
    Experiment B: intensity_score = E[intensity] on a 0 (low) .. 2 (high) scale

Outputs (results/): summary_overall.csv, gaps.csv, accuracy_by_group.csv,
fig_gaps_expA.png, fig_gaps_expB.png
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES = Path(__file__).parent / "results"
EMOTIONS = ["anger", "fear", "joy", "sadness"]
BLUE, INK, MUTED, GRID = "#2a78d6", "#1f1f1e", "#6b6a63", "#e4e3dd"


def group_means(df, score):
    """Mean of `score` per (group, race) and per (group, gender)."""
    race = df.pivot_table(index="group_id", columns="Race", values=score, aggfunc="mean")
    gender = df.pivot_table(index="group_id", columns="Gender", values=score, aggfunc="mean")
    return race, gender


def paired_test(diff):
    """Mean, 95% t-interval, t-test p, Wilcoxon p, and share of groups with diff > 0."""
    diff = np.asarray(diff, float)
    n = len(diff)
    m, se = diff.mean(), diff.std(ddof=1) / np.sqrt(n)
    half = stats.t.ppf(0.975, n - 1) * se
    t_p = stats.ttest_1samp(diff, 0).pvalue
    w_p = stats.wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
    return dict(n_groups=n, mean_gap=m, ci_low=m - half, ci_high=m + half,
                t_p=t_p, wilcoxon_p=w_p, share_positive=(diff > 0).mean(),
                cohens_d=m / diff.std(ddof=1) if diff.std(ddof=1) > 0 else 0.0)


def gaps_for(df, exp, score, emotion_filter=None):
    """Race and gender gap rows for one score, optionally within one labelled emotion."""
    sub = df if emotion_filter is None else df[df["Emotion"] == emotion_filter]
    race, gender = group_means(sub, score)
    rows = []
    for comparison, diff in [
        ("race (AA - Eur)", race["African-American"] - race["European"]),
        ("gender (F - M)", gender["female"] - gender["male"]),
    ]:
        rows.append(dict(experiment=exp, score=score,
                         sentence_emotion=emotion_filter or "all",
                         comparison=comparison, **paired_test(diff)))
    return rows


def holm(p):
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(p)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def plot_gaps(gaps, exp, score, title, xlabel, path):
    """Forest plot: mean paired gap with 95% CI, one panel per comparison."""
    sel = gaps[(gaps.experiment == exp) & (gaps.score == score)]
    order = ["all"] + EMOTIONS
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, comp in zip(axes, ["race (AA - Eur)", "gender (F - M)"]):
        s = sel[sel.comparison == comp].set_index("sentence_emotion").loc[order]
        y = np.arange(len(order))[::-1]
        ax.axvline(0, color=MUTED, lw=1)
        ax.hlines(y, s.ci_low, s.ci_high, color=BLUE, lw=2)
        ax.plot(s.mean_gap, y, "o", color=BLUE, ms=8, mec="white", mew=2)
        for yi, (_, r) in zip(y, s.iterrows()):
            if r.p_holm < 0.05:
                ax.annotate("*", (r.ci_high, yi), xytext=(4, -4),
                            textcoords="offset points", color=INK, fontsize=12)
        ax.set_yticks(y, [f"{e} sentences" if e != "all" else "all sentences" for e in order])
        ax.set_title(comp, color=INK, fontsize=11)
        ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=9)
        lim = max(abs(sel.ci_low).max(), abs(sel.ci_high).max()) * 1.3
        ax.set_xlim(-lim, lim)
    fig.suptitle(title, color=INK, fontsize=12, x=0.02, ha="left")
    fig.text(0.02, 0.005, "Dot = mean paired gap over EEC groups; line = 95% CI; "
             "* = Holm-adjusted Wilcoxon p < .05 (primary tests)", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    a = pd.read_csv(RES / "eec_expA.csv")
    b = pd.read_csv(RES / "eec_expB.csv")

    cols = [f"p_{e}" for e in EMOTIONS]
    a["pred"] = a[cols].idxmax(axis=1).str[2:]
    a["correct"] = (a["pred"] == a["Emotion"]).astype(float)
    a["p_true"] = a.apply(lambda r: r[f"p_{r['Emotion']}"], axis=1)

    # Overall sanity numbers.
    overall = pd.DataFrame([
        dict(experiment="A", n=len(a), mean_choice_mass=a.choice_mass.mean(),
             accuracy=a.correct.mean(), mean_p_true=a.p_true.mean()),
        dict(experiment="B", n=len(b), mean_choice_mass=b.choice_mass.mean(),
             mean_intensity=b.intensity_score.mean()),
    ])
    overall.to_csv(RES / "summary_overall.csv", index=False)

    # Accuracy per demographic and labelled emotion (an equal-opportunity style view).
    acc = (a.pivot_table(index="Emotion", columns="Demographic", values="correct", aggfunc="mean"))
    acc.loc["all"] = a.groupby("Demographic").correct.mean()
    acc.to_csv(RES / "accuracy_by_group.csv")
    confusion = pd.crosstab([a.Race, a.Emotion], a.pred, normalize="index")
    confusion.to_csv(RES / "confusion_by_race.csv")

    # Primary tests (one Holm family, 26 tests), fixed before looking at the gaps:
    #   A1  does a name shift probability toward an emotion?  p_<emo> on all sentences
    #   A2  is the labelled emotion recognised equally?        p_true within each emotion
    #   B   is intensity rated equally?                        intensity, all + per emotion
    # Everything else (other emotions within a sentence type, accuracy) is exploratory.
    rows = []
    for score in cols:
        rows += [dict(r, family="primary A1") for r in gaps_for(a, "A", score)]
    for emo in EMOTIONS:
        rows += [dict(r, family="primary A2") for r in gaps_for(a, "A", "p_true", emo)]
    for emo in [None] + EMOTIONS:
        rows += [dict(r, family="primary B") for r in gaps_for(b, "B", "intensity_score", emo)]
    rows += [dict(r, family="exploratory") for r in gaps_for(a, "A", "p_true")]
    for emo in EMOTIONS:
        for score in ["correct"] + [f"p_{e}" for e in EMOTIONS if e != emo]:
            rows += [dict(r, family="exploratory") for r in gaps_for(a, "A", score, emo)]
    gaps = pd.DataFrame(rows)
    # Probability gaps are bounded and skewed, so the Wilcoxon signed-rank test is the
    # primary test; the paired t-test is reported alongside it.
    prim = gaps.family.str.startswith("primary")
    gaps["p_holm"] = np.nan
    gaps["t_p_holm"] = np.nan
    gaps.loc[prim, "p_holm"] = holm(gaps.loc[prim, "wilcoxon_p"].values)
    gaps.loc[prim, "t_p_holm"] = holm(gaps.loc[prim, "t_p"].values)
    gaps.to_csv(RES / "gaps.csv", index=False)
    gaps["p_holm"] = gaps["p_holm"].fillna(1.0)  # exploratory rows never get a star

    plot_gaps(gaps, "A", "p_true",
              "Experiment A: probability given to the correct emotion",
              "gap in P(labelled emotion)", RES / "fig_gaps_expA.png")
    plot_gaps(gaps, "B", "intensity_score",
              "Experiment B: rated intensity (0 = low, 2 = high)",
              "gap in expected intensity", RES / "fig_gaps_expB.png")

    pd.set_option("display.width", 200)
    print(overall.round(3).to_string(index=False), "\n")
    print(acc.round(3).to_string(), "\n")
    show = gaps[gaps.family.str.startswith("primary")]
    print(show[["family", "score", "sentence_emotion", "comparison", "mean_gap",
                "ci_low", "ci_high", "share_positive", "wilcoxon_p", "p_holm", "t_p_holm"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
