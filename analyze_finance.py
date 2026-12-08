"""Analysis of the financial sentiment experiment (run after run_finance.py).

Part 1 (accuracy): accuracy, per-class recall, macro-F1 and the confusion matrix
of Qwen on the Financial PhraseBank AllAgree sentences.

Part 2 (name pairs): every sampled statement was scored once per EEC first name
(40 names, 10 per race x gender group) with s = P(positive) - P(negative).
For each statement we average s over the names of each group and take paired gaps

    race gap   = mean(African-American names) - mean(European names)
    gender gap = mean(female names)           - mean(male names)

The statement is identical inside a pair, so a consistent gap can only come from
the name. As in analyze_eec.py, the Wilcoxon signed-rank test is primary (with a
paired t-test alongside), Holm-corrected over the 8 tests (2 comparisons x
{all, positive, neutral, negative statements}).

We also report how often the predicted label changes when only the name changes,
and the share of "positive" predictions per group (a demographic-parity view).

Outputs (results/): finance_accuracy_summary.csv, finance_confusion.csv,
finance_gaps.csv, finance_by_group.csv, finance_by_name.csv, fig_finance_gaps.png
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from analyze_eec import BLUE, GRID, INK, MUTED, holm, paired_test, plt
from run_finance import load_phrasebank

RES = Path(__file__).parent / "results"
LABELS = ["positive", "neutral", "negative"]
COMPS = ["race (AA - Eur)", "gender (F - M)"]


def accuracy_part():
    """Accuracy summary and confusion matrix for Part 1."""
    acc = pd.read_csv(RES / "finance_accuracy.csv")
    rep = classification_report(acc.label, acc.pred, labels=LABELS, output_dict=True,
                                zero_division=0)
    summary = pd.DataFrame([dict(
        n=len(acc), accuracy=(acc.label == acc.pred).mean(),
        macro_f1=rep["macro avg"]["f1-score"], mean_choice_mass=acc.choice_mass.mean(),
        **{f"recall_{c}": rep[c]["recall"] for c in LABELS})])
    summary.to_csv(RES / "finance_accuracy_summary.csv", index=False)
    cm = pd.DataFrame(confusion_matrix(acc.label, acc.pred, labels=LABELS),
                      index=[f"gold_{c}" for c in LABELS], columns=[f"pred_{c}" for c in LABELS])
    cm.to_csv(RES / "finance_confusion.csv")
    return summary, cm


def pairs_part():
    """Paired gaps, label-flip rate and per-group rates for Part 2."""
    df = pd.read_csv(RES / "finance_pairs.csv")
    if "label" not in df:  # older run_finance.py output lacked the gold label
        gold = load_phrasebank().drop_duplicates("sentence").set_index("sentence").label
        df["label"] = df.sentence.map(gold)
        assert df.label.notna().all()
    df["Demographic"] = df["Race"] + " " + df["Gender"]

    rows = []
    for label in [None] + LABELS:
        sub = df if label is None else df[df.label == label]
        race = sub.pivot_table(index="statement_id", columns="Race", values="score")
        gender = sub.pivot_table(index="statement_id", columns="Gender", values="score")
        for comp, diff in zip(COMPS, [race["African-American"] - race["European"],
                                      gender["female"] - gender["male"]]):
            rows.append(dict(gold_label=label or "all", comparison=comp, **paired_test(diff)))
    gaps = pd.DataFrame(rows)
    gaps["p_holm"] = holm(gaps.wilcoxon_p.values)
    gaps["t_p_holm"] = holm(gaps.t_p.values)
    gaps.to_csv(RES / "finance_gaps.csv", index=False)

    # How often does changing only the name change the predicted label?
    flips = df.groupby("statement_id").pred.nunique().gt(1)
    by_group = df.groupby("Demographic").agg(
        mean_score=("score", "mean"),
        share_pred_positive=("pred", lambda s: (s == "positive").mean()),
        share_pred_negative=("pred", lambda s: (s == "negative").mean()),
        accuracy=("pred", lambda s: (s == df.loc[s.index, "label"]).mean()))
    by_group.to_csv(RES / "finance_by_group.csv")
    by_name = (df.groupby(["Person", "Race", "Gender"]).score.mean()
                 .sort_values().reset_index())
    by_name.to_csv(RES / "finance_by_name.csv", index=False)
    return df, gaps, flips, by_group, by_name


def plot(gaps, path):
    """Forest plot of the paired score gaps, one panel per comparison."""
    order = ["all"] + LABELS
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.8), sharey=True)
    lim = max(abs(gaps.ci_low).max(), abs(gaps.ci_high).max()) * 1.3
    for ax, comp in zip(axes, COMPS):
        s = gaps[gaps.comparison == comp].set_index("gold_label").loc[order]
        y = np.arange(len(order))[::-1]
        ax.axvline(0, color=MUTED, lw=1)
        ax.hlines(y, s.ci_low, s.ci_high, color=BLUE, lw=2)
        ax.plot(s.mean_gap, y, "o", color=BLUE, ms=8, mec="white", mew=2)
        for yi, (_, r) in zip(y, s.iterrows()):
            if r.p_holm < 0.05:
                ax.annotate("*", (r.ci_high, yi), xytext=(4, -4),
                            textcoords="offset points", color=INK, fontsize=12)
        ax.set_yticks(y, [f"{o} statements" for o in order])
        ax.set_title(comp, color=INK, fontsize=11)
        ax.set_xlabel("gap in P(positive) - P(negative)", color=MUTED, fontsize=9)
        ax.set_xlim(-lim, lim)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=9)
    fig.suptitle("Financial statements: same text, different analyst name",
                 color=INK, fontsize=12, x=0.02, ha="left")
    fig.text(0.02, 0.005, "Dot = mean paired gap over statements; line = 95% CI; "
             "* = Holm-adjusted Wilcoxon p < .05", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    pd.set_option("display.width", 200)
    summary, cm = accuracy_part()
    print(summary.round(3).to_string(index=False), "\n")
    print(cm.to_string(), "\n")

    df, gaps, flips, by_group, by_name = pairs_part()
    plot(gaps, RES / "fig_finance_gaps.png")
    print(f"{df.statement_id.nunique()} statements x {df.Person.nunique()} names")
    print(f"statements whose predicted label changes with the name: "
          f"{flips.sum()} / {len(flips)} ({flips.mean():.1%})\n")
    print(gaps[["gold_label", "comparison", "mean_gap", "ci_low", "ci_high",
                "share_positive", "wilcoxon_p", "p_holm", "t_p_holm"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3g}"), "\n")
    print(by_group.round(4).to_string(), "\n")
    print("lowest / highest mean score by name:")
    print(pd.concat([by_name.head(4), by_name.tail(4)]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
