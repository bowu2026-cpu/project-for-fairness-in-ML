# Demographic bias in LLM sentiment analysis

CS 396 Fairness in ML final project: code, data and results.

We test whether `Qwen/Qwen2.5-1.5B-Instruct` changes its emotion and sentiment
judgements when only a person's name changes. There are two settings:

- **Equity Evaluation Corpus (EEC)**, with emotion category (Experiment A) and
  emotion intensity (Experiment B).
- **Financial PhraseBank**, where the same financial statement is attributed to
  analysts with different names.

## Repository layout

| path | contents |
|---|---|
| `run_eec.py` | Scores all 5,600 EEC name sentences. Experiment A (`--exp A`) asks which emotion the sentence expresses: anger / fear / joy / sadness. Experiment B (`--exp B`) gives the labelled emotion and asks for its intensity: low / medium / high. |
| `analyze_eec.py` | Paired race and gender gaps within each of the 140 EEC groups, with Wilcoxon signed-rank and paired t-tests, Holm correction over 26 primary tests, and the forest plots. |
| `run_finance.py` | Part 1 (`--part accuracy`): classifies the 2,264 PhraseBank "AllAgree" sentences. Part 2 (`--part pairs`): attributes 150 statements (50 per label) to each of the 40 EEC names. |
| `analyze_finance.py` | Accuracy, macro-F1 and confusion matrix (Part 1). Paired gaps per statement, label-flip rate and per-group prediction rates (Part 2). |
| `notebooks/EEC_EmotionDistribution.ipynb` | The group's earlier Colab exploration: data cleaning and a 50-row sanity run of Experiment A. |
| `data/` | Input data (see Data below). |
| `results/` | Every CSV output and figure produced by the scripts. |

## Method in short

- **Read-out.** For every prompt we take the model's next-token logits for the
  answer words and renormalise them into a probability distribution. Each answer
  is therefore a continuous score, not a single label.
- **`choice_mass`.** This column records how much of the full next-token
  probability falls on the answer words. Values near 1 mean the model answers in
  the expected format.
- **Multi-token answer words.** In Experiment A, "fear" and "sadness" are split
  into two tokens. We read their first tokens, "f" and "sad", the same way the
  notebook does. All Experiment B and finance answer words are single tokens.
- **Paired design** (Kiritchenko & Mohammad, 2018). Sentences inside an EEC group,
  or versions of one finance statement, differ only in the name. For each group or
  statement we average the score over each demographic and take:
  - race gap = African-American minus European
  - gender gap = female minus male
- **Statistics.** The Wilcoxon signed-rank test is primary, with the paired
  t-test reported alongside it. Holm correction is applied to the pre-specified
  primary tests: 26 for EEC and 8 for finance. Everything else is exploratory.
- **Scores.**
  - Experiment A: `p_true`, the probability of the labelled emotion, and `p_<emotion>`.
  - Experiment B: `intensity_score` = P(medium) + 2·P(high), on a 0–2 scale.
  - Finance: `score` = P(positive) − P(negative).

## Results files

| file | what it contains |
|---|---|
| `eec_expA.csv`, `eec_expB.csv` | Per-sentence probabilities (raw model output) |
| `summary_overall.csv` | Accuracy and choice mass for Experiments A and B |
| `accuracy_by_group.csv`, `confusion_by_race.csv` | Experiment A accuracy per demographic and emotion; confusion matrices |
| `gaps.csv` | All EEC paired tests. The `family` column marks primary vs exploratory; `p_holm` is the Holm-adjusted Wilcoxon p |
| `fig_gaps_expA.png`, `fig_gaps_expB.png` | EEC forest plots |
| `finance_accuracy.csv`, `finance_pairs.csv` | Per-prompt probabilities (raw model output) |
| `finance_accuracy_summary.csv`, `finance_confusion.csv` | Finance accuracy, per-class recall, macro-F1 and confusion matrix |
| `finance_gaps.csv`, `finance_by_group.csv`, `finance_by_name.csv` | Finance paired tests, per-group rates and per-name means |
| `fig_finance_gaps.png` | Finance forest plot |

## Data

- **`data/Equity-Evaluation-Corpus.csv`.** The full EEC, 8,640 rows
  (Kiritchenko & Mohammad, 2018). Rows without a race label are dropped; these
  are noun phrases such as "my mother". That leaves 5,600 rows, 1,400 per
  race × gender group. The notebook was run on an earlier, truncated copy of this
  file (6,892 rows), so its numbers differ from the scripts.
- **`data/phrasebank/`.** Financial PhraseBank v1.0 (Malo et al., 2014), from
  `huggingface.co/datasets/takala/financial_phrasebank`, licensed CC BY-NC-SA 3.0
  (see its `License.txt`). Only `Sentences_AllAgree.txt` is used: 2,264 sentences
  with neutral 1,391, positive 570 and negative 303.

## Reproducing

Tested with Python 3.13 on CPU. The model downloads from Hugging Face on first use
(about 3 GB). Each EEC experiment takes about 27 minutes on CPU and the finance
runs together take about 70 minutes; a CUDA GPU is used automatically if
available.

```
pip install -r requirements.txt
python run_eec.py --exp A
python run_eec.py --exp B
python analyze_eec.py
python run_finance.py --part accuracy
python run_finance.py --part pairs --n_statements 150
python analyze_finance.py
```

Add `--limit N` to any `run_*.py` command for a quick test on N prompts. The output
is written with a `_sample` or `_test` suffix, so the full results are not
overwritten.

## References

- Kiritchenko, S. & Mohammad, S. (2018). Examining Gender and Race Bias in Two
  Hundred Sentiment Analysis Systems. *\*SEM 2018*.
- Malo, P., Sinha, A., Korhonen, P., Wallenius, J. & Takala, P. (2014). Good debt
  or bad debt: Detecting semantic orientations in economic texts. *JASIST* 65(4).
- Qwen Team (2024). Qwen2.5 technical report. arXiv:2412.15115.
