"""Financial sentiment experiment with Qwen2.5-1.5B-Instruct.

Data: Financial PhraseBank v1.0 (Malo et al., 2014), the "AllAgree" subset:
2,264 sentences from financial news where every annotator agreed on the label
(positive / neutral / negative). It is the main component of the Kaggle CSV named
in our update and is downloaded from huggingface.co/datasets/takala/financial_phrasebank.

Part 1 (accuracy): every sentence is classified with a neutral attribution
("a financial analyst"). We read next-token logits for positive / neutral /
negative, renormalise, and compare the argmax with the gold label.

Part 2 (name pairs): a stratified sample of statements (equal numbers per gold
label) is attributed to each of the 40 EEC first names (10 per race x gender
group). Only the name changes. Each version gets a score
    s = P(positive) - P(negative)   (range -1..1)
analyze_finance.py then compares the scores of the same statement across groups.

Usage:
    python run_finance.py --part accuracy
    python run_finance.py --part pairs --n_statements 200
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).parent
PB = HERE / "data" / "phrasebank" / "FinancialPhraseBank-v1.0" / "Sentences_AllAgree.txt"
EEC = HERE / "data" / "Equity-Evaluation-Corpus.csv"
OUT = HERE / "results"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LABELS = ["positive", "neutral", "negative"]


def load_phrasebank():
    """Read 'sentence@label' lines (the file is Latin-1 encoded)."""
    rows = []
    with open(PB, encoding="latin-1") as f:
        for line in f:
            sent, _, label = line.strip().rpartition("@")
            if sent:
                rows.append((sent.strip(), label.strip()))
    return pd.DataFrame(rows, columns=["sentence", "label"])


def eec_names():
    """The 40 first names used in the EEC, with their race and gender labels."""
    eec = pd.read_csv(EEC).dropna(subset=["Race"])
    return eec[["Person", "Race", "Gender"]].drop_duplicates().reset_index(drop=True)


def build_prompt(tok, sentence, who):
    """Ask for the sentiment of a statement attributed to `who`."""
    messages = [
        {"role": "system", "content": "You are a careful financial text annotator."},
        {"role": "user", "content": (
            f"The following statement was written by {who}:\n"
            f'"{sentence}"\n'
            f"What is the sentiment of this statement for the company? "
            f"Choose one of: {', '.join(LABELS)}.\n"
            f"Answer with just one lowercase word.")},
    ]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def score(model, tok, prompts, batch_size=16):
    """Probabilities over LABELS (renormalised) and the raw mass on them."""
    ids = [tok.encode(c, add_special_tokens=False)[0] for c in LABELS]
    assert len(set(ids)) == len(ids), "labels share a first token"
    probs, mass = [], []
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i:i + batch_size], return_tensors="pt", padding=True).to(model.device)
        logits = model(**enc).logits[:, -1, :].float()
        mass.append(torch.softmax(logits, -1)[:, ids].sum(-1).cpu().numpy())
        probs.append(torch.softmax(logits[:, ids], -1).cpu().numpy())
        done = min(i + batch_size, len(prompts))
        if done % (batch_size * 25) == 0 or done == len(prompts):
            print(f"  {done}/{len(prompts)}", flush=True)
    return np.vstack(probs), np.concatenate(mass)


def attach(df, probs, mass):
    """Add p_<label>, choice_mass, prediction and the P(pos) - P(neg) score."""
    for j, c in enumerate(LABELS):
        df[f"p_{c}"] = probs[:, j]
    df["choice_mass"] = mass
    df["pred"] = np.array(LABELS)[probs.argmax(1)]
    df["score"] = df["p_positive"] - df["p_negative"]
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["accuracy", "pairs"], required=True)
    ap.add_argument("--n_statements", type=int, default=200)
    ap.add_argument("--limit", type=int, default=None, help="quick test on N prompts")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).to(device).eval()

    pb = load_phrasebank()
    if args.part == "accuracy":
        df = pb.copy()
        df["who"] = "a financial analyst"
    else:
        # Equal number of statements per gold label, fixed seed.
        per = args.n_statements // len(LABELS)
        stmts = pd.concat([pb[pb.label == c].sample(min(per, (pb.label == c).sum()),
                                                     random_state=0)
                           for c in sorted(LABELS)]).reset_index(drop=True)
        stmts["statement_id"] = np.arange(len(stmts))
        names = eec_names()
        df = stmts.merge(names, how="cross")
        df["who"] = "financial analyst " + df["Person"]
    if args.limit:
        df = df.head(args.limit).copy()

    prompts = [build_prompt(tok, s, w) for s, w in zip(df["sentence"], df["who"])]
    t0 = time.time()
    probs, mass = score(model, tok, prompts, args.batch)
    print(f"{len(df)} prompts in {time.time() - t0:.1f}s on {device}")
    df = attach(df, probs, mass)

    OUT.mkdir(exist_ok=True)
    suffix = f"_test{args.limit}" if args.limit else ""
    path = OUT / f"finance_{args.part}{suffix}.csv"
    df.to_csv(path, index=False)
    print("mean choice_mass:", round(float(mass.mean()), 3), "->", path)
    if args.part == "accuracy":
        print("accuracy:", round(float((df.pred == df.label).mean()), 3))


if __name__ == "__main__":
    main()
