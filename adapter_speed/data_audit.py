"""Task 5.1: confound audit. How well do trivial features predict the humor label, with no model involved?

If length, punctuation or a bag of words alone gets a high AUC, then a humor "direction" fit on this data can
be a direction for something else (style, source, topic). Output: results/data_audit.json
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from train_smollm3 import load_data_rows  # noqa: E402


def simple_features(sentences):
    def row(s):
        words = s.split()
        return [len(s), len(words), np.mean([len(w) for w in words]) if words else 0, s.count(","), s.count("."),
                s.count("?"), s.count("!"), s.count("'"), s.count('"'), sum(c.isdigit() for c in s),
                sum(c.isupper() for c in s) / max(len(s), 1), int(s[-1:] in ".!?"), int(s[:1].isupper())]
    return np.array([row(s) for s in sentences], dtype=float)


def auc_of(model, x_tr, y_tr, x_te, y_te):
    return float(roc_auc_score(y_te, model.fit(x_tr, y_tr).decision_function(x_te)))


def main():
    rows = load_data_rows()
    tr, te = rows["train"], rows["test"]
    s_tr, s_te = tr["sentence"].tolist(), te["sentence"].tolist()
    y_tr, y_te = tr["gold"].to_numpy().astype(int), te["gold"].to_numpy().astype(int)
    out = {"n_train": len(s_tr), "n_test": len(s_te), "funny_share_test": float(y_te.mean())}
    f_tr, f_te = simple_features(s_tr), simple_features(s_te)
    names = ["chars", "words", "mean_word_len", "commas", "periods", "question_marks", "exclamations", "apostrophes",
             "quotes", "digits", "share_upper", "ends_with_punct", "starts_upper"]
    mu, sd = f_tr.mean(0), f_tr.std(0) + 1e-9
    z_tr, z_te = (f_tr - mu) / sd, (f_te - mu) / sd
    out["auc_length_chars_only"] = float(max(roc_auc_score(y_te, f_te[:, 0]), 1 - roc_auc_score(y_te, f_te[:, 0])))
    out["auc_each_simple_feature"] = {n: float(max(roc_auc_score(y_te, f_te[:, i]), 1 - roc_auc_score(y_te, f_te[:, i])))
                                       for i, n in enumerate(names)}
    out["auc_all_simple_features"] = auc_of(LogisticRegression(max_iter=2000), z_tr, y_tr, z_te, y_te)
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    out["auc_bag_of_words"] = auc_of(LogisticRegression(max_iter=2000), word.fit_transform(s_tr), y_tr, word.transform(s_te), y_te)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, sublinear_tf=True)
    out["auc_char_ngrams"] = auc_of(LogisticRegression(max_iter=2000), char.fit_transform(s_tr), y_tr, char.transform(s_te), y_te)
    out["median_chars"] = {"funny": float(np.median([len(s) for s, y in zip(s_te, y_te) if y == 1])),
                           "plain": float(np.median([len(s) for s, y in zip(s_te, y_te) if y == 0]))}
    out["truncated_share"] = {"funny": float(np.mean([not re.search(r"[.!?\"')]$", s.strip()) for s, y in zip(s_te, y_te) if y == 1])),
                              "plain": float(np.mean([not re.search(r"[.!?\"')]$", s.strip()) for s, y in zip(s_te, y_te) if y == 0]))}
    coef = LogisticRegression(max_iter=2000).fit(word.transform(s_tr), y_tr).coef_[0]
    vocab = np.array(word.get_feature_names_out())
    out["top_words_funny"], out["top_words_plain"] = vocab[np.argsort(-coef)[:15]].tolist(), vocab[np.argsort(coef)[:15]].tolist()
    (HERE / "results" / "data_audit.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if not k.startswith("top_")}, indent=1))
    print("top funny words:", out["top_words_funny"])
    print("top plain words:", out["top_words_plain"])


if __name__ == "__main__":
    main()
