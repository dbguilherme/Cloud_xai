"""Step E: causal evaluation of the concept explanations (ablation and injection).

Script version of the core of notebook E2, following section 3.4 of the paper:

* rank the suicide (pos) concepts by TCAVq on suicide data with the paper's
  threshold t = 1e-7 (fraction of samples whose sensitivity is > t);
* ablation: delete the words of the top-k concepts (k = 10, 30) from suicide
  test posts and measure the model's sensitivity TP/(TP+FN). Controls: delete
  the words of the k lowest-ranked concepts, and delete a set of random words;
* injection: insert 25 words of the top-k concepts into non-suicide test posts
  and measure specificity TN/(TN+FP). Control: insert 25 random words (the
  random word list from notebook E2).

If the explanations are faithful, the top concepts should lower the metric
clearly more than the controls. Paper, Table 1: sensitivity 0.986 -> 0.968
(top 10) / 0.960 (top 30); specificity 0.958 -> 0.873 / 0.837.

Outputs: outputs/evaluation/results.csv and concept_ranking.csv
"""
import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd

import suicide_common as sc

THRESHOLD = 1e-7  # notebook E2 "pos_tcavq_t-7"
RANDOM_WORDS = [w for w in (Path(__file__).parent / "random_words.txt").read_text().split("\n") if w]


def rank_concepts(threshold=THRESHOLD):
    """Pos concepts ranked by thresholded TCAVq on pos (suicide) data, as in notebook E2."""
    tcav = pd.read_csv(sc.TCAV_DIR / "pos" / "tcavscores_multi.csv")
    sens = pd.read_csv(sc.SENS_DIR / "pos" / "sensitivity_scores_pos_data_pos_concepts_faster.csv", header=None)
    tcav["tcavq_t-7"] = (sens.to_numpy() > threshold).sum(axis=0) / tcav["samples"]
    return tcav.sort_values("tcavq_t-7", ascending=False).reset_index(drop=True)


def concept_words(concept_df, clusters):
    return {int(c): list(concept_df.loc[concept_df["cluster"] == int(c), "token"].unique()) for c in clusters}


def remove_words(texts, words):
    words = set(words)
    out, counts = [], []
    for t in texts:
        toks = str(t).split()
        kept = [w for w in toks if w not in words]
        out.append(" ".join(kept))
        counts.append(len(toks) - len(kept))
    return out, np.array(counts)


def insert_words(text, added):
    """Insert `added` words after the first sentence separator (notebook E2's strategy);
    without a separator, split them over the 1/3 and 2/3 positions of the post."""
    t = str(text)
    seps = [i for i, ch in enumerate(t) if ch in ".;-,"]
    if seps:
        i = seps[0] + 1
        return f"{t[:i]} {' '.join(added)} . {t[i:]}"
    toks = t.split()
    a, b = len(toks) // 3, 2 * len(toks) // 3
    h = len(added) // 2
    return " . ".join([" ".join(toks[:a]), " ".join(added[:h]), " ".join(toks[a:b]),
                       " ".join(added[h:]), " ".join(toks[b:])])


def inject_concepts(texts, words_by_concept, count, rng):
    """Per post: words from 2 random top concepts (more if needed), sample `count` of them."""
    keys = list(words_by_concept)
    out = []
    for t in texts:
        chosen = rng.sample(keys, min(2, len(keys)))
        pool = [w for c in chosen for w in words_by_concept[c]]
        while len(pool) < count and len(chosen) < len(keys):
            chosen.append(rng.choice([k for k in keys if k not in chosen]))
            pool = [w for c in chosen for w in words_by_concept[c]]
        out.append(insert_words(t, rng.sample(pool, min(count, len(pool)))))
    return out


# Table 1 of the paper (ablation = sensitivity on suicide posts, injection = specificity on non-suicide posts)
PAPER = {("baseline", None): (0.986, 0.958),
         ("top", 10): (0.968, 0.873), ("top", 30): (0.960, 0.837),
         ("random", None): (0.986, 0.958)}


def run(topcounts=(10, 30), count_add=25, n_test=None, seed=42, n_clusters_pos=None,
        split=None, model=None, tokenizer=None):
    rng = random.Random(seed)
    sc.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    split = split if split is not None else sc.load_split()
    tokenizer = tokenizer or sc.load_tokenizer()
    model = model or sc.load_model()
    pos_test = split["X_test_pos"][:n_test]
    neg_test = split["X_test_neg"][:n_test]

    ranking = rank_concepts()
    ranking.to_csv(sc.EVAL_DIR / "concept_ranking.csv", index=False)
    concept_df = pd.read_csv(sc.concepts_csv("pos", n_clusters_pos), keep_default_na=False)

    def sensitivity(texts):  # TP / (TP + FN) on suicide posts
        return float((sc.predict(model, tokenizer, texts) == 1).mean())

    def specificity(texts):  # TN / (TN + FP) on non-suicide posts
        return float((sc.predict(model, tokenizer, texts) == 0).mean())

    rows = []  # experiment, condition, k, metric, value, avg_words_changed, paper

    def add(exp, cond, k, metric, value, changed, paper_key):
        paper = PAPER.get(paper_key)
        rows.append((exp, cond, k, metric, value, changed,
                     None if paper is None else paper[0 if metric == "sensitivity" else 1]))

    add("baseline", "unchanged", None, "sensitivity", sensitivity(pos_test), 0.0, ("baseline", None))
    add("baseline", "unchanged", None, "specificity", specificity(neg_test), 0.0, ("baseline", None))
    for k in topcounts:
        top = concept_words(concept_df, ranking["Concept"][:k])
        bottom = concept_words(concept_df, ranking["Concept"][-k:])
        t, n = remove_words(pos_test, {w for ws in top.values() for w in ws})
        add("ablation", "top concepts", k, "sensitivity", sensitivity(t), n.mean(), ("top", k))
        t, n = remove_words(pos_test, {w for ws in bottom.values() for w in ws})
        add("ablation", "bottom concepts (control)", k, "sensitivity", sensitivity(t), n.mean(), None)
        t = inject_concepts(neg_test, top, count_add, rng)
        add("injection", "top concepts", k, "specificity", specificity(t), count_add, ("top", k))
    t, n = remove_words(pos_test, RANDOM_WORDS)
    add("ablation", "random words (control)", None, "sensitivity", sensitivity(t), n.mean(), ("random", None))
    t = [insert_words(x, rng.sample(RANDOM_WORDS, count_add)) for x in neg_test]
    add("injection", "random words (control)", None, "specificity", specificity(t), count_add, ("random", None))

    results = pd.DataFrame(rows, columns=["experiment", "condition", "k", "metric", "value",
                                          "avg_words_changed", "paper"])
    results.to_csv(sc.EVAL_DIR / "results.csv", index=False)
    return {"results": results, "ranking": ranking}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--topcounts", type=int, nargs="+", default=[10, 30])
    p.add_argument("--count-add", type=int, default=25)
    p.add_argument("--n-test", type=int, default=None, help="posts per class (default: whole test split)")
    a = p.parse_args()
    print(run(tuple(a.topcounts), a.count_add, a.n_test)["results"].to_string(index=False))
