"""Step C: discover concepts by clustering token activations.

Script version of the parts of notebook C that produce the concept files used
downstream (its cluster-quality / WordNet exploration is not repeated here).
Same choices as the notebook: drop special, sub-word and non-alphabetic tokens
and stopwords, keep the first 50,000 tokens, agglomerative clustering with
average linkage and cosine distance.

Outputs:
    outputs/clustering_results/{pos,neg}_concepts_{N}.csv  cols "0".."767", token, sentence, cluster
    outputs/word_clouds/{pos,neg}/cosine/average/{N}/white/clus_{c}.png  (clusters <=10 tokens in small/)

Defaults: 600 clusters for pos (suicide), 400 for neg, as notebooks D/E2 use.

Methodological divergence (default): activations are mean-centred before the
cosine distance is computed. Fine-tuning makes the layer-11 token vectors point
in similar directions (mean pairwise cosine 0.58 vs 0.29 in pre-trained BERT),
and on the raw vectors average linkage puts ~82% of the tokens in one cluster
(the authors' own run had at most 5.6%). Centring brings it down to ~22%. Only
the grouping uses centred vectors; the saved activations (and therefore CAVs,
gradients and TCAV) are the original ones. Use center=False / --no-center for
the original behaviour.
Memory: average linkage on 50,000 points needs ~10 GB RAM per class.
"""
import argparse
import json
import os
import re

import matplotlib
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from sklearn.cluster import AgglomerativeClustering

import suicide_common as sc


def is_content(tok):
    # Notebook C drops tokens containing "[" or "#" or any character outside a-z.
    return "[" not in tok and "#" not in tok and all(c in "qwertyuiopasdfghjklzxcvbnm" for c in tok)


def load_activations(folder, max_content_tokens, stop):
    """Read batch CSVs in order until enough content tokens are collected."""
    files = sorted((f for f in os.listdir(folder) if re.fullmatch(r"batch\d+\.csv", f)),
                   key=lambda f: int(re.findall(r"\d+", f)[0]))
    if not files:
        raise FileNotFoundError(f"no batch*.csv in {folder}; run extract_activations.py first")
    parts, n_content = [], 0
    for f in files:
        df = pd.read_csv(folder / f, keep_default_na=False, na_values=[])
        parts.append(df)
        n_content += sum(is_content(t) and t not in stop for t in df["token"])
        if n_content >= max_content_tokens:
            break
    return pd.concat(parts, ignore_index=True)


def add_sentences(df):
    # Each post starts with [CLS]; attach the post's token string to each of its tokens (as notebook C).
    post_id = (df["token"] == "[CLS]").cumsum()
    df["sentence"] = " " + df.groupby(post_id)["token"].transform(lambda t: " ".join(t.iloc[1:]))
    return df


def content_tokens(df, stop, max_tokens):
    df = df[df["token"].map(lambda t: is_content(t) and t not in stop)]
    return df.iloc[:max_tokens].reset_index(drop=True)


def save_wordclouds(df, location):
    import matplotlib.pyplot as plt
    from wordcloud import WordCloud
    (location / "small").mkdir(parents=True, exist_ok=True)
    for clus in sorted(df["cluster"].unique()):
        words = list(df["token"][df["cluster"] == clus])
        try:
            wc = WordCloud(collocations=False, background_color="white", random_state=42).generate(" ".join(words))
        except ValueError:  # only words WordCloud filters out (its stopwords, 1-letter words)
            continue
        fig = plt.figure(figsize=(7, 4))
        plt.title(f"cluster no.: {clus} , size: {len(words)}")
        plt.xticks([]); plt.yticks([])
        plt.imshow(wc)
        fig.savefig(location / ("" if len(words) > 10 else "small") / f"clus_{clus}.png")
        plt.close(fig)


def run(classes=("pos", "neg"), n_clusters=None, max_tokens=50000, wordclouds=True, center=True):
    n_clusters = {**sc.N_CLUSTERS, **(n_clusters or {})}
    stop = set(stopwords.words("english"))
    sc.CLUSTER_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    for cls in classes:
        folder = sc.ACT_DIR / f"{sc.CLASSES[cls]}{sc.LAYER}"
        df = content_tokens(add_sentences(load_activations(folder, max_tokens, stop)), stop, max_tokens)
        X = df.drop(columns=["token", "sentence"]).to_numpy(dtype=np.float32)
        if center:  # only for grouping; the CSV keeps the original activations
            X = X - X.mean(axis=0)
        print(f"[{cls}] clustering {X.shape} into {n_clusters[cls]} clusters "
              f"(average linkage, cosine, {'centred' if center else 'raw'} vectors)...")
        df["cluster"] = AgglomerativeClustering(
            n_clusters=n_clusters[cls], linkage="average", metric="cosine").fit_predict(X)
        out = sc.concepts_csv(cls, n_clusters[cls])
        df.to_csv(out, index=False, float_format="%.6g")
        sizes = np.bincount(df["cluster"])
        print(f"[{cls}] saved {out}; clusters with >10 tokens: {(sizes > 10).sum()}/{n_clusters[cls]}; "
              f"largest cluster: {sizes.max() / len(df):.1%} of tokens")
        if wordclouds:
            save_wordclouds(df, sc.WORDCLOUD_DIR / cls / "cosine" / "average" / str(n_clusters[cls]) / "white")
        results[cls] = df
    meta = {"center": center, "n_clusters": n_clusters, "max_tokens": max_tokens}
    (sc.CLUSTER_DIR / "meta.json").write_text(json.dumps(meta, indent=1))
    return results


def clustering_meta():
    """Settings of the last clustering run (None if unknown)."""
    f = sc.CLUSTER_DIR / "meta.json"
    return json.loads(f.read_text()) if f.exists() else None


if __name__ == "__main__":
    matplotlib.use("Agg")
    p = argparse.ArgumentParser()
    p.add_argument("--classes", nargs="+", default=["pos", "neg"], choices=["pos", "neg"])
    p.add_argument("--n-clusters-pos", type=int, default=sc.N_CLUSTERS["pos"])
    p.add_argument("--n-clusters-neg", type=int, default=sc.N_CLUSTERS["neg"])
    p.add_argument("--max-tokens", type=int, default=50000)
    p.add_argument("--no-wordclouds", action="store_true")
    p.add_argument("--no-center", action="store_true", help="cluster the raw vectors (original method)")
    a = p.parse_args()
    run(a.classes, {"pos": a.n_clusters_pos, "neg": a.n_clusters_neg}, a.max_tokens, not a.no_wordclouds,
        center=not a.no_center)
