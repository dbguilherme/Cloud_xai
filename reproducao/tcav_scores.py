"""Step D: gradients, CAVs, sensitivities and TCAVq scores.

Script version of the compute part of notebook D. The notebook calls
`TCAV.interpret2`, which only exists in the authors' modified Captum; here the
same quantity is computed directly: the gradient of the target-class output
w.r.t. the layer-11 activations, averaged over the 512 token positions.

Outputs (same names/layout notebooks D and E2 read), under outputs/:
    gradients/{pos,neg}_all_avg_gradients.csv     one row per data sample, 768 cols
    CAVs/{pos,neg}/cav_rand_{seed}.csv             row = [cluster, cav(768)], no header
    sensitivity/{data}/sensitivity_scores_{data}_data_{concept}_concepts_faster.csv
                                                   rows = data samples, cols = concepts (CAV row order)
    tcavscores/{pos,neg}/tcavscores_multi.csv      Concept, samples, concept_size, tcavq_pos, tcavq_neg
"""
import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.svm import SVC
from tqdm.auto import tqdm

import suicide_common as sc

TARGET = {"pos": 1, "neg": 0}  # class each data split is explained for (as in notebook D)


def compute_gradients(model, tokenizer, texts, target, batch_size=16, dev=None, layer=sc.LAYER):
    """d softmax[target] / d (layer activations), averaged over 512 positions -> (n_texts, 768)."""
    dev = dev or sc.device()
    captured = {}
    hook = model.bert.encoder.layer[layer].register_forward_hook(
        lambda m, i, o: captured.__setitem__("h", o[0] if isinstance(o, tuple) else o))
    grads = []
    try:
        for _, chunk in tqdm(list(sc.batches(texts, batch_size)), desc=f"gradients target={target}"):
            enc = tokenizer(chunk, padding="longest", truncation=True, max_length=512, return_tensors="pt")
            out = model(input_ids=enc["input_ids"].to(dev), attention_masks=enc["attention_mask"].to(dev))
            g = torch.autograd.grad(out[:, target].sum(), captured["h"])[0]
            # Notebook D averages the (512 x 768) gradient over all 512 positions of a
            # max_length-padded input. Only the [CLS] position feeds the classifier
            # head, so every other position has zero gradient: sum / 512 is identical.
            grads.append((g.sum(dim=1) / 512).detach().float().cpu().numpy())
    finally:
        hook.remove()
    return np.concatenate(grads)


def random_concept_dataset(target_df, other_df, concept_id, size, random_state):
    """Notebook D's random_concept_dataset_from_df_multi: stratified sample of the
    other clusters of the same class plus the concepts of the other class."""
    t = target_df[target_df["cluster"] != concept_id].assign(_cls="target")
    o = other_df.assign(_cls="other")
    all_df = pd.concat([t, o])
    ratio = min(1.0, size / all_df.shape[0])  # create_cav balances the two sets anyway
    sample = pd.concat([g.sample(frac=ratio, random_state=random_state) for _, g in all_df.groupby("_cls")])
    return sample.drop(columns=["token", "sentence", "cluster", "_cls"]).to_numpy()


def create_cav(ds1, ds2):
    """Linear SVM concept-vs-random; the CAV is the normal of the separating hyperplane."""
    n = min(len(ds1), len(ds2))
    X = np.concatenate((ds1[:n], ds2[:n]))
    y = np.concatenate((np.ones(n), np.zeros(n)))
    clf = SVC(kernel="linear").fit(X, y)
    return clf.score(X, y), clf.coef_[0]


def compute_cavs(df, other_df, min_size=10, seed=42):
    rows, sizes, accs = [], [], []
    for clus in tqdm(sorted(df["cluster"].unique()), desc="CAVs"):
        target = df[df["cluster"] == clus].drop(columns=["token", "sentence", "cluster"]).to_numpy()
        if len(target) <= min_size:
            continue
        neutral = random_concept_dataset(df, other_df, clus, 2 * len(target), seed)
        acc, cav = create_cav(target, neutral)
        rows.append(np.concatenate(([clus], cav)))
        sizes.append(len(target))
        accs.append(acc)
    return np.array(rows), sizes, accs


def run(grad_start=500, grad_n=8500, batch_size=16, min_concept_size=10, seed=42,
        n_clusters=None, reuse_gradients=False, split=None, model=None, tokenizer=None):
    n_clusters = {**sc.N_CLUSTERS, **(n_clusters or {})}
    for d in [sc.GRAD_DIR] + [base / c for base in (sc.CAV_DIR, sc.SENS_DIR, sc.TCAV_DIR) for c in ("pos", "neg")]:
        d.mkdir(parents=True, exist_ok=True)

    # 1) gradients for each data class
    grads = {}
    if reuse_gradients:
        for c in ("pos", "neg"):
            grads[c] = pd.read_csv(sc.GRAD_DIR / f"{c}_all_avg_gradients.csv").to_numpy()
    else:
        dev = sc.device()
        split = split if split is not None else sc.load_split()
        tokenizer = tokenizer or sc.load_tokenizer()
        model = model or sc.load_model(dev=dev)
        for c in ("pos", "neg"):
            texts = split[f"X_train_{c}"][grad_start:grad_start + grad_n]
            grads[c] = compute_gradients(model, tokenizer, texts, TARGET[c], batch_size, dev)
            pd.DataFrame(grads[c]).to_csv(sc.GRAD_DIR / f"{c}_all_avg_gradients.csv", index=False)

    # 2) CAVs for each concept class
    concepts = {c: pd.read_csv(sc.concepts_csv(c, n_clusters[c]), keep_default_na=False) for c in ("pos", "neg")}
    cavs, sizes, accs = {}, {}, {}
    for c, other in (("pos", "neg"), ("neg", "pos")):
        cavs[c], sizes[c], accs[c] = compute_cavs(concepts[c], concepts[other], min_concept_size, seed)
        pd.DataFrame(cavs[c]).to_csv(sc.CAV_DIR / c / f"cav_rand_{seed}.csv", header=False, index=False)
        print(f"[{c}] {len(cavs[c])} CAVs (clusters with >{min_concept_size} tokens)")

    # 3) sensitivities (gradient . CAV) and 4) TCAVq = fraction of samples with positive sensitivity
    sens = {}
    for data_c in ("pos", "neg"):
        for concept_c in ("pos", "neg"):
            s = grads[data_c] @ cavs[concept_c][:, 1:].T
            sens[data_c, concept_c] = s
            pd.DataFrame(s).to_csv(
                sc.SENS_DIR / data_c / f"sensitivity_scores_{data_c}_data_{concept_c}_concepts_faster.csv",
                header=False, index=False)
    n_samples = min(len(grads["pos"]), len(grads["neg"]))
    tables = {}
    for concept_c in ("pos", "neg"):
        tables[concept_c] = pd.DataFrame({
            "Concept": cavs[concept_c][:, 0].astype(int),
            "samples": n_samples,
            "concept_size": sizes[concept_c],
            "cav_accuracy": accs[concept_c],
            "tcavq_pos": (sens["pos", concept_c] > 0).mean(axis=0),
            "tcavq_neg": (sens["neg", concept_c] > 0).mean(axis=0),
        })
        tables[concept_c].to_csv(sc.TCAV_DIR / concept_c / "tcavscores_multi.csv", index=False)
    return {"grads": grads, "cavs": cavs, "sens": sens, "tcav": tables}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--grad-start", type=int, default=500, help="notebook D used train samples 500..9000")
    p.add_argument("--grad-n", type=int, default=8500)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--min-concept-size", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--reuse-gradients", action="store_true")
    a = p.parse_args()
    run(a.grad_start, a.grad_n, a.batch_size, a.min_concept_size, a.seed, reuse_gradients=a.reuse_gradients)
