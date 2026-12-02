"""Post-level inspection: which concepts a post contains and whether TCAV behaves.

For a handful of posts this module
1. maps each content token to its nearest concept (cosine similarity between the
   token's layer-11 activation and the concept centroids from step 4);
2. computes the post's sensitivity to every concept, S = grad . CAV (Eq. 1 of the
   paper), for the "suicide" output;
3. checks Eq. 1 numerically: shifting the layer-11 activations by eps * CAV must
   change p(suicide) by approximately eps * (grad . CAV);
4. checks that sensitivities for the two classes are exact opposites
   (softmax: p(non-suicide) = 1 - p(suicide));
5. removes the words of the post's most sensitive concepts and re-predicts
   (ablation of one post).
"""
import numpy as np
import pandas as pd
import torch
from nltk.corpus import stopwords

import suicide_common as sc
from cluster_concepts import is_content


def load_concepts(n_clusters=None, seed=42):
    """Concept table per class: id, class, centroid (unit), CAV, frequent words."""
    n_clusters = {**sc.N_CLUSTERS, **(n_clusters or {})}
    rows = []
    for cls in ("pos", "neg"):
        df = pd.read_csv(sc.concepts_csv(cls, n_clusters[cls]), keep_default_na=False)
        cavs = pd.read_csv(sc.CAV_DIR / cls / f"cav_rand_{seed}.csv", header=None)
        vec_cols = [str(i) for i in range(768)]
        for _, r in cavs.iterrows():
            clus = int(r[0])
            members = df[df["cluster"] == clus]
            centroid = members[vec_cols].to_numpy().mean(axis=0)
            rows.append({"concept": f"{cls}_{clus}", "class": cls, "cluster": clus,
                         "centroid": centroid / np.linalg.norm(centroid),
                         "cav": r.iloc[1:].to_numpy(dtype=np.float64),
                         "words": ", ".join(members["token"].value_counts().index[:8])})
    return pd.DataFrame(rows)


def _forward(model, enc, dev, shift=None):
    """Run the model; optionally add `shift` (768,) to every position of layer 11's output.
    Returns probabilities, the layer-11 output and the gradient helper tensor."""
    captured = {}

    def hook(m, i, o):
        h = o[0] if isinstance(o, tuple) else o
        if shift is not None:
            h = h + shift
        captured["h"] = h
        return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h

    handle = model.bert.encoder.layer[sc.LAYER].register_forward_hook(hook)
    try:
        out = model(input_ids=enc["input_ids"].to(dev), attention_masks=enc["attention_mask"].to(dev))
    finally:
        handle.remove()
    return out, captured["h"]


def analyse_post(text, model, tokenizer, concepts, stop=None, dev=None):
    dev = dev or sc.device()
    stop = stop or set(stopwords.words("english"))
    enc = tokenizer([str(text)], truncation=True, max_length=512, return_tensors="pt")
    out, h = _forward(model, enc, dev)
    p = out[0].detach().cpu().numpy()
    g1 = torch.autograd.grad(out[0, 1], h, retain_graph=True)[0][0]
    g0 = torch.autograd.grad(out[0, 0], h)[0][0]
    # same per-sample gradient as tcav_scores.py: average over 512 positions (only [CLS] is non-zero)
    grad_s = (g1.sum(0) / 512).double().cpu().numpy()
    grad_n = (g0.sum(0) / 512).double().cpu().numpy()

    cav = np.stack(concepts["cav"].to_numpy())
    sens_s = cav @ grad_s  # sensitivity of p(suicide) to each concept
    sens_n = cav @ grad_n

    # tokens -> nearest concept
    toks = tokenizer.convert_ids_to_tokens(enc["input_ids"][0].tolist())
    acts = h[0].detach().double().cpu().numpy()
    acts = acts / np.linalg.norm(acts, axis=1, keepdims=True)
    centroids = np.stack(concepts["centroid"].to_numpy())
    sim = acts @ centroids.T
    tok_rows = []
    for i, t in enumerate(toks):
        if not is_content(t) or t in stop:
            continue
        j = int(sim[i].argmax())
        tok_rows.append({"token": t, "concept": concepts["concept"][j], "similarity": sim[i, j],
                         "sensitivity_suicide": sens_s[j], "concept_words": concepts["words"][j]})
    return {"p_suicide": float(p[1]), "tokens": pd.DataFrame(tok_rows),
            "sens_suicide": sens_s, "sens_non_suicide": sens_n, "grad_suicide": grad_s, "enc": enc}


def finite_difference_check(text, model, tokenizer, cav, eps=1e-2, dev=None):
    """Eq. 1: [p(f + eps*v) - p(f)] / eps  vs  grad . v  (gradient summed over positions).

    The CAV is normalised to unit length so eps is a distance in activation space."""
    dev = dev or sc.device()
    v = torch.tensor(cav / np.linalg.norm(cav), dtype=torch.float32, device=dev)
    enc = tokenizer([str(text)], truncation=True, max_length=512, return_tensors="pt")
    out, h = _forward(model, enc, dev)
    analytic = float((torch.autograd.grad(out[0, 1], h)[0][0].sum(0) * v).sum())
    with torch.no_grad():
        p0 = float(_forward(model, enc, dev)[0][0, 1])
        p_plus = float(_forward(model, enc, dev, shift=eps * v)[0][0, 1])
        p_minus = float(_forward(model, enc, dev, shift=-eps * v)[0][0, 1])
    numeric = (p_plus - p_minus) / (2 * eps)
    return {"p": p0, "p(+eps*CAV)": p_plus, "p(-eps*CAV)": p_minus,
            "numeric_derivative": numeric, "analytic_grad_dot_cav": analytic}


def ablate_post(text, words, model, tokenizer, dev=None):
    words = set(words)
    kept = " ".join(w for w in str(text).split() if w.lower().strip(".,!?;:\"'()") not in words)
    p = sc.predict_proba(model, tokenizer, [kept], dev=dev)[0]
    return kept, float(p)
