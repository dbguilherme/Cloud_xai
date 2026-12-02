"""Step B: extract BERT layer-11 token activations for concept discovery.

Replaces notebook B plus the conversion step missing from the repository.
Writes, per class, one CSV per batch in the format notebook C reads:

    outputs/attribution_results/padding_removed/{suicide,non-suicide}11/batch{i}.csv

Each row is one non-padding token: columns "0".."767" (activation) + "token".
[CLS]/[SEP] are kept so the post each token came from can be reconstructed.

Usage:
    python reproducao/extract_activations.py                # 2000 train posts per class (>= 50k content tokens)
    python reproducao/extract_activations.py --n-posts 5000 # as in notebook B (~7 GB of CSV per class)
"""
import argparse

import pandas as pd
import torch
from tqdm.auto import tqdm

import suicide_common as sc


@torch.no_grad()
def extract(model, tokenizer, texts, out_dir, layer=sc.LAYER, batch_size=32, dev=None):
    """Write per-batch activation CSVs for `texts`; return number of token rows."""
    dev = dev or sc.device()
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("batch*.csv"):  # never mix batches from different runs
        old.unlink()
    cols = [str(i) for i in range(768)]
    n_rows = 0
    for b, chunk in tqdm(list(sc.batches(texts, batch_size)), desc=out_dir.name):
        enc = tokenizer(chunk, padding="longest", truncation=True, max_length=512, return_tensors="pt")
        ids, mask = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
        # hidden_states[layer + 1] is the output of encoder.layer[layer], i.e. what
        # LayerActivation on model.bert.encoder.layer.{layer} returns in notebook B.
        hs = model.bert(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states[layer + 1]
        keep = mask.bool()
        acts = hs[keep].float().cpu().numpy()  # drop padding tokens
        tokens = [tok for row_ids, row_mask in zip(ids.cpu(), keep.cpu())
                  for tok in tokenizer.convert_ids_to_tokens(row_ids[row_mask].tolist())]
        df = pd.DataFrame(acts, columns=cols)
        df["token"] = tokens
        df.to_csv(out_dir / f"batch{b}.csv", index=False, float_format="%.6g")
        n_rows += len(df)
    return n_rows


def run(n_posts=2000, batch_size=32, layer=sc.LAYER, split=None, model=None, tokenizer=None):
    dev = sc.device()
    split = split if split is not None else sc.load_split()
    tokenizer = tokenizer or sc.load_tokenizer()
    model = model or sc.load_model(dev=dev)
    counts = {}
    for cls, name in sc.CLASSES.items():
        out = sc.ACT_DIR / f"{name}{layer}"
        counts[cls] = extract(model, tokenizer, split[f"X_train_{cls}"][:n_posts], out, layer, batch_size, dev)
        print(f"{name}: {counts[cls]} token rows -> {out}")
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n-posts", type=int, default=2000,
                   help="train posts per class (notebook C only clusters the first 50k content tokens)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--layer", type=int, default=sc.LAYER)
    a = p.parse_args()
    run(a.n_posts, a.batch_size, a.layer)
