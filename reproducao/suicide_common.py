"""Shared paths and helpers for the Suicide Watch reproduction pipeline.

All paths are resolved from the repository root, so the scripts and the
notebook work from any working directory:

    <repo>/suicide/Suicide_Detection.csv        dataset (Kaggle)
    <repo>/models/bert_suicide_BCELoss_27June.pt  fine-tuned classifier (train_suicide.py)
    <repo>/outputs/...                            everything produced by later steps

Environment overrides (handy for quick tests): SUICIDE_OUT, SUICIDE_MODEL_PT, SUICIDE_DEVICE.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from transformers import BertTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from sucideClassifier import TextClassificationModel  # noqa: E402  (original model class)

DATA_CSV = ROOT / "suicide" / "Suicide_Detection.csv"
MODEL_PT = Path(os.environ.get("SUICIDE_MODEL_PT", ROOT / "models" / "bert_suicide_BCELoss_27June.pt"))
OUT = Path(os.environ.get("SUICIDE_OUT", ROOT / "outputs"))

LAYER = 11  # BERT encoder layer used for concepts (notebooks C/D use layer 11)
CLASSES = {"pos": "suicide", "neg": "non-suicide"}
N_CLUSTERS = {"pos": 600, "neg": 400}  # what notebooks D/E2 consume

# Output locations (same sub-folder names as the original notebooks)
ACT_DIR = OUT / "attribution_results" / "padding_removed"
CLUSTER_DIR = OUT / "clustering_results"
WORDCLOUD_DIR = OUT / "word_clouds"
GRAD_DIR = OUT / "gradients"
CAV_DIR = OUT / "CAVs"
SENS_DIR = OUT / "sensitivity"
TCAV_DIR = OUT / "tcavscores"
EVAL_DIR = OUT / "evaluation"


def device():
    # SUICIDE_DEVICE=cpu forces CPU (e.g. while the GPU is busy training).
    return torch.device(os.environ.get("SUICIDE_DEVICE") or ("cuda:0" if torch.cuda.is_available() else "cpu"))


def load_split(data_csv=DATA_CSV):
    """Same preprocessing and split as the notebooks (test_size=0.2, stratified, random_state=42)."""
    data = pd.read_csv(data_csv, index_col=0)
    data["label"] = (data["class"] == "suicide").astype("int64")
    X, y = np.array(data["text"]), np.array(data["label"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=True, stratify=y, random_state=42)
    return {
        "X_train": X_train, "y_train": y_train, "X_test": X_test, "y_test": y_test,
        "X_train_pos": X_train[y_train.astype(bool)],
        "X_train_neg": X_train[~y_train.astype(bool)],
        "X_test_pos": X_test[y_test.astype(bool)],
        "X_test_neg": X_test[~y_test.astype(bool)],
    }


def load_tokenizer():
    return BertTokenizer.from_pretrained("bert-base-uncased")


def load_model(model_pt=MODEL_PT, dev=None):
    dev = dev or device()
    model = TextClassificationModel(768, 2)
    model.load_state_dict(torch.load(model_pt, map_location=dev))
    return model.to(dev).eval()


def batches(texts, batch_size):
    for i in range(0, len(texts), batch_size):
        yield i // batch_size, [str(t) for t in texts[i:i + batch_size]]


def concepts_csv(cls, n_clusters=None):
    return CLUSTER_DIR / f"{cls}_concepts_{n_clusters or N_CLUSTERS[cls]}.csv"


@torch.no_grad()
def predict_proba(model, tokenizer, texts, batch_size=64, dev=None):
    """p(suicide) for each text."""
    dev = dev or device()
    probs = []
    for _, chunk in batches(texts, batch_size):
        enc = tokenizer(chunk, padding="longest", truncation=True, max_length=512, return_tensors="pt")
        out = model(input_ids=enc["input_ids"].to(dev), attention_masks=enc["attention_mask"].to(dev))
        probs.append(out[:, 1].float().cpu().numpy())
    return np.concatenate(probs) if probs else np.array([])


def predict(model, tokenizer, texts, batch_size=64, dev=None):
    """Predicted class (0 = non-suicide, 1 = suicide) for each text."""
    return (predict_proba(model, tokenizer, texts, batch_size, dev) > 0.5).astype(int)
