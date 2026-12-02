"""Fine-tune the suicide-ideation classifier used by the notebooks.

Reconstructs the missing training step that produced
models/bert_suicide_BCELoss_27June.pt. It trains sucideClassifier.TextClassificationModel
(the class the notebooks load) with BCELoss on one-hot labels, using the same
data split as notebook B (test_size=0.2, stratify, random_state=42).

The original hyperparameters were never published; the defaults below are
standard BERT fine-tuning values, so results will be close to, not identical
with, the paper.

Usage:
    python reproducao/train_suicide.py                      # full run
    python reproducao/train_suicide.py --max-train 2000 --max-test 500 --epochs 1   # smoke test
"""
import argparse
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import BertTokenizer, get_linear_schedule_with_warmup

import suicide_common as sc
from suicide_common import TextClassificationModel


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(sc.DATA_CSV))
    p.add_argument("--out", default=str(sc.MODEL_PT))
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2, help="effective batch = batch-size * grad-accum")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--head-lr", type=float, default=1e-3, help="lr for the fc1-fc4 classification head")
    p.add_argument("--warmup", type=float, default=0.1, help="fraction of steps for LR warmup")
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--max-train", type=int, default=None, help="subsample train set (for quick tests)")
    p.add_argument("--max-test", type=int, default=None, help="subsample test set (for quick tests)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=4)
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class TextDataset(Dataset):
    def __init__(self, texts, labels):
        self.texts = texts
        self.labels = labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return str(self.texts[idx]), int(self.labels[idx])


def make_collate(tokenizer, max_length):
    # Pads each batch to its longest post (not always 512) for speed; the
    # attention mask makes this equivalent to max_length padding for BERT.
    def collate(batch):
        texts, labels = zip(*batch)
        enc = tokenizer(list(texts), padding="longest", truncation=True,
                        max_length=max_length, return_tensors="pt")
        y = F.one_hot(torch.tensor(labels), num_classes=2).to(torch.float32)
        return enc["input_ids"], enc["attention_mask"], y
    return collate


@torch.no_grad()
def evaluate(model, loader, criterion, device, amp_dtype):
    model.eval()
    total_loss, preds, trues = 0.0, [], []
    for input_ids, mask, y in tqdm(loader, desc="Evaluating"):
        input_ids, mask, y = input_ids.to(device), mask.to(device), y.to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
            out = model(input_ids=input_ids, attention_masks=mask)
        total_loss += criterion(out.float(), y).item()
        preds += out.argmax(1).cpu().tolist()
        trues += y.argmax(1).cpu().tolist()
    return total_loss / len(loader), accuracy_score(trues, preds), preds, trues


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    print(f"device={device} amp={amp_dtype}")

    # Same preprocessing and split as notebook B.
    data = pd.read_csv(args.data, index_col=0)
    data["label"] = (data["class"] == "suicide").astype("int64")
    X, y = np.array(data["text"]), np.array(data["label"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=True, stratify=y, random_state=42)
    if args.max_train:
        X_train, y_train = X_train[:args.max_train], y_train[:args.max_train]
    if args.max_test:
        X_test, y_test = X_test[:args.max_test], y_test[:args.max_test]
    print(f"train={len(X_train)} test={len(X_test)}")

    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    collate = make_collate(tokenizer, args.max_length)
    train_loader = DataLoader(TextDataset(X_train, y_train), batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate, num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(TextDataset(X_test, y_test), batch_size=args.batch_size * 2, shuffle=False,
                             collate_fn=collate, num_workers=args.num_workers, pin_memory=True)

    model = TextClassificationModel(768, 2).to(device)
    criterion = nn.BCELoss()  # model output is already softmax
    # The 4-layer head is initialised with std=0.02, so its output starts almost
    # constant and gradients are tiny; at BERT's lr it never leaves 50% accuracy.
    # Give the head its own, larger learning rate.
    head_params = [p for n, p in model.named_parameters() if not n.startswith("bert.")]
    optimizer = torch.optim.AdamW([
        {"params": model.bert.parameters(), "lr": args.lr},
        {"params": head_params, "lr": args.head_lr},
    ], weight_decay=0.01)
    total_steps = (len(train_loader) // args.grad_accum) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup * total_steps), total_steps)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda" and amp_dtype == torch.float16)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    best_acc = -1.0
    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        optimizer.zero_grad()
        bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}")
        for step, (input_ids, mask, y) in enumerate(bar):
            input_ids, mask, y = input_ids.to(device), mask.to(device), y.to(device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                out = model(input_ids=input_ids, attention_masks=mask)
            # BCELoss is not autocast-safe: compute it in fp32 outside the autocast region.
            loss = criterion(out.float(), y) / args.grad_accum
            scaler.scale(loss).backward()
            if (step + 1) % args.grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
            running += loss.item() * args.grad_accum
            if step % 50 == 0:
                bar.set_postfix(loss=f"{running / (step + 1):.4f}")

        val_loss, val_acc, preds, trues = evaluate(model, test_loader, criterion, device, amp_dtype)
        print(f"epoch {epoch + 1}: train_loss={running / len(train_loader):.4f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
        print(classification_report(trues, preds, target_names=["non-suicide", "suicide"], digits=4, zero_division=0))
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), args.out)
            print(f"saved best model to {args.out}")

    print(f"done. best val_acc={best_acc:.4f}")


if __name__ == "__main__":
    main()
