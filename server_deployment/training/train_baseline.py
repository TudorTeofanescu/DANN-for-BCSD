#!/usr/bin/env python3
"""Train BERT baseline with MLM on disassembled binary functions."""

import sys
sys.path.append('../model')
sys.path.append('../utils')

import torch
import torch.nn as nn
import torch.optim as optim
import json
import time
from pathlib import Path
from bert_baseline import create_bert_baseline
from dataset import create_dataloader


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for batch_idx, batch in enumerate(loader):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        logits = model(input_ids, attention_mask)
        loss = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()

        if batch_idx > 0 and batch_idx % 10000 == 0:
            print(f"  batch {batch_idx}/{len(loader)} loss={total_loss/(batch_idx+1):.4f}")

    return total_loss / len(loader)


def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for batch in loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            logits = model(input_ids, attention_mask)
            loss = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
            total_loss += loss.item()
    return total_loss / len(loader)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"device: {device}")

    train_file = "../../dataset_splits/train.jsonl"
    val_file = "../../dataset_splits/val.jsonl"
    vocab_file = "../../vocabulary_normalized/vocab.json"
    checkpoint_dir = Path("../../checkpoints_baseline")
    checkpoint_dir.mkdir(exist_ok=True, parents=True)

    batch_size = 32
    epochs = 10
    lr = 1e-4
    max_len = 512

    with open(vocab_file) as f:
        vocab = json.load(f)
    print(f"vocab size: {len(vocab)}")

    train_loader = create_dataloader(train_file, vocab, batch_size=batch_size, max_len=max_len, shuffle=True)
    val_loader = create_dataloader(val_file, vocab, batch_size=batch_size, max_len=max_len, shuffle=False)

    model = create_bert_baseline(vocab_size=len(vocab), d_model=256, nhead=8, num_layers=4,
                                  dim_feedforward=1024, max_len=max_len)
    model = model.to(device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    best_val_loss = float('inf')

    for epoch in range(epochs):
        t0 = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = validate(model, val_loader, criterion, device)
        elapsed = time.time() - t0

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_loss': best_val_loss,
        }
        torch.save(checkpoint, checkpoint_dir / 'checkpoint_latest.pt')
        if is_best:
            torch.save(checkpoint, checkpoint_dir / 'checkpoint_best.pt')

        print(f"epoch {epoch+1}/{epochs}  train={train_loss:.4f}  val={val_loss:.4f}  "
              f"time={elapsed:.0f}s  best={is_best}")

    print(f"done. best val loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
