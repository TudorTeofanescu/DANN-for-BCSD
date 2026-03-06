#!/usr/bin/env python3
"""Domain-adversarial fine-tuning on top of pretrained BERT baseline."""

import sys
sys.path.append('../model')
sys.path.append('../utils')

import torch
import torch.nn as nn
import torch.optim as optim
import json
import time
import math
from pathlib import Path
from bert_adversarial import create_bert_adversarial
from dataset import create_dataloader

OPT_LEVEL_MAP = {'O0': 0, 'O1': 1, 'O2': 2, 'O3': 3}


def train_epoch(model, loader, optimizer, mlm_criterion, domain_criterion, device, lambda_):
    model.train()
    total_mlm, total_domain = 0.0, 0.0
    correct, total = 0, 0

    for batch_idx, batch in enumerate(loader):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        opt_levels = torch.tensor([OPT_LEVEL_MAP[o] for o in batch['opt_level']]).to(device)

        mlm_logits, domain_logits = model(input_ids, attention_mask, lambda_=lambda_)

        mlm_loss = mlm_criterion(mlm_logits.view(-1, mlm_logits.size(-1)), labels.view(-1))
        domain_loss = domain_criterion(domain_logits, opt_levels)
        loss = mlm_loss + domain_loss

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_mlm += mlm_loss.item()
        total_domain += domain_loss.item()
        preds = domain_logits.argmax(dim=1)
        correct += (preds == opt_levels).sum().item()
        total += opt_levels.size(0)

        if batch_idx > 0 and batch_idx % 10000 == 0:
            print(f"  batch {batch_idx}/{len(loader)} mlm={total_mlm/(batch_idx+1):.4f} "
                  f"domain={total_domain/(batch_idx+1):.4f} acc={correct/total:.2%}")

    n = len(loader)
    return total_mlm/n, total_domain/n, correct/total


def validate(model, loader, mlm_criterion, domain_criterion, device, lambda_):
    model.eval()
    total_mlm, total_domain = 0.0, 0.0
    correct, total = 0, 0

    with torch.no_grad():
        for batch in loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            opt_levels = torch.tensor([OPT_LEVEL_MAP[o] for o in batch['opt_level']]).to(device)

            mlm_logits, domain_logits = model(input_ids, attention_mask, lambda_=lambda_)
            total_mlm += mlm_criterion(mlm_logits.view(-1, mlm_logits.size(-1)), labels.view(-1)).item()
            total_domain += domain_criterion(domain_logits, opt_levels).item()
            preds = domain_logits.argmax(dim=1)
            correct += (preds == opt_levels).sum().item()
            total += opt_levels.size(0)

    n = len(loader)
    return total_mlm/n, total_domain/n, correct/total


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"device: {device}")

    # paths
    train_file = "../../dataset_splits/train.jsonl"
    val_file = "../../dataset_splits/val.jsonl"
    vocab_file = "../../vocabulary_normalized/vocab.json"
    pretrained_path = "../../checkpoints_baseline/checkpoint_best.pt"
    checkpoint_dir = Path("../../checkpoints_adversarial")
    checkpoint_dir.mkdir(exist_ok=True, parents=True)

    # hyperparams
    batch_size = 32
    epochs = 5
    lr = 8e-5
    max_len = 512

    with open(vocab_file) as f:
        vocab = json.load(f)
    print(f"vocab size: {len(vocab)}")

    train_loader = create_dataloader(train_file, vocab, batch_size=batch_size, max_len=max_len, shuffle=True)
    val_loader = create_dataloader(val_file, vocab, batch_size=batch_size, max_len=max_len, shuffle=False)

    model = create_bert_adversarial(vocab_size=len(vocab), pretrained_path=pretrained_path,
                                     d_model=256, nhead=8, num_layers=4,
                                     dim_feedforward=1024, max_len=max_len)
    model = model.to(device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = optim.AdamW(model.parameters(), lr=lr)
    mlm_criterion = nn.CrossEntropyLoss(ignore_index=-100)
    domain_criterion = nn.CrossEntropyLoss()
    best_val_loss = float('inf')

    for epoch in range(epochs):
        t0 = time.time()

        # lambda schedule: 0.1 -> 1.0 linearly over epochs
        lambda_ = 0.1 + (epoch * 0.225)

        train_mlm, train_dom, train_acc = train_epoch(
            model, train_loader, optimizer, mlm_criterion, domain_criterion, device, lambda_)
        val_mlm, val_dom, val_acc = validate(
            model, val_loader, mlm_criterion, domain_criterion, device, lambda_)

        elapsed = time.time() - t0

        # best checkpoint uses regularized metric
        target_domain_loss = math.log(4)
        val_metric = val_mlm + 5.0 * abs(val_dom - target_domain_loss)
        is_best = val_metric < best_val_loss
        if is_best:
            best_val_loss = val_metric

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_loss': best_val_loss,
            'global_step': epoch * len(train_loader),
        }
        torch.save(checkpoint, checkpoint_dir / 'checkpoint_latest.pt')
        if is_best:
            torch.save(checkpoint, checkpoint_dir / 'checkpoint_best.pt')

        print(f"epoch {epoch+1}/{epochs}  lambda={lambda_:.3f}  "
              f"mlm={val_mlm:.4f}  domain={val_dom:.4f}  acc={val_acc:.2%}  "
              f"time={elapsed:.0f}s  best={is_best}")

    print(f"done. best val metric: {best_val_loss:.4f}")
    print(f"final domain acc: {val_acc:.2%} (target ~25%)")


if __name__ == "__main__":
    main()
