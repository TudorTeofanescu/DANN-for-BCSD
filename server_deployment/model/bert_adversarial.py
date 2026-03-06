#!/usr/bin/env python3
"""Domain-adversarial BERT with gradient reversal for optimization-invariant embeddings."""

import torch
import torch.nn as nn
import math
from bert_baseline import BERTBaseline


class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_ * grad_output, None


class BERTAdversarial(nn.Module):
    def __init__(self, vocab_size, num_opt_levels=4, d_model=256, nhead=8,
                 num_layers=4, dim_feedforward=1024, dropout=0.1, max_len=512):
        super().__init__()
        self.bert = BERTBaseline(vocab_size, d_model, nhead, num_layers,
                                  dim_feedforward, dropout, max_len)

        # domain classifier: CLS embedding -> optimization level
        self.domain_classifier = nn.Sequential(
            nn.Linear(d_model, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, num_opt_levels)
        )
        for module in self.domain_classifier:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, input_ids, attention_mask=None, lambda_=1.0):
        mlm_logits = self.bert(input_ids, attention_mask)
        cls_emb, _ = self.bert.get_embeddings(input_ids, attention_mask)

        # gradient reversal: identity forward, negate+scale backward
        reversed_emb = GradientReversalFunction.apply(cls_emb, lambda_)
        domain_logits = self.domain_classifier(reversed_emb)

        return mlm_logits, domain_logits

    def get_embeddings(self, input_ids, attention_mask=None):
        return self.bert.get_embeddings(input_ids, attention_mask)

    def load_baseline_weights(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        state_dict = checkpoint.get('model_state_dict', checkpoint)
        self.bert.load_state_dict(state_dict)
        print(f"loaded baseline weights from {checkpoint_path}")


def get_lambda_schedule(epoch, max_epochs, gamma=10.0):
    p = epoch / max_epochs
    return 2.0 / (1.0 + math.exp(-gamma * p)) - 1.0


def create_bert_adversarial(vocab_size, pretrained_path=None, **kwargs):
    model = BERTAdversarial(vocab_size, **kwargs)
    if pretrained_path is not None:
        model.load_baseline_weights(pretrained_path)
    return model
