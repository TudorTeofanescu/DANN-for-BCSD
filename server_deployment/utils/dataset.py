#!/usr/bin/env python3
"""Dataset loader for assembly MLM training. Lazy loads functions from JSONL."""

import json
import random
import torch
from torch.utils.data import Dataset, DataLoader


class AssemblyMLMDataset(Dataset):
    def __init__(self, jsonl_file, vocab, max_len=512, mask_prob=0.15):
        self.jsonl_file = jsonl_file
        self.max_len = max_len
        self.mask_prob = mask_prob
        self.vocab = vocab
        self.pad_id = vocab['<PAD>']
        self.unk_id = vocab['<UNK>']
        self.mask_id = vocab['<MASK>']
        self.cls_id = vocab['<CLS>']
        self.sep_id = vocab['<SEP>']

        # build index of line offsets for lazy loading
        self.line_offsets = []
        with open(jsonl_file, 'r') as f:
            offset = 0
            for line in f:
                if line.strip():
                    self.line_offsets.append(offset)
                offset += len(line.encode('utf-8'))
        print(f"indexed {len(self.line_offsets)} functions from {jsonl_file}")

    def _read_function(self, idx):
        with open(self.jsonl_file, 'r') as f:
            f.seek(self.line_offsets[idx])
            return json.loads(f.readline())

    def normalize_token(self, token):
        if '0x' in token: return '<NUM>'
        clean = token.strip('[]')
        if clean.startswith('-'):
            rest = clean[1:]
            if rest.replace('.', '').isdigit(): return '<NUM>'
        if clean.isdigit() and int(clean) > 9: return '<NUM>'
        return token

    def tokenize(self, assembly_tokens):
        token_ids = [self.cls_id]
        for token in assembly_tokens:
            token = self.normalize_token(token)
            token_ids.append(self.vocab.get(token, self.unk_id))
        if len(token_ids) > self.max_len - 1:
            token_ids = token_ids[:self.max_len - 1]
        token_ids.append(self.sep_id)
        return token_ids

    def apply_masking(self, token_ids):
        """15% mask rate: 80% [MASK], 10% random, 10% unchanged."""
        masked_ids = token_ids.copy()
        labels = [-100] * len(token_ids)
        for i in range(len(token_ids)):
            if token_ids[i] in [self.cls_id, self.sep_id, self.pad_id]:
                continue
            if random.random() < self.mask_prob:
                labels[i] = token_ids[i]
                r = random.random()
                if r < 0.8:
                    masked_ids[i] = self.mask_id
                elif r < 0.9:
                    masked_ids[i] = random.randint(0, len(self.vocab) - 1)
        return masked_ids, labels

    def __len__(self):
        return len(self.line_offsets)

    def __getitem__(self, idx):
        func = self._read_function(idx)
        token_ids = self.tokenize(func['assembly_tokens'])
        masked_ids, labels = self.apply_masking(token_ids)

        seq_len = len(masked_ids)
        attention_mask = [1] * seq_len
        if seq_len < self.max_len:
            pad_len = self.max_len - seq_len
            masked_ids += [self.pad_id] * pad_len
            attention_mask += [0] * pad_len
            labels += [-100] * pad_len

        return {
            'input_ids': torch.tensor(masked_ids, dtype=torch.long),
            'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
            'labels': torch.tensor(labels, dtype=torch.long),
            'opt_level': func['opt_level']
        }


def create_dataloader(jsonl_file, vocab, batch_size=32, max_len=512,
                      mask_prob=0.15, shuffle=True, num_workers=0):
    dataset = AssemblyMLMDataset(jsonl_file, vocab, max_len, mask_prob)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=True)
