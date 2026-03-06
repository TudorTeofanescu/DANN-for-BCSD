#!/usr/bin/env python3
"""Filtered recall@k evaluation — candidates restricted to same project+compiler."""

import sys
sys.path.append('../model')
sys.path.append('../utils')

import torch
import json
import numpy as np
from pathlib import Path
from collections import defaultdict
from bert_adversarial import create_bert_adversarial
from bert_baseline import BERTBaseline


def normalize_token(token):
    has_bracket = token.endswith(']')
    if token.startswith('0x') and has_bracket: return '<OFF>]'
    if token.startswith('0x'): return '<HEX>'
    if token.startswith('-'): return '<NEG>]' if has_bracket else '<NEG>'
    clean = token.rstrip(']')
    if clean.isdigit() and int(clean) > 9: return '<NUM>]' if has_bracket else '<NUM>'
    return token


def tokenize(assembly_tokens, vocab, max_len=512):
    token_ids = [vocab['<CLS>']]
    for token in assembly_tokens:
        token = normalize_token(token)
        token_ids.append(vocab.get(token, vocab['<UNK>']))
    if len(token_ids) > max_len - 1:
        token_ids = token_ids[:max_len - 1]
    token_ids.append(vocab['<SEP>'])

    seq_len = len(token_ids)
    attention_mask = [1] * seq_len
    if seq_len < max_len:
        token_ids += [vocab['<PAD>']] * (max_len - seq_len)
        attention_mask += [0] * (max_len - seq_len)

    return torch.tensor(token_ids, dtype=torch.long), torch.tensor(attention_mask, dtype=torch.long)


def get_embeddings(model, functions, vocab, device, batch_size=64):
    model.eval()
    embeddings = []
    for i in range(0, len(functions), batch_size):
        batch = functions[i:i+batch_size]
        input_ids, masks = [], []
        for func in batch:
            ids, mask = tokenize(func['assembly_tokens'], vocab)
            input_ids.append(ids)
            masks.append(mask)

        input_ids = torch.stack(input_ids).to(device)
        masks = torch.stack(masks).to(device)
        with torch.no_grad():
            cls_emb, _ = model.get_embeddings(input_ids, masks)
        embeddings.append(cls_emb.cpu().numpy())

        if (i // batch_size + 1) % 100 == 0:
            print(f"  embedded {i+batch_size}/{len(functions)}")

    return np.vstack(embeddings)


def find_groups(functions):
    groups = defaultdict(list)
    metadata = []
    for idx, func in enumerate(functions):
        name = func.get('function_name', f'func_{idx}')
        project = func.get('project', '')
        binary = func.get('binary', '')
        parts = binary.split('-')
        compiler = f"{parts[1]}-{parts[2]}" if len(parts) >= 3 else 'unknown'
        groups[(project, compiler, name)].append(idx)
        metadata.append((project, compiler))

    multi = {k: v for k, v in groups.items() if len(v) > 1}
    return multi, metadata


def compute_metrics_filtered(embeddings, groups, metadata, k_values=[1, 5, 10, 20]):
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    emb_norm = embeddings / (norms + 1e-8)

    recalls = {k: [] for k in k_values}
    ndcgs = []
    compiler_recalls = defaultdict(lambda: {k: [] for k in k_values})
    compiler_ndcgs = defaultdict(list)

    # build index: (project, compiler) -> list of function indices
    pc_index = defaultdict(list)
    for idx, (proj, comp) in enumerate(metadata):
        pc_index[(proj, comp)].append(idx)

    # organize queries by (project, compiler)
    queries_by_pc = defaultdict(list)
    for (project, compiler, func_name), indices in groups.items():
        for query_idx in indices:
            gt = set(indices) - {query_idx}
            if gt:
                queries_by_pc[(project, compiler)].append((query_idx, gt))

    total = sum(len(v) for v in queries_by_pc.values())
    processed = 0

    for (project, compiler), queries in queries_by_pc.items():
        candidate_indices = pc_index[(project, compiler)]
        candidate_embs = emb_norm[candidate_indices]

        for query_idx, ground_truth in queries:
            query_emb = emb_norm[query_idx]
            similarities = candidate_embs @ query_emb

            sorted_local = np.argsort(-similarities)
            sorted_global = [candidate_indices[i] for i in sorted_local
                             if candidate_indices[i] != query_idx]

            # NDCG
            ranks = []
            for pos, idx in enumerate(sorted_global):
                if idx in ground_truth:
                    ranks.append(pos)
                if len(ranks) == len(ground_truth):
                    break
            dcg = sum(1.0 / np.log2(r + 2) for r in ranks)
            idcg = sum(1.0 / np.log2(j + 2) for j in range(len(ground_truth)))
            ndcg = dcg / idcg if idcg > 0 else 0.0
            ndcgs.append(ndcg)
            compiler_ndcgs[compiler].append(ndcg)

            # Recall@k
            for k in k_values:
                hit = 1 if len(set(sorted_global[:k]) & ground_truth) > 0 else 0
                recalls[k].append(hit)
                compiler_recalls[compiler][k].append(hit)

        processed += len(queries)
        print(f"  {project}-{compiler}: {len(queries)} queries ({processed}/{total})")

    # print results
    print(f"\n{'COMPILER':<20} {'QUERIES':<8} {'R@1':<8} {'R@5':<8} {'R@10':<8} {'R@20':<8} {'NDCG':<8}")
    print("-" * 80)
    for compiler in sorted(compiler_recalls.keys()):
        stats = compiler_recalls[compiler]
        n = len(stats[k_values[0]])
        r = {k: np.mean(stats[k]) for k in k_values}
        ndcg = np.mean(compiler_ndcgs[compiler])
        print(f"{compiler:<20} {n:<8} {r[1]:.4f}   {r[5]:.4f}   {r[10]:.4f}   {r[20]:.4f}   {ndcg:.4f}")

    avg_recalls = {k: np.mean(v) for k, v in recalls.items()}
    avg_ndcg = np.mean(ndcgs)
    print("-" * 80)
    print(f"{'OVERALL':<20} {len(ndcgs):<8} {avg_recalls[1]:.4f}   {avg_recalls[5]:.4f}   "
          f"{avg_recalls[10]:.4f}   {avg_recalls[20]:.4f}   {avg_ndcg:.4f}")
    return avg_recalls, avg_ndcg


def load_model(checkpoint_path, vocab_size, model_type, device):
    if model_type == 'adversarial':
        model = create_bert_adversarial(vocab_size=vocab_size, d_model=256, nhead=8,
                                         num_layers=4, dim_feedforward=1024, max_len=512)
    else:
        model = BERTBaseline(vocab_size=vocab_size, d_model=256, nhead=8,
                              num_layers=4, dim_feedforward=1024, max_len=512)
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint.get('model_state_dict', checkpoint))
    return model.to(device)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    vocab_file = "../../vocabulary_normalized/vocab.json"
    eval_file = "../../dataset_splits/test.jsonl"

    with open(vocab_file) as f:
        vocab = json.load(f)

    functions = []
    with open(eval_file) as f:
        for line in f:
            if line.strip():
                functions.append(json.loads(line))
    print(f"loaded {len(functions)} functions")

    groups, metadata = find_groups(functions)
    print(f"found {len(groups)} function groups")

    # evaluate baseline
    baseline_path = "../../checkpoints_baseline/checkpoint_best.pt"
    if Path(baseline_path).exists():
        print("\n=== BASELINE (filtered) ===")
        model = load_model(baseline_path, len(vocab), 'baseline', device)
        embeddings = get_embeddings(model, functions, vocab, device)
        compute_metrics_filtered(embeddings, groups, metadata)

    # evaluate adversarial
    adversarial_path = "../../checkpoints_adversarial/checkpoint_latest.pt"
    if Path(adversarial_path).exists():
        print("\n=== ADVERSARIAL (filtered) ===")
        model = load_model(adversarial_path, len(vocab), 'adversarial', device)
        embeddings = get_embeddings(model, functions, vocab, device)
        compute_metrics_filtered(embeddings, groups, metadata)


if __name__ == "__main__":
    main()
