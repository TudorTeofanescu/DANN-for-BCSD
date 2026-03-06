#!/usr/bin/env python3
"""
Build normalized assembly vocabulary from training set (JSONL format).
Streams data to handle large datasets without loading entire file into memory.
"""
import json
from pathlib import Path
from collections import Counter
import argparse

SPECIAL_TOKENS = {"<PAD>": 0, "<UNK>": 1, "<MASK>": 2, "<CLS>": 3, "<SEP>": 4}

def normalize_token(token):
    """
    Normalize all numeric values to <NUM>.
    Keeps: instructions, registers, operators, brackets
    Normalizes: hex values, negative numbers, decimals
    
    Clean and simple approach used by jTrans/UniASM papers.
    """
    # Any token containing hex → <NUM>
    if '0x' in token:
        return '<NUM>'
    
    # Strip brackets to check the core value
    clean = token.strip('[]')
    
    # Negative numbers → <NUM>
    if clean.startswith('-'):
        rest = clean[1:]
        if rest.replace('.', '').isdigit() or rest.startswith('0x'):
            return '<NUM>'
    
    # Large decimal numbers (> 9) → <NUM>
    if clean.isdigit() and int(clean) > 9:
        return '<NUM>'
    
    # Keep everything else (instructions, registers, operators)
    return token

def count_lines(filepath):
    """Count lines in file for progress reporting."""
    count = 0
    with open(filepath, 'r') as f:
        for _ in f:
            count += 1
    return count

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-file", default="../../dataset_splits/train.jsonl",
                        help="Training JSONL file (one JSON per line)")
    parser.add_argument("--output-dir", default="../../vocabulary_normalized")
    parser.add_argument("--vocab-size", type=int, default=1500)
    args = parser.parse_args()

    print("=" * 70, flush=True)
    print("BUILDING NORMALIZED ASSEMBLY VOCABULARY", flush=True)
    print("=" * 70, flush=True)
    print(f"Input: {args.train_file}", flush=True)
    print(f"Output: {args.output_dir}/", flush=True)
    print(f"Vocab size: {args.vocab_size}", flush=True)
    print(f"Special tokens: {list(SPECIAL_TOKENS.keys())}", flush=True)

    # Count lines for progress
    print(f"\nCounting functions in {args.train_file}...", flush=True)
    total_functions = count_lines(args.train_file)
    print(f"Found {total_functions:,} functions", flush=True)

    # Stream through file and normalize tokens
    print("\nExtracting and normalizing tokens (streaming)...", flush=True)
    all_tokens = []
    stats = {'<NUM>': 0, 'kept': 0}

    with open(args.train_file, 'r') as f:
        for idx, line in enumerate(f, 1):
            if not line.strip():
                continue
            
            func = json.loads(line)
            for token in func['assembly_tokens']:
                normalized = normalize_token(token)
                all_tokens.append(normalized)
                if normalized == '<NUM>':
                    stats['<NUM>'] += 1
                else:
                    stats['kept'] += 1
            
            if idx % 500000 == 0:
                print(f"  Processed {idx:,}/{total_functions:,} functions...", flush=True)

    print(f"Extracted {len(all_tokens):,} total tokens", flush=True)
    print(f"\nNormalization stats:", flush=True)
    print(f"  Numeric → <NUM>:  {stats['<NUM>']:,} ({stats['<NUM>']/len(all_tokens)*100:.1f}%)", flush=True)
    print(f"  Kept as-is:       {stats['kept']:,} ({stats['kept']/len(all_tokens)*100:.1f}%)", flush=True)

    print(f"\nBuilding vocabulary...", flush=True)
    token_counts = Counter(all_tokens)
    print(f"Found {len(token_counts):,} unique tokens", flush=True)

    num_regular = args.vocab_size - len(SPECIAL_TOKENS)
    most_common = token_counts.most_common(num_regular)

    vocab = SPECIAL_TOKENS.copy()
    for idx, (token, count) in enumerate(most_common, start=len(SPECIAL_TOKENS)):
        vocab[token] = idx

    print(f"Built vocabulary with {len(vocab)} tokens", flush=True)

    # Coverage analysis
    covered = sum(c for t, c in most_common if t in vocab)
    coverage = covered / len(all_tokens) * 100

    print("\n" + "=" * 70, flush=True)
    print("VOCABULARY ANALYSIS", flush=True)
    print("=" * 70, flush=True)
    print(f"Total tokens: {len(all_tokens):,}", flush=True)
    print(f"Unique tokens: {len(token_counts):,}", flush=True)
    print(f"Vocab size: {len(vocab)}", flush=True)
    print(f"Coverage: {coverage:.2f}%", flush=True)
    print(f"Unknown rate: {100-coverage:.2f}%", flush=True)

    print("\n" + "-" * 70, flush=True)
    print("Top 20 most common tokens:", flush=True)
    print("-" * 70, flush=True)
    print(f"{'Rank':<6} {'Token':<20} {'Count':>12} {'%':>8}", flush=True)
    print("-" * 70, flush=True)
    for rank, (token, count) in enumerate(most_common[:20], 1):
        print(f"{rank:<6} {token:<20} {count:>12,} {count/len(all_tokens)*100:>7.2f}%", flush=True)

    # Save
    print("\n" + "=" * 70, flush=True)
    print("SAVING VOCABULARY", flush=True)
    print("=" * 70, flush=True)
    Path(args.output_dir).mkdir(exist_ok=True, parents=True)

    vocab_file = Path(args.output_dir) / "vocab.json"
    with open(vocab_file, 'w') as f:
        json.dump(vocab, f, indent=2)
    print(f"Saved vocab.json: {len(vocab)} tokens", flush=True)

    id2token = {v: k for k, v in vocab.items()}
    with open(Path(args.output_dir) / "id2token.json", 'w') as f:
        json.dump(id2token, f, indent=2)
    print(f"Saved id2token.json", flush=True)

    with open(Path(args.output_dir) / "token_frequencies.json", 'w') as f:
        json.dump(dict(most_common), f, indent=2)
    print(f"Saved token_frequencies.json", flush=True)

    print("\n" + "=" * 70, flush=True)
    print("DONE - Ready for BERT training!", flush=True)
    print("=" * 70, flush=True)
