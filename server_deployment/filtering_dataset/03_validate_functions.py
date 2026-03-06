#!/usr/bin/env python3
"""Validate and Clean Extracted Functions."""

import json
from pathlib import Path

def is_valid(func):
    req = ['function_name', 'project', 'binary', 'opt_level', 'assembly_tokens']
    if any(k not in func for k in req): return False
    if func['opt_level'] not in [0, 1, 2, 3]: return False
    if not func['function_name'] or func['function_name'].startswith('sub_'): return False
    if not func['assembly_tokens']: return False
    return True

def main():
    src_dir = Path("./extracted_functions")
    dst_dir = Path("./extracted_functions_clean")
    dst_dir.mkdir(exist_ok=True, parents=True)
    
    if not src_dir.exists():
        print(f"Error: {src_dir} not found.")
        return

    total_valid = 0
    total_filtered = 0

    for jsonl_file in sorted(src_dir.glob("*.jsonl")):
        output_file = dst_dir / jsonl_file.name
        valid_count = 0
        filtered_count = 0
        
        with open(jsonl_file, 'r') as infile, open(output_file, 'w') as outfile:
            for line in infile:
                if not line.strip(): continue
                
                func = json.loads(line)
                if is_valid(func):
                    outfile.write(line)
                    valid_count += 1
                else:
                    filtered_count += 1
                    
        print(f"{jsonl_file.stem}: {valid_count} valid, {filtered_count} filtered")
        total_valid += valid_count
        total_filtered += filtered_count

    print(f"\nTotal valid: {total_valid}")
    print(f"Total filtered out: {total_filtered}")

if __name__ == "__main__":
    main()
