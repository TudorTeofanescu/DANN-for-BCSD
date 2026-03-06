#!/usr/bin/env python3
"""Create Train/Val/Test Splits by concatenating project files."""

from pathlib import Path

SPLITS = {
    "train": ["z3", "clamav", "curl"],
    "val": ["openssl"],
    "test": ["nmap", "unrar", "zlib"]
}

def main():
    src_dir = Path("./extracted_functions_clean")
    dst_dir = Path("../dataset_splits")
    dst_dir.mkdir(exist_ok=True, parents=True)
    
    total = 0
    
    for split_name, projects in SPLITS.items():
        output_file = dst_dir / f"{split_name}.jsonl"
        split_count = 0
        
        with open(output_file, 'w') as outfile:
            for project in projects:
                project_file = src_dir / f"{project}.jsonl"
                if not project_file.exists():
                    print(f"Warning: {project_file} not found")
                    continue
                    
                with open(project_file, 'r') as infile:
                    for line in infile:
                        outfile.write(line)
                        split_count += 1
                        
        print(f"{split_name}: {split_count} functions from {projects}")
        total += split_count

    print(f"\nTotal functions: {total}")

if __name__ == "__main__":
    main()
