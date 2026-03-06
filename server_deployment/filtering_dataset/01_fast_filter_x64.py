#!/usr/bin/env python3
"""Filter Dataset-1 to keep ALL x64 binaries across ALL compilers using filename matching."""

import os
import shutil
from pathlib import Path
from collections import defaultdict

def main():
    dataset_root = Path("../Dataset-1")
    output_root = Path("../Dataset-1-filtered-x64")
    
    if not dataset_root.exists():
        print(f"Error: {dataset_root} not found.")
        return

    output_root.mkdir(exist_ok=True, parents=True)
    projects = [d.name for d in dataset_root.iterdir() if d.is_dir()]
    
    total_x64 = 0
    stats = defaultdict(lambda: defaultdict(int))
    
    print(f"Filtering x64 binaries from {dataset_root} to {output_root}")
    
    for project in sorted(projects):
        project_src = dataset_root / project
        project_dst = output_root / project
        project_dst.mkdir(exist_ok=True)
        
        copied = 0
        for src_file in project_src.iterdir():
            if not src_file.is_file():
                continue
                
            filename = src_file.name
            if filename.startswith("x64-"):
                dst_file = project_dst / filename
                if not dst_file.exists():
                    shutil.copy2(src_file, dst_file)
                
                parts = filename.split('-')
                if len(parts) >= 4:
                    compiler = f"{parts[1]}-{parts[2]}"
                    opt = parts[3].split('_')[0] if '_' in parts[3] else parts[3]
                    stats[project][f"{compiler}-{opt}"] += 1
                
                copied += 1
                
        print(f"{project}: found {copied} x64 binaries")
        total_x64 += copied

    print(f"\nTotal x64 binaries: {total_x64}")

if __name__ == "__main__":
    main()
