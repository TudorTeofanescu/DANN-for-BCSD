#!/usr/bin/env python3
"""Extract all functions from filtered x64 binaries using angr."""

import angr
import json
import re
from pathlib import Path
import logging

logging.getLogger('angr').setLevel(logging.ERROR)

def clean_function_name(name):
    name = re.sub(r'@@.*$', '', name)
    return re.sub(r'@plt$', '', name)

def parse_opt_level(filename):
    match = re.search(r'-O([0-3])_', filename)
    return int(match.group(1)) if match else None

def extract_functions(binary_path, project_name):
    functions = []
    try:
        proj = angr.Project(str(binary_path), auto_load_libs=False, load_debug_info=False)
        cfg = proj.analyses.CFGFast(resolve_indirect_jumps=False)
        opt_level = parse_opt_level(binary_path.name)

        for func_addr, func in cfg.kb.functions.items():
            tokens = []
            try:
                for block in func.blocks:
                    for insn in block.capstone.insns:
                        tokens.append(insn.mnemonic)
                        if insn.op_str:
                            tokens.extend(insn.op_str.replace(',', ' ').split())
            except Exception:
                pass
                
            if tokens:
                functions.append({
                    "function_name": clean_function_name(func.name),
                    "project": project_name,
                    "binary": binary_path.name,
                    "opt_level": opt_level,
                    "address": hex(func.addr),
                    "size_bytes": func.size,
                    "num_blocks": len(list(func.blocks)),
                    "num_instructions": len(tokens),
                    "assembly_tokens": tokens
                })
    except Exception as e:
        print(f"Error on {binary_path.name}: {e}")
        
    return functions

def main():
    filtered_root = Path("../Dataset-1-filtered-x64")
    output_dir = Path("./extracted_functions")
    output_dir.mkdir(exist_ok=True, parents=True)

    if not filtered_root.exists():
        print(f"Error: {filtered_root} not found.")
        return

    projects = sorted([d.name for d in filtered_root.iterdir() if d.is_dir()])
    total = 0

    for project in projects:
        project_dir = filtered_root / project
        project_funcs = []
        
        print(f"Processing {project}...")
        for binary_path in sorted(project_dir.iterdir()):
            if binary_path.is_file():
                project_funcs.extend(extract_functions(binary_path, project))
                
        output_file = output_dir / f"{project}.jsonl"
        with open(output_file, 'w') as f:
            for func in project_funcs:
                f.write(json.dumps(func) + "\n")
                
        print(f"Saved {len(project_funcs)} functions to {output_file.name}")
        total += len(project_funcs)

    print(f"\nTotal extraction complete: {total} functions.")

if __name__ == "__main__":
    main()
