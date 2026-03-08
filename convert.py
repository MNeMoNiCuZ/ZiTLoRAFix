#!/usr/bin/env python3
"""
Mute and/or prune unsupported diffusion_model.layers.*.attention.* LoRA tensors
and save new safetensors files.
Supports config defaults with optional CLI overrides.
Both modes can be enabled to produce separate output files in a single run.
"""

from safetensors.torch import load_file, save_file
import torch
import os
import sys
import argparse
import json

# =========================
# HARDCODED DEFAULTS
# (overridden by config.json, then by CLI args)
# =========================
INPUT_DIR    = "input"
LIST_FILE    = "list.txt"
OUTPUT_DIR   = "output"
VERBOSE_KEYS = False

PROCESS_MUTE  = True
MUTE_PREFIX   = ""
MUTE_SUFFIX   = "_mute"

PROCESS_PRUNE = False
PRUNE_PREFIX  = ""
PRUNE_SUFFIX  = "_prune"

# =========================
# LOAD config.json (if present)
# =========================
CONFIG_FILE = "config.json"
if os.path.isfile(CONFIG_FILE):
    try:
        with open(CONFIG_FILE, "r", encoding="utf-8") as _f:
            _cfg = json.load(_f)
        INPUT_DIR    = _cfg.get("input_dir",    INPUT_DIR)
        LIST_FILE    = _cfg.get("list_file",    LIST_FILE)
        OUTPUT_DIR   = _cfg.get("output_dir",   OUTPUT_DIR)
        VERBOSE_KEYS = _cfg.get("verbose_keys", VERBOSE_KEYS)
        _mute         = _cfg.get("mute",  {})
        PROCESS_MUTE  = _mute.get("enabled", PROCESS_MUTE)
        MUTE_PREFIX   = _mute.get("prefix",  MUTE_PREFIX)
        MUTE_SUFFIX   = _mute.get("suffix",  MUTE_SUFFIX)
        _prune         = _cfg.get("prune", {})
        PROCESS_PRUNE  = _prune.get("enabled", PROCESS_PRUNE)
        PRUNE_PREFIX   = _prune.get("prefix",  PRUNE_PREFIX)
        PRUNE_SUFFIX   = _prune.get("suffix",  PRUNE_SUFFIX)
        print(f"DEBUG: Loaded config from {CONFIG_FILE}")
    except Exception as _e:
        print(f"WARNING: Failed to load {CONFIG_FILE}: {_e}. Using hardcoded defaults.")
else:
    print(f"DEBUG: No {CONFIG_FILE} found, using hardcoded defaults")

# =========================
# OPTIONAL CLI OVERRIDES
# =========================
parser = argparse.ArgumentParser(
    description=(
        "Fix LoRA safetensors files by muting or pruning unsupported\n"
        "diffusion_model.layers.*.attention.* tensors.\n"
        "\n"
        "Settings are loaded from config.json (if present), then overridden\n"
        "by any CLI arguments provided here.\n"
        "\n"
        "Both --mute and --prune can be active at once; each produces its own\n"
        "output file per input using its own prefix/suffix."
    ),
    formatter_class=argparse.RawDescriptionHelpFormatter,
)

parser.add_argument(
    "--config", default=None, metavar="PATH",
    help="Path to a JSON config file (default: config.json next to script)"
)
parser.add_argument(
    "--list-file", default=None, metavar="PATH",
    help="Text file with one input .safetensors path per line"
)
parser.add_argument(
    "--input-dir", default=None, metavar="DIR",
    help="Directory to scan for .safetensors files (used when list file is absent/empty)"
)
parser.add_argument(
    "--output-dir", default=None, metavar="DIR",
    help="Directory to write all output files (default: same directory as each input)"
)
parser.add_argument(
    "--verbose-keys", action="store_true",
    help="Print every tensor key as it is processed"
)

mute_group = parser.add_argument_group("mute mode (zero out targeted tensors)")
mute_group.add_argument(
    "--mute", action=argparse.BooleanOptionalAction, default=None,
    help="Enable or disable mute mode (--mute / --no-mute)"
)
mute_group.add_argument(
    "--mute-prefix", default=None, metavar="STR",
    help="Filename prefix for mute output files (e.g. 'fixed_')"
)
mute_group.add_argument(
    "--mute-suffix", default=None, metavar="STR",
    help="Filename suffix for mute output files (e.g. '_mute')"
)

prune_group = parser.add_argument_group("prune mode (drop targeted tensors entirely)")
prune_group.add_argument(
    "--prune", action=argparse.BooleanOptionalAction, default=None,
    help="Enable or disable prune mode (--prune / --no-prune)"
)
prune_group.add_argument(
    "--prune-prefix", default=None, metavar="STR",
    help="Filename prefix for prune output files (e.g. 'fixed_')"
)
prune_group.add_argument(
    "--prune-suffix", default=None, metavar="STR",
    help="Filename suffix for prune output files (e.g. '_prune')"
)

args = parser.parse_args()

# --config overrides the default config.json path
if args.config is not None and os.path.isfile(args.config):
    try:
        with open(args.config, "r", encoding="utf-8") as _f:
            _cfg = json.load(_f)
        INPUT_DIR    = _cfg.get("input_dir",    INPUT_DIR)
        LIST_FILE    = _cfg.get("list_file",    LIST_FILE)
        OUTPUT_DIR   = _cfg.get("output_dir",   OUTPUT_DIR)
        VERBOSE_KEYS = _cfg.get("verbose_keys", VERBOSE_KEYS)
        _mute         = _cfg.get("mute",  {})
        PROCESS_MUTE  = _mute.get("enabled", PROCESS_MUTE)
        MUTE_PREFIX   = _mute.get("prefix",  MUTE_PREFIX)
        MUTE_SUFFIX   = _mute.get("suffix",  MUTE_SUFFIX)
        _prune         = _cfg.get("prune", {})
        PROCESS_PRUNE  = _prune.get("enabled", PROCESS_PRUNE)
        PRUNE_PREFIX   = _prune.get("prefix",  PRUNE_PREFIX)
        PRUNE_SUFFIX   = _prune.get("suffix",  PRUNE_SUFFIX)
        print(f"DEBUG: Loaded config from {args.config}")
    except Exception as _e:
        print(f"WARNING: Failed to load {args.config}: {_e}")

# CLI args take final precedence
list_file      = args.list_file    if args.list_file    is not None else LIST_FILE
input_dir_cfg  = args.input_dir    if args.input_dir    is not None else INPUT_DIR
output_dir_cfg = args.output_dir   if args.output_dir   is not None else OUTPUT_DIR
verbose_keys   = args.verbose_keys if args.verbose_keys else VERBOSE_KEYS

process_mute   = args.mute         if args.mute         is not None else PROCESS_MUTE
mute_prefix    = args.mute_prefix  if args.mute_prefix  is not None else MUTE_PREFIX
mute_suffix    = args.mute_suffix  if args.mute_suffix  is not None else MUTE_SUFFIX

process_prune  = args.prune        if args.prune        is not None else PROCESS_PRUNE
prune_prefix   = args.prune_prefix if args.prune_prefix is not None else PRUNE_PREFIX
prune_suffix   = args.prune_suffix if args.prune_suffix is not None else PRUNE_SUFFIX

print("DEBUG: Effective configuration")
print(f"DEBUG: list_file     = {list_file}")
print(f"DEBUG: input_dir     = {input_dir_cfg}")
print(f"DEBUG: output_dir    = {output_dir_cfg}")
print(f"DEBUG: verbose_keys  = {verbose_keys}")
print(f"DEBUG: process_mute  = {process_mute}  | prefix={mute_prefix!r}  suffix={mute_suffix!r}")
print(f"DEBUG: process_prune = {process_prune} | prefix={prune_prefix!r} suffix={prune_suffix!r}")

# =========================
# VALIDATE OUTPUT DIR
# =========================
use_custom_output_dir = False
final_output_dir = None

if output_dir_cfg:
    final_output_dir = os.path.abspath(output_dir_cfg)
    print(f"DEBUG: OUTPUT_DIR resolved to {final_output_dir}")
    try:
        os.makedirs(final_output_dir, exist_ok=True)
        use_custom_output_dir = True
        print("DEBUG: OUTPUT_DIR is valid and ready")
    except Exception as e:
        print(f"ERROR: Failed to prepare OUTPUT_DIR: {e}")
        print("DEBUG: Falling back to input file directories")

# =========================
# LOAD PATH LIST
# =========================
paths = []

print(f"DEBUG: Attempting to load list file: {list_file}")

if os.path.isfile(list_file):
    print("DEBUG: List file exists")
    with open(list_file, "r", encoding="utf-8") as f:
        paths = [line.strip() for line in f if line.strip()]
    print(f"DEBUG: Paths loaded from list file: {len(paths)}")
else:
    print("DEBUG: List file not found")

# =========================
# FALLBACK TO INPUT DIR
# =========================
if not paths:
    print("DEBUG: List file empty or unused, scanning input directory")
    input_dir = os.path.abspath(input_dir_cfg)
    print(f"DEBUG: Using input directory: {input_dir}")

    if not os.path.isdir(input_dir):
        print(f"ERROR: Input directory does not exist: {input_dir}")
        sys.exit(1)
    else:
        print("DEBUG: Input directory exists")

    for root, _, files in os.walk(input_dir):
        for name in files:
            if name.lower().endswith(".safetensors"):
                full_path = os.path.join(root, name)
                paths.append(full_path)
                print(f"DEBUG: Found safetensors file: {full_path}")

    print(f"DEBUG: Total files discovered: {len(paths)}")

if not paths:
    print("ERROR: No safetensors files to process")
    sys.exit(1)

# =========================
# TARGET RULE
# =========================
def should_target(key: str) -> bool:
    return (
        key.startswith("diffusion_model.layers.")
        and ".attention." in key
        and (
            key.endswith(".lora_A.weight")
            or key.endswith(".lora_B.weight")
        )
    )

# =========================
# BUILD ACTIVE MODE LIST
# =========================
modes_to_run = []
if process_mute:
    modes_to_run.append(("mute",  mute_prefix,  mute_suffix))
if process_prune:
    modes_to_run.append(("prune", prune_prefix, prune_suffix))

if not modes_to_run:
    print("ERROR: No modes enabled. Set PROCESS_MUTE and/or PROCESS_PRUNE to True.")
    sys.exit(1)

print(f"DEBUG: Active modes: {[m[0] for m in modes_to_run]}")

# =========================
# PROCESS FILES
# =========================
total_files = len(paths)
print(f"DEBUG: Starting processing of {total_files} files")

for idx, INPUT_LORA in enumerate(paths, start=1):
    print("\n===================================")
    print(f"Processing [{idx}/{total_files}]: {INPUT_LORA}")

    if not os.path.isfile(INPUT_LORA):
        print(f"ERROR: File not found: {INPUT_LORA}")
        continue
    else:
        print("DEBUG: File exists")

    in_dir, filename = os.path.split(INPUT_LORA)
    name, ext = os.path.splitext(filename)

    out_dir = final_output_dir if use_custom_output_dir else in_dir
    print(f"DEBUG: Using output directory: {out_dir}")

    print(f"Loading: {INPUT_LORA}")
    state = load_file(INPUT_LORA)
    print(f"DEBUG: Loaded tensors: {len(state)}")

    # Pre-collect targeted keys once per file (shared across modes)
    targeted_keys = {key for key in state if should_target(key)}

    for mode, prefix, suffix in modes_to_run:
        OUTPUT_LORA = os.path.join(out_dir, f"{prefix}{name}{suffix}{ext}")
        print(f"\n--- Mode: {mode} ---")
        print(f"DEBUG: Output path: {OUTPUT_LORA}")

        new_state = {}
        changed_keys = []

        for key, tensor in state.items():
            if key in targeted_keys:
                changed_keys.append(key)
                if mode == "prune":
                    if verbose_keys:
                        print(f"DEBUG: Pruned key: {key}")
                    continue
                new_state[key] = torch.zeros_like(tensor)
                if verbose_keys:
                    print(f"DEBUG: Muted key: {key}")
            else:
                new_state[key] = tensor
                if verbose_keys:
                    print(f"DEBUG: Kept key: {key}")

        print(f"Saving: {OUTPUT_LORA}")
        save_file(new_state, OUTPUT_LORA)
        print("DEBUG: Save completed")

        action_word = "Pruned" if mode == "prune" else "Muted"
        print("-----------------------------------")
        print(f"Total tensors : {len(state)}")
        print(f"Output tensors: {len(new_state)}")
        print(f"{action_word} tensors: {len(changed_keys)}")

        if changed_keys:
            print(f"{action_word} keys:")
            for k in changed_keys:
                print(" -", k)
        else:
            print(f"DEBUG: No keys {action_word.lower()}")

print("\nDEBUG: All files processed")
