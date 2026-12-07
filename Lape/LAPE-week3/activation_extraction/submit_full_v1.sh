#!/bin/bash
# Run from LAPE实验/02_激活提取. Each invocation creates and submits a NEW experiment.
set -euo pipefail
PROJECT='/rds/projects/l/laurefaa-clas-semeval2027/CLaS-SemEval-2027'
STAGE="$PROJECT/LAPE实验/02_激活提取"
cd "$STAGE"
test -f extract_full_v1.py
test -f full_v1.sbatch
test -f "$PROJECT/LAPE实验/01_数据准备/prepared-edMiVu/input_manifest.json"
command -v sbatch >/dev/null
export LAPE_RUN_DIR
LAPE_RUN_DIR=$(mktemp -d "$STAGE/full-v1-XXXXXX")
# Freeze these NEW LAPE scripts for all queued tasks; original project files stay in place.
cp -- extract_full_v1.py full_v1.sbatch "$LAPE_RUN_DIR/"
export LAPE_RESUME=0
JOB=$(sbatch --parsable --export=ALL "$LAPE_RUN_DIR/full_v1.sbatch")
printf '%s\n' "$JOB" > "$LAPE_RUN_DIR/job_id.txt"
printf 'Submitted array job: %s\nRun directory: %s\n' "$JOB" "$LAPE_RUN_DIR"
