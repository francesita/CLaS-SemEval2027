#!/bin/bash
#SBATCH --job-name=lape-calc
#SBATCH --account=laurefaa-clas-semeval2027
#SBATCH --qos=bbshort
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --chdir=/rds/projects/l/laurefaa-clas-semeval2027/CLaS-SemEval-2027/LAPE实验/03_LAPE计算
#SBATCH --output=/rds/projects/l/laurefaa-clas-semeval2027/CLaS-SemEval-2027/LAPE实验/logs/lape-%j.out
#SBATCH --error=/rds/projects/l/laurefaa-clas-semeval2027/CLaS-SemEval-2027/LAPE实验/logs/lape-%j.err
set -eo pipefail
module purge
module load bluebear
module load bear-apps/2024a/live
module load Python/3.12.3-GCCcore-13.3.0
source /rds/projects/l/laurefaa-clas-semeval2027/clas-model-venv/bin/activate
set -u
PROJECT='/rds/projects/l/laurefaa-clas-semeval2027/CLaS-SemEval-2027'
LAPE="$PROJECT/LAPE实验"
RUNTIME=$(mktemp -d "$LAPE/logs/runtime-lape-${SLURM_JOB_ID}-XXXXXX")
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TMPDIR="$RUNTIME/tmp"
export XDG_CACHE_HOME="$RUNTIME/cache"
export HF_HOME="$RUNTIME/hf"
export TORCH_HOME="$RUNTIME/torch"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$HF_HOME" "$TORCH_HOME"
OUT="$LAPE/03_LAPE计算/lape-${SLURM_JOB_ID}-$(basename "$RUNTIME")"
printf 'Output directory: %s\n' "$OUT"
python -B "$LAPE/03_LAPE计算/compute_lape_v1.py" \
  --input "$LAPE/02_激活提取/full-v1-4zj39F" --out "$OUT"
