#!/bin/bash
#SBATCH --job-name=lape-noprompt-v5
#SBATCH --account=laurefaa-clas-semeval2027
#SBATCH --qos=bbgpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --chdir=/rds/projects/l/laurefaa-clas-semeval2027/CLaS-SemEval-2027/LAPE实验/04_Steering干预
#SBATCH --output=/rds/projects/l/laurefaa-clas-semeval2027/CLaS-SemEval-2027/LAPE实验/logs/steering-noprompt-v5-%j.out
#SBATCH --error=/rds/projects/l/laurefaa-clas-semeval2027/CLaS-SemEval-2027/LAPE实验/logs/steering-noprompt-v5-%j.err
set -eo pipefail
module purge
module load bluebear
module load bear-apps/2024a/live
module load Python/3.12.3-GCCcore-13.3.0
source /rds/projects/l/laurefaa-clas-semeval2027/clas-model-venv/bin/activate
set -u
PROJECT='/rds/projects/l/laurefaa-clas-semeval2027/CLaS-SemEval-2027'
LAPE="$PROJECT/LAPE实验"
RUNTIME=$(mktemp -d "$LAPE/logs/runtime-steering-noprompt-v5-${SLURM_JOB_ID}-XXXXXX")
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HOME="$RUNTIME/hf"
export HF_HUB_CACHE="$HF_HOME/hub"
unset TRANSFORMERS_CACHE HUGGINGFACE_HUB_CACHE
export XDG_CACHE_HOME="$RUNTIME/cache"
export TMPDIR="$RUNTIME/tmp"
export TORCH_HOME="$RUNTIME/torch"
export TORCHINDUCTOR_CACHE_DIR="$RUNTIME/inductor"
export TRITON_CACHE_DIR="$RUNTIME/triton"
export CUDA_CACHE_PATH="$RUNTIME/cuda"
export OMP_NUM_THREADS=4
mkdir -p "$HF_HUB_CACHE" "$XDG_CACHE_HOME" "$TMPDIR" "$TORCH_HOME" \
  "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH"
OUT="$LAPE/04_Steering干预/steering-noprompt-v5-${SLURM_JOB_ID}-$(basename "$RUNTIME")"
printf 'Output directory: %s\n' "$OUT"
# Freeze only this new LAPE script in the run's own logs for reproducibility.
cp -- "$LAPE/04_Steering干预/steering_smoke_v5.py" "$RUNTIME/steering_smoke_v5.py"
python -B "$RUNTIME/steering_smoke_v5.py" --project "$PROJECT" --out "$OUT"
