#!/bin/bash
#SBATCH --job-name=lape-full
#SBATCH --account=laurefaa-clas-semeval2027
#SBATCH --qos=bbgpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-19%1
#SBATCH --chdir=/rds/projects/l/laurefaa-clas-semeval2027/CLaS-SemEval-2027/LAPE实验/02_激活提取
#SBATCH --output=/rds/projects/l/laurefaa-clas-semeval2027/CLaS-SemEval-2027/LAPE实验/logs/full-%A_%a.out
#SBATCH --error=/rds/projects/l/laurefaa-clas-semeval2027/CLaS-SemEval-2027/LAPE实验/logs/full-%A_%a.err

set -eo pipefail
module purge
module load bluebear
module load bear-apps/2024a/live
module load Python/3.12.3-GCCcore-13.3.0
source /rds/projects/l/laurefaa-clas-semeval2027/clas-model-venv/bin/activate
set -u

PROJECT='/rds/projects/l/laurefaa-clas-semeval2027/CLaS-SemEval-2027'
LAPE="$PROJECT/LAPE实验"
: "${LAPE_RUN_DIR:?Submit with LAPE_RUN_DIR exported by submit_full_v1.sh}"
LANGUAGES=(ar de en es fr ja zh ru hi ko cs el fa vi uk mt no sw th tr)
LANGUAGE="${LANGUAGES[$SLURM_ARRAY_TASK_ID]}"
RUNTIME=$(mktemp -d "$LAPE/logs/runtime-full-${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}-XXXXXX")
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

EXTRA=()
if [[ "${LAPE_RESUME:-0}" == 1 ]]; then EXTRA+=(--resume); fi
printf 'Run directory: %s\nLanguage: %s\n' "$LAPE_RUN_DIR" "$LANGUAGE"
python -B "$LAPE_RUN_DIR/extract_full_v1.py" \
  --project "$PROJECT" \
  --manifest "$LAPE/01_数据准备/prepared-edMiVu/input_manifest.json" \
  --snapshot "$PROJECT/../hf-cache/hub/models--CohereLabs--tiny-aya-global/snapshots/4694bd755a1e47bc65376ea9bc8d822d6911f4c1" \
  --run-dir "$LAPE_RUN_DIR" --language "$LANGUAGE" "${EXTRA[@]}"
