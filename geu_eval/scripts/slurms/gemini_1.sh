#!/usr/bin/env bash
#SBATCH --job-name=interleave_g1
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --output=logs/interleave_g1_%j.out
#SBATCH --error=logs/interleave_g1_%j.err

# =============================================================================
# Slurm job for interleave Group 1
# Submit: sbatch slurm_interleave_g1.sh
# Monitor: tail -f logs/interleave_g1_${SLURM_JOB_ID}.out
# =============================================================================

mkdir -p logs

module purge
module load anaconda3/2024.02
source ~/.bashrc
conda activate geu
cd "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"

echo '=========================================='

export VLM_GEMINI_API_KEY="${VLM_GEMINI_API_KEY:?Set VLM_GEMINI_API_KEY}"
export GEN_GEMINI_API_KEY="${GEN_GEMINI_API_KEY:?Set GEN_GEMINI_API_KEY}"

bash scripts/gemini_nano/gemini_nano_1.sh