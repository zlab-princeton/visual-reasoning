#!/usr/bin/env bash
#SBATCH --job-name=eval_gemini
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --output=logs/eval_gemini_%j.out
#SBATCH --error=logs/eval_gemini_%j.err

# =============================================================================
# Slurm job for eval_gemini Group 1
# Submit: sbatch slurm_eval_gemini.sh
# Monitor: tail -f logs/eval_gemini_${SLURM_JOB_ID}.out
# =============================================================================

mkdir -p logs

module purge
module load anaconda3/2024.02
source ~/.bashrc
conda activate geu
cd "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"

echo '=========================================='

bash scripts/eval_gemini.sh