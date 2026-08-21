#!/usr/bin/env bash
#SBATCH --job-name=gemini_text
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --output=logs/gemini_text_g1_%j.out
#SBATCH --error=logs/gemini_text_g1_%j.err

# =============================================================================
# Slurm job for gemini_text Group 1
# Submit: sbatch slurm_gemini_text_g1.sh
# Monitor: tail -f logs/gemini_text_g1_${SLURM_JOB_ID}.out
# =============================================================================

mkdir -p logs

module purge
module load anaconda3/2024.02
source ~/.bashrc
conda activate geu
cd "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"

echo '=========================================='

bash scripts/gemini/gemini_1.sh