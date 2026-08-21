#!/usr/bin/env bash
#SBATCH --job-name=interleave_g4
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=48
#SBATCH --mem=64G
#SBATCH --output=logs/interleave_g4_%j.out
#SBATCH --error=logs/interleave_g4_%j.err

# =============================================================================
# Slurm job for interleave Group 4
# Submit: sbatch slurm_interleave_g4.sh
# Monitor: tail -f logs/interleave_g4_${SLURM_JOB_ID}.out
# =============================================================================

mkdir -p logs

module purge
module load anaconda3/2024.02
source ~/.bashrc
conda activate geu
cd "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"

echo '=========================================='
# Credential removed; set VLM_GEMINI_API_KEY in the environment.
# Credential removed; set GEN_GEMINI_API_KEY in the environment.

bash scripts/gemini_nano/gemini_nano_4.sh