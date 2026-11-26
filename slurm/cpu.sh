#!/bin/bash
# Run any command inside the project container on a CPU-only allocation (the `cpu` partition cannot start
# the CUDA image, so this uses euler without a GPU).   usage: bash slurm/cpu.sh NAME "command args"
# Respects the project limit: refuses to submit when 3 project jobs (cg_*/cl_*) are already in Slurm.
ROOT=/storage/DSH/projects/synthetic-contact-matrices
MAX=${CONTACTGEN_MAX_SLURM_JOBS:-3}
N=$(squeue -u "$USER" -h -o %j | grep -c -E '^(cg|cl)_')
if [ "$N" -ge "$MAX" ]; then
  echo "refusing: $N project jobs already in Slurm (limit $MAX); use 'python3 -m contactgen submit' to queue work" >&2
  exit 1
fi
mkdir -p $ROOT/logs/cg
sbatch --parsable --job-name=cg_$1 --partition=h200 --nodelist=euler --cpus-per-task=8 --mem=48G --qos=normal \
  --container-image=$ROOT/image.sqsh --container-mounts=$ROOT/ \
  --output=$ROOT/logs/cg/%x_%j.out --error=$ROOT/logs/cg/%x_%j.err \
  --wrap="cd $ROOT && export HF_HOME=$ROOT/hf_cache HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONPATH=$ROOT && $2"
