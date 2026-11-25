#!/bin/bash
# Run any command inside the project container on a CPU-only allocation (the `cpu` partition cannot start
# the CUDA image, so this uses euler without a GPU).   usage: bash slurm/cpu.sh NAME "command args"
ROOT=/storage/DSH/projects/synthetic-contact-matrices
mkdir -p $ROOT/logs/cg
sbatch --parsable --job-name=cg_$1 --partition=h200 --nodelist=euler --cpus-per-task=8 --mem=48G --qos=normal \
  --container-image=$ROOT/image.sqsh --container-mounts=$ROOT/ \
  --output=$ROOT/logs/cg/%x_%j.out --error=$ROOT/logs/cg/%x_%j.err \
  --wrap="cd $ROOT && export HF_HOME=$ROOT/hf_cache HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONPATH=$ROOT && $2"
