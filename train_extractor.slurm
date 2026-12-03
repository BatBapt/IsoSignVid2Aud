#!/bin/bash
#SBATCH --job-name=training_extractor
#SBATCH --partition=gpu-2xA100
#SBATCH --gres=gpu:1
#SBATCH --output=logs/slurm_training_extractor_%j.out
#SBATCH --error=logs/slurm_training_extractor_%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=24

source ~/.bashrc
conda activate isosign2speech_env

export PYTHONPATH=$(pwd); python models/extractor/train.py --config_file config.yaml