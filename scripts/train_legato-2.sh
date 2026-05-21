#!/bin/bash

module load cuda/12
PORT=31400
# DEEPSPEED ZERO2 TRAINING
OMP_NUM_THREADS=16 WANDB_PROJECT=legato PYTHONPATH=. \
accelerate launch --config_file configs/zero2.yaml --main_process_port $PORT \
    scripts/train_segment_large_tokenizer.py configs/legato-2.json 