#!/usr/bin/env bash
set -euo pipefail
GPU=${GPU:-0}
PYTHON=${PYTHON:-python}
exec env CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" src/LLM_llama.py \
  --alg FedLore --CNN llama_60M --data_name C4 \
  --lr "${LR:-3e-3}" --lr_decay 2 --epoch 101 --num_workers 4 \
  --selection 1 --max_steps 50 --per_device_train_batch_size 4 \
  --gradient_accumulation_steps 4 --r 128 --optimizer AdamW \
  --fedlore_scope all --fedlore_scale 1.0 --fedlore_grad_clip 10 \
  --fedlore_svd_method full --num_gpus_per 0.25 --gpu "$GPU" \
  --seed 42 --preprint 1 --consis "${CONSIS:-1}"
