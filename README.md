# FedLore

Reference implementation of **FedLore: Federated Low-Rank Optimization with Shared Gradient Subspaces**. This release is organized for reproducible research and contains language-model and vision entry points.

## Vision experiment commands

The following commands are the primary FedLore vision experiments. Run them
from the project root after installing the dependencies:

```bash
python FedLore_main.py --alg FedLore --lr 5e-4 --data_name CIFAR100 \
  --alpha_value 0.1 --epoch 301 --extname FedLore --lr_decay 2 \
  --CNN ViT_tiny --batch_size 50 --p 1 --num_gpus_per 0.1 --selection 0.1 \
  --num_workers 100 --preprint 2 --lora 0 --K 50 --E 5 --r 64 \
  --optimizer AdamW --fedlore_scope all --fedlore_scale 1.0 --gpu 0 \
  --actor_pool_size 10

python FedLore_cv.py --alg FedLore --lr 1e-3 --data_name CIFAR100 \
  --alpha 100 --epoch 101 --extname FedLore --lr_decay 2 --CNN VIT-B \
  --batch_size 16 --p 1 --num_gpus_per 0.2 --selection 0.1 \
  --num_workers 50 --preprint 10 --lora 0 --K 50 --E 5 \
  --partition_mode dirichlet --alpha_value 0.1 --gpu 0 --r 8 \
  --optimizer AdamW --weight_decay 0 --fedlore_scope targets \
  --fedlore_scale 1.0 --fedlore_grad_clip 0 --fedlore_svd_method full

python FedLore_cv.py --alg FedLore --lr 1e-3 --data_name imagenet \
  --alpha 100 --epoch 101 --extname FedLore --lr_decay 2 --CNN VIT-B \
  --batch_size 16 --p 1 --num_gpus_per 0.2 --selection 0.1 \
  --num_workers 50 --preprint 10 --lora 0 --K 50 --E 5 \
  --partition_mode dirichlet --alpha_value 0.1 --gpu 1 --r 8 \
  --optimizer AdamW --weight_decay 0 --fedlore_scope targets \
  --fedlore_scale 1.0 --fedlore_grad_clip 0 --fedlore_svd_method full

python FedLore_cv.py --alg FedLore --lr 1e-3 --data_name Food \
  --alpha 100 --epoch 101 --extname FedLore --lr_decay 2 --CNN VIT-B \
  --batch_size 16 --p 1 --num_gpus_per 0.2 --selection 0.1 \
  --num_workers 50 --preprint 10 --lora 0 --K 50 --E 5 \
  --partition_mode dirichlet --alpha_value 0.1 --gpu 0 --r 8 \
  --optimizer AdamW --weight_decay 0 --fedlore_scope targets \
  --fedlore_scale 1.0 --fedlore_grad_clip 0 --fedlore_svd_method full
```

## LLaMA FedLore experiments

Run these commands from the repository root. They use the local
`FedLore_llama.py` entry point and the bundled `tiny_llama` tokenizer.

```bash
python FedLore_llama.py \
  --alg FedLore --CNN llama_60M --data_name C4 --lr 3e-3 \
  --lr_decay 2 --epoch 101 --num_workers 4 --selection 1 \
  --max_steps 50 --per_device_train_batch_size 8 \
  --gradient_accumulation_steps 2 --r 128 --optimizer AdamW \
  --fedlore_scope all --fedlore_scale 1.0 --fedlore_grad_clip 10 \
  --fedlore_svd_method full --num_gpus_per 0.25 --gpu 1 \
  --seed 42 --preprint 1 --consis 1

python FedLore_llama.py \
  --alg FedLore --CNN llama_130M --data_name C4 --lr 3e-3 \
  --lr_decay 2 --epoch 101 --num_workers 4 --selection 1 \
  --max_steps 50 --per_device_train_batch_size 8 \
  --gradient_accumulation_steps 2 --r 256 --optimizer AdamW \
  --fedlore_scope all --fedlore_scale 1.0 --fedlore_grad_clip 10 \
  --fedlore_svd_method full --num_gpus_per 0.5 --gpu 0,1 \
  --seed 42 --preprint 1 --consis 1

python FedLore_llama.py \
  --alg FedLore --CNN llama_350M --data_name C4 --lr 3e-3 \
  --lr_decay 2 --epoch 101 --num_workers 4 --selection 1 \
  --max_steps 50 --per_device_train_batch_size 8 \
  --gradient_accumulation_steps 2 --r 256 --optimizer AdamW \
  --fedlore_scope all --fedlore_scale 1.0 --fedlore_grad_clip 10 \
  --fedlore_svd_method full --num_gpus_per 0.25 --gpu 2 \
  --seed 42 --preprint 1 --consis 1
```

## Highlights

- Shared low-rank bases for federated client updates (`src/lora/fedlore.py`).
- GaLoreAdamW local optimization with Trainer-compatible local steps.
- Dense auxiliary updates for vectors, normalization parameters, heads, and buffers.
- Optional persistent optimizer state (`--consis 1`).
- Exact or approximate SVD refresh, gradient clipping, checkpoint resume, and Ray clients.


## Repository layout

```text
FedLore/
├── src/                 # entry points and implementation
│   ├── LLM_llama.py     # C4 language-model entry point
│   ├── FedLore_llama.py  # standalone LLaMA/FedLore entry point
│   ├── FedLore_llm.py    # generic language-model entry point
│   ├── FedLore_main.py   # federated vision entry point
│   ├── FedLore_cv.py     # computer-vision/federated vision entry point
│   ├── lora/fedlore.py  # FedLore optimizer and aggregation
│   ├── galore_torch/    # GaLoreAdamW and projectors
│   ├── ray20_runtime.py # Ray client runtime
│   ├── dataset/, models/
├── scripts/             # reproducible launchers
├── configs/             # experiment configurations
├── tests/               # unit and regression tests
├── docs/                # reproducibility notes
└── LICENSE
```

Generated datasets, checkpoints, plots, logs, and caches are intentionally excluded. The dependency list is in `pyproject.toml`; a flat install file is provided as `requirements.txt`. `galore_torch/`, `lora/`, `dataset/`, and `models/` are vendored in `src/` and require no separate installation.

## Installation

### Conda environment (recommended)

Create the project environment once, then activate only `fedlore` before
running experiments:

```bash
conda create -n fedlore python=3.10 -y
conda activate fedlore
cd ./FedLore/outputs/FedLore
python -m pip install --upgrade pip

# Install a PyTorch build compatible with the host CUDA driver first.
# For example, choose the appropriate command from pytorch.org.
# python -m pip install torch torchvision --index-url <matching-cuda-index>

python -m pip install -r requirements.txt
pip install -e .
# Optional vision/research dependencies
python -m pip install -e ".[vision,research]"
```

If the environment already exists in the workstation, use:

```bash
source /home/liujin/miniforge3/etc/profile.d/conda.sh
conda activate fedlore
cd /home/liujin/FedLore/outputs/FedLore
which python  # should point to .../envs/fedlore/bin/python
```

Do not additionally source a repository `.venv`; mixing `.venv` and Conda can
select a Python installation without the required PyTorch build.

## Quick start: LLaMA/C4

```bash
GPU=0 LR=3e-3 CONSIS=1 bash scripts/run_llama_fedlore.sh
```

Equivalent direct command:

```bash
python src/LLM_llama.py \
  --alg FedLore --CNN llama_60M --data_name C4 \
  --lr 3e-3 --lr_decay 2 --epoch 101 --num_workers 4 \
  --selection 1 --max_steps 50 --per_device_train_batch_size 4 \
  --gradient_accumulation_steps 4 --r 128 --optimizer AdamW \
  --fedlore_scope all --fedlore_scale 1.0 --fedlore_grad_clip 10 \
  --fedlore_svd_method full --num_gpus_per 0.25 --gpu 0 \
  --seed 42 --preprint 1 --consis 1
```



## Quick start: vision

```bash
GPU=0 bash scripts/run_vision_fedlore.sh
```

## Reproduction commands

### RoBERTa classification

The following commands reproduce the six text-classification experiments. Set
`--preprint 5` (or another positive integer) to control evaluation frequency;
the omitted value in the first and third commands should be replaced with an
integer in shells that enforce explicit argparse values.

Run them from the release `src/` directory (or prefix each entry point with
`src/` when running from the repository root):

```bash
cd src
python llm_FedLore.py --alg FedLore --CNN roberta_base --model_path ./roberta_base \
  --data_name SNLI --lr 2e-4 --epoch 101 --E 5 --K 50 --num_workers 20 \
  --batch_size 16 --selection 0.25 --alpha_value 0.5 --lora 0 --r 8 \
  --optimizer AdamW --gpu 0 --num_gpus_per 0.2 --preprint 5

python llm_FedLore.py --alg FedLore --CNN roberta_base --model_path ./roberta_base \
  --data_name MNLI --lr 2e-4 --epoch 101 --E 5 --K 50 --num_workers 20 \
  --batch_size 16 --selection 0.25 --alpha_value 0.5 --lora 0 --r 8 \
  --optimizer AdamW --gpu 0 --num_gpus_per 0.2 --preprint 5

python llm_FedLore.py --alg FedLore --CNN roberta_base --model_path ./roberta_base \
  --data_name QQP --lr 2e-4 --epoch 101 --E 5 --K 50 --num_workers 20 \
  --batch_size 16 --selection 0.25 --alpha_value 0.5 --lora 0 --r 8 \
  --optimizer AdamW --gpu 0 --num_gpus_per 0.2 --preprint 5

python llm_FedLore.py --alg FedLore --CNN roberta_base --model_path ./roberta_base \
  --data_name qnli --lr 2e-4 --epoch 101 --E 5 --K 50 --num_workers 20 \
  --batch_size 16 --selection 0.25 --alpha_value 0.5 --lora 0 --r 8 \
  --optimizer AdamW --gpu 0 --num_gpus_per 0.2 --preprint 5

python llm_FedLore.py --alg FedLore --CNN roberta_base --model_path ./roberta_base \
  --data_name AG_News --lr 2e-4 --epoch 101 --E 5 --K 50 --num_workers 20 \
  --batch_size 16 --selection 0.25 --alpha_value 0.5 --lora 0 --r 8 \
  --optimizer AdamW --gpu 0 --num_gpus_per 0.2 --preprint 5

python llm_FedLore.py --alg FedLore --CNN roberta_base --model_path ./roberta_base \
  --data_name DBPedia_14 --lr 2e-4 --epoch 101 --E 5 --K 50 --num_workers 20 \
  --batch_size 16 --selection 0.25 --alpha_value 0.5 --lora 0 --r 8 \
  --optimizer AdamW --gpu 0 --num_gpus_per 0.2 --preprint 5
```

### Vision benchmarks

```bash
python FedLore_main.py --alg FedLore --lr 5e-4 --data_name CIFAR100 \
  --alpha_value 0.1 --epoch 301 --extname FedLore --lr_decay 2 \
  --CNN ViT_tiny --batch_size 50 --p 1 --num_gpus_per 0.1 --selection 0.1 \
  --num_workers 100 --preprint 2 --lora 0 --K 50 --E 5 --r 64 \
  --optimizer AdamW --fedlore_scope all --fedlore_scale 1.0 --gpu 0 \
  --actor_pool_size 10

python FedLore_cv.py --alg FedLore --lr 1e-3 --data_name CIFAR100 \
  --alpha 100 --epoch 101 --extname FedLore --lr_decay 2 --CNN VIT-B \
  --batch_size 16 --p 1 --num_gpus_per 0.2 --selection 0.1 \
  --num_workers 50 --preprint 10 --lora 0 --K 50 --E 5 \
  --partition_mode dirichlet --alpha_value 0.1 --gpu 0 --r 8 \
  --optimizer AdamW --weight_decay 0 --fedlore_scope targets \
  --fedlore_scale 1.0 --fedlore_grad_clip 0 --fedlore_svd_method full

python FedLore_cv.py --alg FedLore --lr 1e-3 --data_name imagenet \
  --alpha 100 --epoch 101 --extname FedLore --lr_decay 2 --CNN VIT-B \
  --batch_size 16 --p 1 --num_gpus_per 0.2 --selection 0.1 \
  --num_workers 50 --preprint 10 --lora 0 --K 50 --E 5 \
  --partition_mode dirichlet --alpha_value 0.1 --gpu 1 --r 8 \
  --optimizer AdamW --weight_decay 0 --fedlore_scope targets \
  --fedlore_scale 1.0 --fedlore_grad_clip 0 --fedlore_svd_method full

python FedLore_cv.py --alg FedLore --lr 1e-3 --data_name Food \
  --alpha 100 --epoch 101 --extname FedLore --lr_decay 2 --CNN VIT-B \
  --batch_size 16 --p 1 --num_gpus_per 0.2 --selection 0.1 \
  --num_workers 50 --preprint 10 --lora 0 --K 50 --E 5 \
  --partition_mode dirichlet --alpha_value 0.1 --gpu 0 --r 8 \
  --optimizer AdamW --weight_decay 0 --fedlore_scope targets \
  --fedlore_scale 1.0 --fedlore_grad_clip 0 --fedlore_svd_method full
```

## Method

For client $i$ in round $t$, a projected matrix update uses a shared basis $B_t$:

$$
Z_i^t = B_t^\top \operatorname{vec}(W_i^{t,K}-W^t).
$$

The server applies the averaged coordinate update:

$$
W^{t+1}=W^t+B_t\left(\sum_i w_i Z_i^t\right)+\sum_i w_i\Delta W_{i,\mathrm{dense}}^t.
$$

Candidate client subspaces are combined by projector-aware SVD refresh; signed bases are never averaged directly. See `docs/FEDLORE.md` for the full derivation and implementation notes.

## Tests

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
```

## Citation

```bibtex
@inproceedings{fedlore2026,
  title     = {FedLore: Federated Low-Rank Optimization with Shared Gradient Subspaces},
  author    = {FedLore Authors},
  booktitle = {Proceedings of the International Conference on Learning Representations},
  year      = {2026}
}
```

## License

MIT. See `LICENSE`.
