import argparse
import gc
import glob
import itertools
import inspect
import logging
import math
import os
import random
import re
import time
import warnings
from pathlib import Path
from ray20_runtime import add_ray_arguments, configure_environment, init_ray, actor_count, run_client_round, RoundWorkerMixin
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

from lora.fedlore import (
    aggregate_clients,
    aggregate_local_galore,
    aggregate_fedlore2,
    compute_projection,
    LOCAL_GALORE_PREFIX,
)


def _find_repository_root() -> Path:
    """Find the checkout root when this file is run from root or ``src/``.

    The release layout places entry points under ``outputs/FedLore/src`` while
    data and the bundled tokenizer remain at the checkout root.  Walking up
    the parent chain keeps both ``python FedLore_llama.py`` and
    ``python src/FedLore_llama.py`` working without hard-coded paths.
    """
    script_dir = Path(__file__).resolve().parent
    for candidate in (script_dir, *script_dir.parents):
        if (candidate / "tiny_llama").is_dir() or (candidate / "data" / "C4").is_dir():
            return candidate
    return script_dir


REPOSITORY_ROOT = _find_repository_root()

# Algorithms implemented by this LLaMA entry point.  Keep this as a single
# source of truth so command-line help, validation errors, and startup
# diagnostics show exactly the same list.  Aliases are normalized to these
# canonical names before dispatch.
SUPPORTED_ALGS = (
    "FedAvg",
    "Local_Galore",
    "FedIT",
    "FedLore",
    "FedLore2",
)

ALGORITHM_ALIASES = {
    "fedavg": "FedAvg",
    "fedavg_adamw": "FedAvg",
    "fedavg_galore": "Local_Galore",
    "local_galore": "Local_Galore",
    "fedit": "FedIT",
    "fedlore": "FedLore",
    "fedlore2": "FedLore2",
    "fed_lore2": "FedLore2",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    # federated settings
    parser.add_argument(
        "--alg",
        default="FedAvg",
        type=str,
        metavar="ALGORITHM",
        help=(
            "training algorithm (canonical names: FedAvg, Local_Galore, "
            "FedIT, FedLore, FedLore2; aliases: FedAvg_Galore/local_galore, "
            "fedavg_adamw)"
        ),
    )
    parser.add_argument(
        "--list_algorithms",
        action="store_true",
        help="print the implemented algorithm list and exit",
    )
    parser.add_argument("--epoch", default=100, type=int)
    parser.add_argument("--num_workers", default=4, type=int)
    parser.add_argument("--selection", default=1, type=float)
    parser.add_argument("--selection_seed", default=None, type=int,
                        help="seed used only for per-round client selection; defaults to --seed")
    parser.add_argument("--E", default=1, type=int)
    parser.add_argument("--p", default=1, type=int, help="split selected clients into p sequential batches")

    # learning-rate settings
    parser.add_argument("--lr", default=0.01, type=float)
    parser.add_argument("--lr_decay", default=0.99, type=float)

    # model / LoRA settings
    parser.add_argument(
        "--CNN",
        default="llama_60M",
        type=str,
        help=(
            "model name: llama_60M, llama_130M, llama_350M, llama_1B, "
            "gpt2_small, gpt2_medium, gpt2_large, nanogpt"
        ),
    )
    parser.add_argument("--lora", default=0, type=int)
    parser.add_argument("--r", default=16, type=int)
    parser.add_argument("--K", default=50, type=int, help="GaLore projection update gap")
    parser.add_argument("--fedlore_scope", choices=("targets", "all", "full"), default="targets")
    parser.add_argument("--fedlore_scale", default=1.0, type=float)
    parser.add_argument("--fedlore_grad_clip", default=0.0, type=float)
    parser.add_argument("--fedlore_svd_method", choices=("full", "lowrank"), default="full")
    parser.add_argument(
        "--local_galore_comm", choices=("lowrank", "dense"), default="dense",
        help="Local GaLore uplink format: (P, Delta Z) or full dense deltas",
    )


    parser.add_argument("--beta1", default=0.9, type=float)
    parser.add_argument("--beta2", default=0.999, type=float)
    parser.add_argument(
        "--persistent_optimizer_state",
        default=0,
        type=int,
        help="if 1, keep optimizer.state_dict inside each Ray actor and reuse it for the same algorithm/client",
    )
    parser.add_argument(
        "--consis", type=int, choices=(0, 1), default=0,
        help="alias for --persistent_optimizer_state (1 enables optimizer-state inheritance)",
    )
    parser.add_argument(
        "--checkpoint_dir", type=str, default="./checkpoints",
        help="directory for atomic per-round checkpoints",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="resume from the latest checkpoint for this experiment",
    )

    # data settings
    parser.add_argument("--data_name", default="C4", type=str)

    # tokenizer settings
    parser.add_argument(
        "--tokenizer_name_or_path",
        type=str,
        default=None,
        help=(
            "optional tokenizer override. If None, use GPT-2 tokenizer for GPT-2 models "
            "and LLaMA tokenizer for LLaMA models."
        ),
    )
    parser.add_argument(
        "--llama_tokenizer_name_or_path",
        type=str,
        default=str(REPOSITORY_ROOT / "tiny_llama"),
        help="tokenizer used for LLaMA/C4 (default: repository tiny_llama)",
    )
    parser.add_argument(
        "--gpt2_tokenizer_name_or_path",
        type=str,
        default="./gpt2-medium/",
    )

    parser.add_argument("--local_c4_glob", type=str,
                        default=str(REPOSITORY_ROOT / "data" / "C4" / "c4-train.*.json.gz"))
    parser.add_argument("--local_c4_val_glob", type=str,
                        default=str(REPOSITORY_ROOT / "data" / "C4" / "c4-validation.*.json.gz"))
    parser.add_argument("--text_column", type=str, default="text")
    parser.add_argument("--seq_len", type=int, default=1024)
    parser.add_argument("--map_batch_size", type=int, default=1000)
    parser.add_argument("--take_text_samples", type=int, default=0)

    # HF Trainer settings
    parser.add_argument("--output_dir", type=str, default="./outputs/llama60m_c4")
    parser.add_argument("--per_device_train_batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=None, help="alias of --per_device_train_batch_size")

    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_steps", type=int, default=0)
    parser.add_argument("--max_steps", type=int, default=50)
    parser.add_argument("--logging_steps", type=int, default=50)
    parser.add_argument("--eval_every", type=int, default=1)
    parser.add_argument(
        "--preprint", type=int, default=None,
        help="evaluation interval in rounds (compatibility alias for --eval_every)",
    )
    parser.add_argument("--eval_max_batches", type=int, default=50)
    parser.add_argument("--eval_batch_size", type=int, default=4)
    parser.add_argument(
        "--bf16", type=int, choices=(0, 1), default=1,
        help="enable BF16 training by default when CUDA is available",
    )
    parser.add_argument(
        "--fp16", type=int, choices=(0, 1), default=None,
        help="force FP16 training (1), disable it (0), or auto-detect when omitted",
    )

    # misc settings kept for log-name compatibility
    parser.add_argument("--gpu", default="0,1", type=str)
    parser.add_argument("--num_gpus_per", default=0.5, type=float)
    parser.add_argument("--model_parallel_gpus", default=1, type=int,
                        help="split a LLaMA client's layers across this many Ray GPUs")
    parser.add_argument("--gradient_checkpointing", default=0, type=int, choices=(0, 1))
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--extname", default="EM", type=str)
    parser.add_argument("--run_tag", default="", type=str,
                        help="optional tag appended to the training log filename")
    parser.add_argument("--optimizer", default="SGD", type=str)
    parser.add_argument("--ray_tmpdir", default="/tmp/ray", type=str)

    add_ray_arguments(parser)
    parsed = parser.parse_args()
    if parsed.list_algorithms:
        print("Implemented algorithms:")
        for algorithm in SUPPORTED_ALGS:
            print(f"  {algorithm}")
        print("Aliases:")
        for alias, algorithm in sorted(ALGORITHM_ALIASES.items()):
            print(f"  {alias} -> {algorithm}")
        parser.exit(0)
    if parsed.batch_size is not None:
        parsed.per_device_train_batch_size = parsed.batch_size
    if parsed.preprint is not None:
        if parsed.preprint < 1:
            parser.error("--preprint must be a positive integer")
        parsed.eval_every = parsed.preprint
    if parsed.fedlore_scope == "full":
        parsed.fedlore_scope = "all"
    if parsed.consis is not None:
        parsed.persistent_optimizer_state = parsed.consis
    return parsed


def configure(config, worker=False):
    global args
    if config.model_parallel_gpus < 1:
        raise ValueError("--model_parallel_gpus must be positive")
    if config.bf16 and config.fp16:
        raise ValueError("--bf16 and --fp16 cannot both be 1")
    if not worker:
        if config.E != 1:
            warnings.warn("--E does not control local training in this script; use --max_steps", stacklevel=2)
        # Ray changes the worker's cwd to its unpacked code directory. Data
        # stays on the host/shared filesystem, so resolve globs on the driver.
        config.local_c4_glob = os.path.abspath(config.local_c4_glob)
        config.local_c4_val_glob = os.path.abspath(config.local_c4_val_glob)
        config.ray_excludes = [
            '/data/', '/C4/', '/model_weight/', '/.git/', '/.venv/',
            '/venv/', '/.idea/', '*.zip', '*.tar', '*.tar.gz',
            '/Miniconda3-*.sh', '/Anaconda3-*.sh',
            '*.pt', '*.pth', '*.ckpt', '*.safetensors', '*.bin',
        ]
    args = config
    configure_environment(config, worker=worker)


# Configure the driver before importing GPU-aware optional packages.
if __name__ == "__main__":
    configure(parse_args())

warnings.filterwarnings("ignore", message=".*max_steps is given.*")
warnings.filterwarnings("ignore", message=".*will override any value given in num_train_epochs.*")

import numpy as np
import ray
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as tud
from datasets import load_dataset
from datasets.utils import logging as datasets_logging
from peft import LoraConfig, TaskType, get_peft_model
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader, IterableDataset
from transformers import (
    AutoTokenizer,
    GPT2Config,
    GPT2LMHeadModel,
    LlamaConfig,
    LlamaForCausalLM,
    PrinterCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.utils import logging as hf_logging

# NanoGPT is optional: LLaMA/GPT-2 experiments do not need this local module.
# Keep the import optional so a missing nano_gpt.py cannot prevent unrelated
# LLaMA runs from starting.
try:
    from nano_gpt import GPT, GPTConfig
except ModuleNotFoundError as exc:
    if exc.name != "nano_gpt":
        raise
    GPT = None
    GPTConfig = None


hf_logging.set_verbosity_error()
datasets_logging.set_verbosity_error()
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("datasets").setLevel(logging.ERROR)




def _lookup_state_value(state: Dict[str, torch.Tensor], key: str) -> Optional[torch.Tensor]:
    """Find a tensor by exact key or by adding/removing one leading 'model.' prefix.

    HuggingFace LLaMA submodules may expose keys either as
    'model.layers...' or 'layers...'.  This helper keeps federated aggregation
    robust to that prefix mismatch.
    """
    if key in state:
        return state[key]
    if key.startswith("model."):
        alt = key[len("model."):]
        if alt in state:
            return state[alt]
    else:
        alt = "model." + key
        if alt in state:
            return state[alt]
    return None


def _align_state_dict_to_target(
    target_model: torch.nn.Module,
    incoming: Dict[str, torch.Tensor],
    strict: bool,
) -> Dict[str, torch.Tensor]:
    """Convert incoming federated keys to the target model's key convention.

    If target expects 'model.xxx' but incoming has 'xxx' (or vice versa), this
    maps the value to the target key. Missing keys are kept from the target when
    strict=False, which is useful when a wrapper exposes only the base LLaMA body.
    """
    target_state = target_model.state_dict()
    aligned: Dict[str, torch.Tensor] = {}
    for k, old_v in target_state.items():
        v = _lookup_state_value(incoming, k)
        if v is not None:
            aligned[k] = v.detach().to(dtype=old_v.dtype)
        elif not strict:
            aligned[k] = old_v.detach().clone()
    return aligned


def safe_load_state_dict(
    model: torch.nn.Module,
    weights: Dict[str, torch.Tensor],
    trainable_only: bool = False,
    strict: Optional[bool] = None,
) -> None:
    """Load a federated state dict with HuggingFace prefix compatibility."""
    target_model = model
    use_strict = (not trainable_only) if strict is None else bool(strict)
    aligned = _align_state_dict_to_target(target_model, weights, strict=use_strict)
    target_model.load_state_dict(aligned, strict=False if not use_strict else True)


def compute_delta_against_weights(
    after: Dict[str, torch.Tensor],
    before: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Compute after-before using the key convention of before.

    This avoids KeyError when a local view returns 'layers.x' while the server state uses
    'model.layers.x'.  Parameters missing from the local model view are skipped,
    so the server keeps them unchanged during aggregation.
    """
    delta: Dict[str, torch.Tensor] = {}
    for k, v_before in before.items():
        if not torch.is_tensor(v_before) or not torch.is_floating_point(v_before):
            continue
        v_after = _lookup_state_value(after, k)
        if v_after is None:
            continue
        delta[k] = v_after.detach().cpu() - v_before.detach().cpu()
        if not torch.isfinite(delta[k]).all().item():
            raise FloatingPointError(f"Non-finite client delta: {k}; aggregation aborted")
    return delta



def release_cuda_memory(
    model: Optional[torch.nn.Module] = None,
    move_model_to_cpu: bool = True,
    clear_cuda_cache: bool = True,
    collect_cuda_ipc: bool = True,
) -> None:
    """
    Release CUDA memory according to the requested policy.

    Default behavior is unchanged: move the model to CPU and aggressively clear
    CUDA cache.  For persistent Ray client actors, set
    --keep_client_cuda_memory 1 so the client model stays on GPU between local
    updates.
    """
    if model is not None and move_model_to_cpu:
        try:
            if getattr(model, "hf_device_map", None):
                from accelerate.hooks import remove_hook_from_module
                remove_hook_from_module(model, recurse=True)
                del model.hf_device_map
            model.to("cpu")
        except Exception:
            pass

    gc.collect()

    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass

        if clear_cuda_cache:
            torch.cuda.empty_cache()

        if collect_cuda_ipc:
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass


def release_client_cuda_memory(model: Optional[torch.nn.Module] = None) -> None:
    """Release memory after a client update, unless client GPU persistence is enabled."""
    if not bool(args.keep_client_cuda_memory):
        release_cuda_memory(model)



def normalize_alg(alg: str) -> str:
    return ALGORITHM_ALIASES.get(str(alg).strip().lower(), str(alg).strip())


def normalize_model_name(name: str) -> str:
    name = str(name).strip().lower()
    name = name.replace("-", "_").replace(" ", "_")
    name = name.replace("gpt_2", "gpt2")

    aliases = {
        "gpt2_small": "gpt2_small",
        "gpt2_medium": "gpt2_medium",
        "gpt2_large": "gpt2_large",
        "llama_60m": "llama_60m",
        "llama_130m": "llama_130m",
        "llama_350m": "llama_350m",
        "llama_1b": "llama_1b",
        "nanogpt": "nanogpt",
        "nano_gpt": "nanogpt",
        "modded_nanogpt": "nanogpt",
    }
    return aliases.get(name, name)


def is_gpt2_model(name: str) -> bool:
    return normalize_model_name(name) in {"gpt2_small", "gpt2_medium", "gpt2_large"}


def is_nanogpt_model(name: str) -> bool:
    return normalize_model_name(name) == "nanogpt"


def resolve_tokenizer_name_or_path(model_name: Optional[str] = None) -> str:
    if args.tokenizer_name_or_path is not None and str(args.tokenizer_name_or_path).strip():
        return args.tokenizer_name_or_path

    model_name = normalize_model_name(model_name or args.CNN)

    if is_nanogpt_model(model_name):
        return "./gpt2-tokenizer"

    if is_gpt2_model(model_name):
        return args.gpt2_tokenizer_name_or_path

    tokenizer_path = str(args.llama_tokenizer_name_or_path)
    if os.path.isdir(tokenizer_path):
        return tokenizer_path
    # ``tiny_llama`` was an optional repository-local tokenizer.  Do not pass
    # a missing absolute path to Transformers, which interprets it as an HF
    # repository id and raises a confusing Repo-id error.  Prefer the local
    # LLaMA tokenizer shipped in the user's model cache when available.
    local_llama = REPOSITORY_ROOT / "models" / "Llama-3.2-1B-Instruct"
    if local_llama.is_dir():
        return str(local_llama)
    return "meta-llama/Llama-3.2-1B-Instruct"


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def trainable_state_dict(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    model_for_state = model
    trainable_keys = {name for name, p in model_for_state.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu().clone() for k, v in model_for_state.state_dict().items() if k in trainable_keys}


def full_state_dict(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    model_for_state = model
    return {k: v.detach().cpu().clone() for k, v in model_for_state.state_dict().items()}


def load_trainable_state_dict(model: torch.nn.Module, weights: Dict[str, torch.Tensor]) -> None:
    safe_load_state_dict(model, weights, trainable_only=True, strict=False)


def use_trainable_communication(alg: str) -> bool:
    alg = normalize_alg(alg)
    return args.lora == 1 or alg == "FedIT"


def _llm_fedlore_target(name: str) -> bool:
    return name.endswith((
        "self_attn.q_proj.weight", "self_attn.k_proj.weight",
        "self_attn.v_proj.weight", "self_attn.o_proj.weight",
        "attn.c_attn.weight", "attn.c_proj.weight",
    ))


def _is_galore_projection_parameter(name: str, parameter: torch.Tensor) -> bool:
    """Return whether a parameter belongs to GaLore's official target range."""
    if parameter.ndim != 2 or not name.endswith(".weight"):
        return False
    lowered = name.lower()
    return ".attn." in lowered or ".self_attn." in lowered or ".mlp." in lowered


def initialize_llm_fedlore_bases(model: torch.nn.Module, rank: int, seed: int, scope: str):
    """Initialize shared projections for every trainable 2-D LLaMA/GPT weight."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    bases = {}
    for name, parameter in model.named_parameters():
        # ``all`` means all attention/MLP Linear weights, matching the
        # official GaLore implementation; embeddings and lm_head are never
        # projected.  ``targets`` keeps the narrower q/k/v/o target set.
        projected = _is_galore_projection_parameter(name, parameter) if scope == "all" else (
            parameter.ndim == 2 and name.endswith(".weight") and _llm_fedlore_target(name)
        )
        # FedLore now trains every parameter.  Matrix weights use a shared
        # low-rank basis; vectors (bias/normalization) are dense auxiliaries.
        parameter.requires_grad_(True)
        if projected:
            width = min(int(rank), parameter.shape[0], parameter.flatten(1).shape[1])
            basis, _ = torch.linalg.qr(torch.randn(parameter.shape[0], width, generator=generator))
            bases[name] = basis.contiguous()
    if not bases:
        raise ValueError("FedLore found no projected LLM matrices")
    return bases

from transformers import LlamaConfig
from typing import Optional

def build_llama_config(
    name: str,
    seq_len: int = 1024,
    vocab_size: Optional[int] = None,
) -> LlamaConfig:
    """
    Build LLaMA configs aligned with GaLore official settings.
    All models use vocab_size=32000, max_position_embeddings=1024.
    """
    name = name.lower()

    # Match the official GaLore LLaMA JSON configs.  Training workers disable
    # ``use_cache`` after construction because KV caching is incompatible with
    # gradient checkpointing, but the model architecture itself follows the
    # upstream config.
    common = dict(
        vocab_size=int(vocab_size or 32000),
        max_position_embeddings=int(seq_len),
        hidden_act="silu",
        initializer_range=0.02,
        rms_norm_eps=1e-6,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=-1,
        use_cache=True,
    )


    # 模型尺寸参数
    configs = {
        "llama_60m": dict(
            hidden_size=512,
            intermediate_size=1376,
            num_hidden_layers=8,
            num_attention_heads=8,
            num_key_value_heads=8,
        ),
        "llama_130m": dict(
            hidden_size=768,
            intermediate_size=2048,
            num_hidden_layers=12,
            num_attention_heads=12,
            num_key_value_heads=12,
        ),
        "llama_350m": dict(
            hidden_size=1024,
            intermediate_size=2736,
            num_hidden_layers=24,
            num_attention_heads=16,
            num_key_value_heads=16,
        ),
        "llama_1b": dict(
            hidden_size=2048,
            intermediate_size=5461,
            num_hidden_layers=24,
            num_attention_heads=32,
            num_key_value_heads=32,
        ),
    }

    if name not in configs:
        raise ValueError(f"Unknown LLaMA config: {name}. Available: {list(configs.keys())}")

    cfg = dict(common)
    cfg.update(configs[name])
    return LlamaConfig(**cfg)


def build_gpt2_config(
    name: str,
    vocab_size: int,
    seq_len: int = 1024,
    bos_token_id: Optional[int] = None,
    eos_token_id: Optional[int] = None,
    pad_token_id: Optional[int] = None,
) -> GPT2Config:
    name = normalize_model_name(name)

    configs = {
        "gpt2_small": dict(
            n_embd=768,
            n_layer=12,
            n_head=12,
        ),
        "gpt2_medium": dict(
            n_embd=1024,
            n_layer=24,
            n_head=16,
        ),
        "gpt2_large": dict(
            n_embd=1280,
            n_layer=36,
            n_head=20,
        ),
    }

    if name not in configs:
        raise ValueError(f"Unknown GPT-2 config: {name}. Available: {list(configs.keys())}")

    n_positions = max(int(seq_len), int(seq_len))

    cfg = dict(
        vocab_size=int(vocab_size),
        n_positions=n_positions,
        n_ctx=n_positions,
        activation_function="gelu_new",
        resid_pdrop=0.1,
        embd_pdrop=0.1,
        attn_pdrop=0.1,
        layer_norm_epsilon=1e-5,
        initializer_range=0.02,
        bos_token_id=bos_token_id if bos_token_id is not None else eos_token_id,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
        use_cache=False,
    )
    cfg.update(configs[name])
    return GPT2Config(**cfg)



def build_nanogpt_config(
    vocab_size: int,
    seq_len: int = 1024,
) -> GPTConfig:
    """Build the standard NanoGPT / GPT-2-small 124M config."""
    return GPTConfig(
        vocab_size=int(vocab_size),
        block_size=int(seq_len),
        n_layer=12,
        n_head=12,
        n_embd=768,
        dropout=0.0,
        bias=True,
    )


class NanoGPTForHF(nn.Module):
    """HuggingFace-Trainer-compatible wrapper around nano_gpt.GPT.

    nano_gpt.GPT.forward(idx, targets) returns (logits, loss) and expects
    ignored labels to be -1. This wrapper accepts HF-style input_ids / labels,
    converts label ignore_index -100 -> -1, and shifts labels for causal LM.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        # Trainer expects a Hugging Face config; GPT keeps its native config.
        self.config = GPT2Config(
            vocab_size=config.vocab_size,
            n_positions=config.block_size,
            n_ctx=config.block_size,
            n_embd=config.n_embd,
            n_layer=config.n_layer,
            n_head=config.n_head,
            resid_pdrop=config.dropout,
            embd_pdrop=config.dropout,
            attn_pdrop=config.dropout,
            activation_function="gelu",
            use_cache=False,
            tie_word_embeddings=True,
            block_size=config.block_size,
            bias=config.bias,
        )
        self.generation_config = None
        self.model = GPT(config)

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        targets = None
        if labels is not None:
            targets = labels.clone()
            targets = targets.masked_fill(targets.eq(-100), -1)
            shifted = torch.full_like(targets, -1)
            shifted[:, :-1] = targets[:, 1:]
            targets = shifted

        logits, loss = self.model(input_ids, targets=targets)
        return CausalLMOutputWithPast(loss=loss, logits=logits)

    def gradient_checkpointing_enable(self, *args, **kwargs):
        return None

    def get_input_embeddings(self):
        return self.model.transformer.wte

    def set_input_embeddings(self, value):
        self.model.transformer.wte = value
        self.model.lm_head.weight = self.model.transformer.wte.weight

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        return {"input_ids": input_ids}


def build_model_config(name: str, tokenizer, seq_len: int):
    name = normalize_model_name(name)

    if is_nanogpt_model(name):
        return build_nanogpt_config(
            vocab_size=len(tokenizer),
            seq_len=seq_len,
        )

    if is_gpt2_model(name):
        return build_gpt2_config(
            name=name,
            vocab_size=len(tokenizer),
            seq_len=seq_len,
            bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

    config = build_llama_config(
        name=name,
        seq_len=seq_len,  # 只保留 seq_len
        vocab_size=len(tokenizer),
    )
    config.pad_token_id = tokenizer.pad_token_id
    return config

def build_lora_config(rank: int, model_name: str) -> LoraConfig:
    model_name = normalize_model_name(model_name)

    if is_nanogpt_model(model_name):
        return LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=rank,
            lora_alpha=rank,
            lora_dropout=0.05,
            target_modules=["c_attn", "c_proj", "c_fc"],
            modules_to_save=None,
            bias="none",
        )

    if is_gpt2_model(model_name):
        return LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=rank,
            lora_alpha=rank,
            lora_dropout=0.1,
            target_modules=["c_attn", "c_proj", "c_fc"],
            modules_to_save=None,
            bias="none",
            fan_in_fan_out=True,
        )

    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=rank,
        lora_alpha=rank,
        lora_dropout=0.1,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"],
        modules_to_save=None,
        bias="none",
    )


def init_tokenizer(model_name: Optional[str] = None):
    tokenizer_path = resolve_tokenizer_name_or_path(model_name)

    tok = AutoTokenizer.from_pretrained(tokenizer_path, use_fast=True)

    resolved_model = normalize_model_name(model_name or args.CNN)
    if tok.eos_token_id is None and (
        is_nanogpt_model(resolved_model) or is_gpt2_model(resolved_model)
    ):
        # Some local tokenizer exports omit the special-token mapping.
        # Reuse GPT-2's existing token rather than extending its vocabulary.
        if "<|endoftext|>" in tok.get_vocab():
            tok.eos_token = "<|endoftext|>"
    if tok.eos_token_id is None:
        raise ValueError(
            f"Tokenizer {tokenizer_path!r} has no EOS token; "
            "restore its special-token configuration before packing documents."
        )
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    tok.model_max_length = 10 ** 9

    print(f"[Info] Using tokenizer: {tokenizer_path}")

    return tok


def build_model(config, peft_config: Optional[LoraConfig]) -> torch.nn.Module:
    set_random_seed(args.seed)

    if GPTConfig is not None and isinstance(config, GPTConfig):
        model = NanoGPTForHF(config)
    elif isinstance(config, GPT2Config):
        model = GPT2LMHeadModel(config)
    elif isinstance(config, LlamaConfig):
        model = LlamaForCausalLM(config)
    else:
        raise ValueError(f"Unsupported model config type: {type(config)}")

    if peft_config is not None:
        model = get_peft_model(model, peft_config)

    return model


class SkipTorchIterableDataset(IterableDataset):
    def __init__(self, base_iterable: Iterable, skip_n: int):
        self.base_iterable = base_iterable
        self.skip_n = int(skip_n)

    def __iter__(self):
        return itertools.islice(iter(self.base_iterable), self.skip_n, None)


def trainer_tokenizer_kwargs(tokenizer):
    # Transformers renamed this argument; select the installed API explicitly.
    parameters = inspect.signature(Trainer.__init__).parameters
    key = "processing_class" if "processing_class" in parameters else "tokenizer"
    return {key: tokenizer}


class FiniteLossTrainer(Trainer):
    """Zero non-finite gradient entries and continue local training."""
    def training_step(self, model, inputs, num_items_in_batch=None):
        training_step_params = inspect.signature(super().training_step).parameters
        if "num_items_in_batch" in training_step_params:
            loss = super().training_step(
                model, inputs, num_items_in_batch=num_items_in_batch
            )
        else:
            loss = super().training_step(model, inputs)
        invalid = []
        for name, param in model.named_parameters():
            grad = param.grad
            if grad is None:
                continue
            finite = torch.isfinite(grad)
            if not finite.all().item():
                bad_count = int((~finite).sum().item())
                grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
                invalid.append(f"{name}:{bad_count}")
        if invalid:
            print(
                f"[Warning] Repaired non-finite gradients: "
                f"context={getattr(self, 'numerical_context', None)}, "
                f"local_step={self.state.global_step}, params={';'.join(invalid[:8])}",
                flush=True,
            )
        return loss

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        result = super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
        loss = result[0] if return_outputs else result
        if not torch.isfinite(loss.detach()).all().item():
            bad_parameter = next(
                (name for name, param in model.named_parameters()
                 if not torch.isfinite(param.detach()).all().item()), None
            )
            labels = inputs.get("labels")
            valid_labels = int(labels[..., 1:].ne(-100).sum().item()) if labels is not None else None
            raise FloatingPointError(
                f"Non-finite loss: pid={os.getpid()}, context={getattr(self, 'numerical_context', None)}, "
                f"local_step={self.state.global_step}, loss={loss.detach().float().item()}, "
                f"first_bad_parameter={bad_parameter}, valid_shifted_labels={valid_labels}"
            )
        return result


@dataclass
class CausalCollator:
    pad_token_id: int

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        input_ids = torch.tensor([f["input_ids"] for f in features], dtype=torch.long)
        attention_mask = torch.tensor([f["attention_mask"] for f in features], dtype=torch.long)
        labels = torch.tensor([f["labels"] for f in features], dtype=torch.long)
        labels = labels.masked_fill(attention_mask.eq(0), -100)
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


class LossTrackingCallback(TrainerCallback):
    def __init__(self, verbose: bool = False):
        self.losses: List[float] = []
        self.verbose = verbose

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            loss = float(logs["loss"])
            self.losses.append(loss)

    def average(self) -> Optional[float]:
        return sum(self.losses) / len(self.losses) if self.losses else None


class MaterializedSliceDataset(tud.Dataset):
    def __init__(self, iterator: Iterable, n: int, max_tries_mul: int = 20):
        self.data: List[Dict[str, Any]] = []
        max_tries = int(n) * max_tries_mul
        it = iter(iterator)
        tries = 0
        while len(self.data) < int(n) and tries < max_tries:
            tries += 1
            try:
                ex = next(it)
            except StopIteration:
                break
            if isinstance(ex, dict) and ex.get("input_ids"):
                self.data.append(ex)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.data[idx]


_C4_TRAIN_FILES: Optional[List[str]] = None


def get_c4_train_files() -> List[str]:
    global _C4_TRAIN_FILES
    if _C4_TRAIN_FILES is None:
        _C4_TRAIN_FILES = sorted(glob.glob(args.local_c4_glob))
        if not _C4_TRAIN_FILES:
            raise FileNotFoundError(f"No C4 train files matched: {args.local_c4_glob}")
    return _C4_TRAIN_FILES


def get_all_columns(ds, fallback_text_col: str) -> List[str]:
    if getattr(ds, "column_names", None):
        return list(ds.column_names)
    if getattr(ds, "features", None):
        return list(ds.features.keys())
    try:
        return list(next(iter(ds)).keys())
    except Exception:
        return [fallback_text_col]


def tokenize_and_group_streaming_dataset(ds):
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("Cannot pack documents without a valid tokenizer.eos_token_id")
    seq_len = args.seq_len
    text_col = args.text_column

    def tokenize_batch(examples):
        out = tokenizer(
            examples[text_col],
            add_special_tokens=False,
            return_attention_mask=False,
            truncation=False,
        )
        out["input_ids"] = [ids + [eos_id] for ids in out["input_ids"]]
        return out

    def group_texts(examples):
        tokens = list(itertools.chain.from_iterable(examples["input_ids"]))
        total_len = (len(tokens) // seq_len) * seq_len
        if total_len == 0:
            return {"input_ids": [], "labels": [], "attention_mask": []}
        tokens = tokens[:total_len]
        blocks = [tokens[i:i + seq_len] for i in range(0, total_len, seq_len)]
        return {
            "input_ids": blocks,
            "labels": blocks.copy(),
            "attention_mask": [[1] * seq_len for _ in blocks],
        }

    original_cols = get_all_columns(ds, fallback_text_col=text_col)
    ds = ds.map(tokenize_batch, batched=True, batch_size=args.map_batch_size, remove_columns=original_cols)
    return ds.map(group_texts, batched=True, batch_size=64)


def get_client_dataset(client_id: int, skip_samples: int = 0):
    try:
        files = get_c4_train_files()
    except FileNotFoundError:
        # Match the evaluation fallback when local C4 shards have not been
        # prepared.  IterableDataset.shard keeps each client on a disjoint
        # deterministic stream without materializing C4.
        ds = load_dataset("allenai/c4", "en", split="train", streaming=True)
        if hasattr(ds, "shard"):
            ds = ds.shard(num_shards=args.num_workers, index=client_id)
    else:
        client_files = files[client_id::args.num_workers]
        if not client_files:
            raise ValueError(f"Client {client_id} has no C4 shards; reduce --num_workers or supply more shards")
        ds = load_dataset("json", data_files={"train": client_files}, split="train", streaming=True)
    if args.take_text_samples > 0:
        ds = ds.take(args.take_text_samples)
    ds = tokenize_and_group_streaming_dataset(ds)
    if skip_samples > 0:
        ds = ds.skip(skip_samples) if hasattr(ds, "skip") else SkipTorchIterableDataset(ds, skip_samples)
    return ds


def get_eval_dataset_c4():
    validation_files = sorted(glob.glob(args.local_c4_val_glob))
    if validation_files:
        ds = load_dataset(
            "json", data_files={"validation": validation_files},
            split="validation", streaming=True,
        )
    else:
        # The local setup contains train shards but not the separate C4
        # validation split.  Use one local shard for a deterministic smoke
        # evaluation instead of blocking indefinitely on a remote validation
        # stream.  A real validation glob still takes precedence above.
        try:
            train_files = get_c4_train_files()
        except FileNotFoundError:
            train_files = []
        if train_files:
            ds = load_dataset(
                "json", data_files={"validation": train_files[-1:]},
                split="validation", streaming=True,
            )
        else:
            try:
                ds = load_dataset("allenai/c4", "en", split="validation", streaming=True)
            except Exception as exc:
                raise FileNotFoundError(
                    f"No C4 validation files match {args.local_c4_val_glob!r} and no local train shards found."
                ) from exc
    return tokenize_and_group_streaming_dataset(ds)


@torch.no_grad()
def compute_ppl(model, eval_ds, collator, device, max_batches: int, batch_size: int) -> Tuple[float, float, int, int]:
    model.eval().to(device)
    loader = DataLoader(eval_ds, batch_size=batch_size, collate_fn=collator)

    total_nll = 0.0
    total_tokens = 0
    n_batches = 0

    for batch in loader:
        if max_batches and n_batches >= max_batches:
            break
        n_batches += 1

        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        mask = shift_labels.ne(-100)
        token_count = int(mask.sum().item())
        if token_count == 0:
            continue

        loss_per_token = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="none",
            ignore_index=-100,
        ).view_as(shift_labels)

        total_nll += float((loss_per_token * mask).sum().item())
        total_tokens += token_count

    if total_tokens == 0:
        raise ValueError("Evaluation dataset contains no valid next-token targets")
    avg_nll = total_nll / total_tokens
    if not math.isfinite(avg_nll):
        raise FloatingPointError(f"Non-finite evaluation NLL: {avg_nll}")
    return avg_nll, math.exp(avg_nll) if avg_nll < 700 else float('inf'), total_tokens, n_batches






class DataWorker(RoundWorkerMixin):
    def __init__(self, pid: int, config):
        configure(config, worker=True)
        torch.set_num_threads(args.worker_cpus)
        self.pid = pid

        hf_logging.set_verbosity_error()
        datasets_logging.set_verbosity_error()
        logging.getLogger("transformers").setLevel(logging.ERROR)
        logging.getLogger("datasets").setLevel(logging.ERROR)
        warnings.filterwarnings("ignore", message=".*max_steps is given.*")
        warnings.filterwarnings("ignore", message=".*will override any value given in num_train_epochs.*")

        global tokenizer, device, use_bf16, use_fp16
        tokenizer = init_tokenizer(args.CNN)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_bf16 = (
            bool(args.bf16) if args.bf16 is not None
            else torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        ) and torch.cuda.is_available()
        use_fp16 = (
            bool(args.fp16) if args.fp16 is not None
            else torch.cuda.is_available() and not use_bf16
        ) and torch.cuda.is_available() and not use_bf16

        local_config = build_model_config(args.CNN, tokenizer=tokenizer, seq_len=args.seq_len)
        print(f"[Info] worker={self.pid} device={device} bf16={use_bf16} fp16={use_fp16}", flush=True)
        local_peft_config = build_lora_config(args.r, args.CNN) if args.lora == 1 else None
        self.model = build_model(local_config, local_peft_config)

        self.client_iters: Dict[int, Iterable] = {}
        self.client_ds: Dict[int, Any] = {}
        self.persistent_optimizer_states: Dict[str, Dict[str, Any]] = {}

    def initialize_weights(self, weights):
        self.model.load_state_dict(weights)
        self.model.config.use_cache = False

    def release_cuda(self):
        """Move the persistent actor model off GPU before server-side evaluation."""
        release_cuda_memory(self.model)
        return True

    def _trainable_params(self) -> List[torch.nn.Parameter]:
        model_for_state = self.model
        return [p for p in model_for_state.parameters() if p.requires_grad]

    def _trainable_param_items(self) -> List[Tuple[str, torch.nn.Parameter]]:
        model_for_state = self.model
        return [(name, p) for name, p in model_for_state.named_parameters() if p.requires_grad]

    def _get_client_iter(self, client_id: int):
        if client_id not in self.client_iters:
            self.client_ds[client_id] = get_client_dataset(client_id)
            self.client_iters[client_id] = iter(self.client_ds[client_id])
        return self.client_iters[client_id]

    def _load_weights(self, weights: Dict[str, torch.Tensor], trainable_only: bool) -> None:
        model_for_state = self.model
        if trainable_only:
            safe_load_state_dict(self.model, weights, trainable_only=True, strict=False)
        else:
            safe_load_state_dict(self.model, weights, trainable_only=False, strict=False)
        if args.model_parallel_gpus > 1:
            if not getattr(self.model, "hf_device_map", None):
                from accelerate import dispatch_model
                count = args.model_parallel_gpus
                if torch.cuda.device_count() < count:
                    raise RuntimeError("Ray actor has too few visible GPUs for model parallelism")
                layers = len(self.model.model.layers)
                device_map = {"model.embed_tokens": 0, "model.norm": count - 1, "lm_head": count - 1}
                device_map.update({f"model.layers.{i}": min(i * count // layers, count - 1)
                                   for i in range(layers)})
                self.model = dispatch_model(self.model, device_map=device_map,
                                            skip_keys=["past_key_values"])
                print(f"[Info] worker={self.pid} model device map: {device_map}", flush=True)
        else:
            self.model.to(device)

    def _training_args(self, lr: float, max_steps: int, adam_beta2: float) -> TrainingArguments:
        return TrainingArguments(
            output_dir=os.path.join(args.output_dir, f"worker_{self.pid}"),
            disable_tqdm=True,
            per_device_train_batch_size=args.per_device_train_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            learning_rate=lr,
            weight_decay=args.weight_decay,
            warmup_steps=args.warmup_steps,
            max_steps=max_steps,
            lr_scheduler_type="constant",
            logging_strategy="steps",
            logging_steps=args.logging_steps,
            log_level="error",
            log_level_replica="error",
            save_strategy="no",
            eval_strategy="no",
            bf16=use_bf16,
            fp16=use_fp16,
            optim="adamw_torch",
            adam_beta1=args.beta1,
            adam_beta2=adam_beta2,
            adam_epsilon=1e-8,
            max_grad_norm=(args.fedlore_grad_clip if args.fedlore_grad_clip > 0 else 1.0),
            gradient_checkpointing=bool(args.gradient_checkpointing),
            gradient_checkpointing_kwargs={"use_reentrant": False},
            report_to="none",
            remove_unused_columns=False,
            dataloader_num_workers=0,
            dataloader_pin_memory=torch.cuda.is_available(),
        )

    def _prepare_local_train(self, client_id: int, lr: float, adam_beta2: float,
                             local_steps: Optional[int] = None):
        micro_bs = args.per_device_train_batch_size
        grad_acc = args.gradient_accumulation_steps
        steps = args.max_steps if local_steps is None else int(local_steps)
        if steps < 1:
            raise ValueError("local_steps must be positive")
        need_samples = steps * micro_bs * grad_acc
        train_slice = MaterializedSliceDataset(self._get_client_iter(client_id), need_samples)
        max_steps_possible = len(train_slice) // (micro_bs * grad_acc)
        if max_steps_possible <= 0:
            # A streaming client iterator is finite. Once a client has consumed
            # its domain partition, start a fresh pass instead of aborting the
            # whole Ray round. This preserves the requested local update size.
            self.client_iters.pop(client_id, None)
            self.client_ds.pop(client_id, None)
            train_slice = MaterializedSliceDataset(self._get_client_iter(client_id), need_samples)
            max_steps_possible = len(train_slice) // (micro_bs * grad_acc)
        if max_steps_possible <= 0:
            raise ValueError(
                f"Client {client_id} partition has fewer than one update: "
                f"blocks={len(train_slice)}, required={micro_bs * grad_acc}.")
        return train_slice, self._training_args(lr, min(steps, max_steps_possible), adam_beta2)

    def _make_adamw_optimizer(self, lr: float, adam_beta2: float) -> torch.optim.Optimizer:
        return torch.optim.AdamW(
            self._trainable_params(),
            lr=lr,
            weight_decay=args.weight_decay,
            betas=(args.beta1, adam_beta2),
            eps=1e-8,
            amsgrad=False,
        )


    @staticmethod
    def _move_nested_to_device(obj: Any, target_device: torch.device, clone: bool = True) -> Any:
        if torch.is_tensor(obj):
            out = obj.detach().to(target_device)
            return out.clone() if clone else out
        if isinstance(obj, dict):
            return {k: DataWorker._move_nested_to_device(v, target_device, clone=clone) for k, v in obj.items()}
        if isinstance(obj, list):
            return [DataWorker._move_nested_to_device(v, target_device, clone=clone) for v in obj]
        if isinstance(obj, tuple):
            return tuple(DataWorker._move_nested_to_device(v, target_device, clone=clone) for v in obj)
        return obj

    def _optimizer_cache_key(self, alg: str, client_id: int, optimizer_name: str = "") -> str:
        return f"{normalize_alg(alg)}::{optimizer_name}::client{int(client_id)}"

    def _load_persistent_optimizer_state(
        self,
        optimizer: Optional[torch.optim.Optimizer],
        cache_key: str,
    ) -> None:
        if not bool(args.persistent_optimizer_state) or optimizer is None:
            return
        saved_state = self.persistent_optimizer_states.get(cache_key)
        if not saved_state:
            return

        current_group_options = []
        for group in optimizer.param_groups:
            current_group_options.append({k: v for k, v in group.items() if k != "params"})

        # Optimizer.load_state_dict places each state tensor on its parameter's
        # device, including when a client spans several GPUs.
        if args.model_parallel_gpus > 1:
            optimizer.load_state_dict(saved_state)
        else:
            optimizer.load_state_dict(self._move_nested_to_device(saved_state, device, clone=True))

        for group, options in zip(optimizer.param_groups, current_group_options):
            for k, v in options.items():
                if k != "params":
                    group[k] = v

    def _save_persistent_optimizer_state(
        self,
        optimizer: Optional[torch.optim.Optimizer],
        cache_key: str,
    ) -> None:
        if not bool(args.persistent_optimizer_state) or optimizer is None:
            return
        self.persistent_optimizer_states[cache_key] = self._move_nested_to_device(
            optimizer.state_dict(), torch.device("cpu"), clone=True
        )

    def _make_optimizer(self, name: str, lr: float, adam_beta2: Optional[float] = None,
                        dense_lr_mult: float = 0.2):
        params = self._trainable_params()
        if name == "adamw":
            if bool(args.persistent_optimizer_state):
                return self._make_adamw_optimizer(lr, args.beta2 if adam_beta2 is None else adam_beta2)
            return None
        if name == "sgd":
            return torch.optim.SGD(params, lr=lr, momentum=0.0, weight_decay=args.weight_decay)
        if name == "galore":
            from galore_torch import GaLoreAdamW
            head, galore, other = [], [], []
            dense_lr = lr * dense_lr_mult
            for param_name, parameter in self.model.named_parameters():
                if not parameter.requires_grad:
                    continue
                if "head" in param_name.lower() or "classifier" in param_name.lower():
                    head.append(parameter)
                elif self._is_galore_projection_parameter(param_name, parameter):
                    galore.append(parameter)
                else:
                    other.append(parameter)
            groups = []
            if head:
                groups.append({"params": head, "lr": dense_lr})
            if galore:
                groups.append({"params": galore, "lr": lr, "rank": args.r,
                               "update_proj_gap": args.K, "scale": 1, "proj_type": "std"})
            if other:
                # Dense parameters use a conservative learning rate while
                # projected GaLore matrices keep the round learning rate.
                groups.append({"params": other, "lr": dense_lr})
            return GaLoreAdamW(groups, betas=(0.9, 0.999), weight_decay=0.0)
        raise ValueError(f"Unknown optimizer: {name}")

    @staticmethod
    def _is_galore_projection_parameter(name: str, parameter: torch.Tensor) -> bool:
        """Match the official GaLore target range.

        GaLore's reference LLaMA code applies projection to Linear weights in
        attention and MLP blocks (module names containing ``attn`` or ``mlp``),
        not to embeddings, lm_head, RMSNorm, or other one-dimensional tensors.
        Keeping this predicate name-based also works for both HF LLaMA
        (``self_attn``/``mlp``) and GPT-2 (``attn``/``mlp``) parameter names.
        """
        return _is_galore_projection_parameter(name, parameter)


    def _algo_spec(self, alg: str) -> Tuple[str, float, str]:
        alg = normalize_alg(alg)
        table = {
            "FedAvg": ("adamw", 0.99, "[FedAvg] "),
            "Local_Galore": ("galore", 0.99, "[Local-GaLore] "),
            "FedIT": ("adamw", 0.99, "[FedIT] "),
        }

        if alg not in table:
            raise ValueError(f"Unsupported algorithm: {alg}. Supported: {sorted(SUPPORTED_ALGS)}")

        return table[alg]

    def _local_train_fedlore2(self, weights, client_id, lr, bases):
        """Train all parameters with GaLoreAdamW and send FedLore coordinates."""
        self._load_weights(weights, trainable_only=False)
        for _, parameter in self.model.named_parameters():
            parameter.requires_grad_(True)
        # Keep the local optimization budget identical to Local_Galore.
        # ``K`` controls the GaLore projection refresh gap; it should not
        # silently change the number of Trainer update steps.
        train_slice, train_args = self._prepare_local_train(
            client_id, lr, args.beta2, local_steps=args.max_steps)
        train_args.max_grad_norm = 1.0
        optimizer = self._make_optimizer("galore", lr, args.beta2)
        optimizer_cache_key = self._optimizer_cache_key("FedLore2", client_id, "FedLore2")
        self._load_persistent_optimizer_state(optimizer, optimizer_cache_key)
        trainer = FiniteLossTrainer(
            model=self.model,
            args=train_args,
            train_dataset=train_slice,
            data_collator=CausalCollator(tokenizer.pad_token_id),
            **trainer_tokenizer_kwargs(tokenizer),
            optimizers=(optimizer, None),
            callbacks=[LossTrackingCallback()],
        )
        trainer.numerical_context = f"FedLore2/client={client_id}"
        trainer.remove_callback(PrinterCallback)
        train_output = trainer.train()
        self._save_persistent_optimizer_state(optimizer, optimizer_cache_key)
        coordinates, candidates, dense = {}, {}, {}
        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad:
                continue
            raw_delta = (parameter.detach() - weights[name].to(parameter.device)).float()
            if name in bases:
                delta_matrix = raw_delta.flatten(1)
                coordinates[name] = (bases[name].to(delta_matrix.device).T @ delta_matrix).cpu()
                candidates[name] = compute_projection(
                    delta_matrix, bases[name].shape[1], args.fedlore_svd_method).cpu()
            else:
                dense[name] = raw_delta.cpu()
        parameter_names = set(dict(self.model.named_parameters()))
        buffers = {name: value.detach().cpu().clone() for name, value in self.model.state_dict().items()
                   if name not in parameter_names}
        delta = dict(coordinates=coordinates, candidates=candidates, dense=dense, buffers=buffers)
        avg_loss = getattr(train_output, "training_loss", float("nan"))
        del trainer, optimizer, train_output, train_slice, train_args
        release_client_cuda_memory(self.model)
        return delta, float(avg_loss)

    def _local_train_fedlore(self, weights, client_id, lr):
        """Local-GaLore training with FedLore2 low-rank uplink.

        FedLore is intentionally aligned with the Local GaLore baseline for
        its local optimization: the same GaLoreAdamW parameter groups, native
        Trainer loop, projection refresh gap, and gradient accumulation are
        used.  The only difference is the wire format: projected endpoint
        deltas are compressed to ``(P, Z)`` before being returned.
        """
        self._load_weights(weights, trainable_only=False)
        for _, parameter in self.model.named_parameters():
            parameter.requires_grad_(True)
        train_slice, train_args = self._prepare_local_train(
            client_id, lr, args.beta2, local_steps=args.max_steps)
        train_args.max_grad_norm = 1.0
        optimizer = self._make_optimizer("galore", lr, args.beta2, dense_lr_mult=1.0)
        trainer = FiniteLossTrainer(
            model=self.model,
            args=train_args,
            train_dataset=train_slice,
            data_collator=CausalCollator(tokenizer.pad_token_id),
            **trainer_tokenizer_kwargs(tokenizer),
            optimizers=(optimizer, None),
            callbacks=[LossTrackingCallback()],
        )
        trainer.numerical_context = f"FedLore/client={client_id}"
        optimizer_cache_key = self._optimizer_cache_key("FedLore", client_id, "FedLore")
        self._load_persistent_optimizer_state(optimizer, optimizer_cache_key)
        trainer.remove_callback(PrinterCallback)
        train_output = trainer.train()
        self._save_persistent_optimizer_state(optimizer, optimizer_cache_key)
        avg_loss = getattr(train_output, "training_loss", float("nan"))

        after = full_state_dict(self.model)
        payload = {}
        parameter_map = dict(self.model.named_parameters())
        for name, value in after.items():
            delta = (value - weights[name].cpu()).float()
            parameter = parameter_map.get(name)
            if parameter is not None and self._is_galore_projection_parameter(name, parameter):
                matrix = delta.flatten(1)
                rank = min(args.r, *matrix.shape)
                basis = compute_projection(matrix, rank, method=args.fedlore_svd_method)
                payload[f"{LOCAL_GALORE_PREFIX}{name}::P"] = basis.cpu()
                payload[f"{LOCAL_GALORE_PREFIX}{name}::Z"] = (basis.T @ matrix).cpu()
            else:
                payload[name] = delta
        del trainer, optimizer, train_output, train_slice, train_args
        release_client_cuda_memory(self.model)
        return payload, float(avg_loss)

    def _local_train_local_galore(self, weights, client_id, lr):
        """Reference Local GaLore: GaLoreAdamW + native Trainer + dense FedAvg."""
        self._load_weights(weights, trainable_only=False)
        for _, parameter in self.model.named_parameters():
            parameter.requires_grad_(True)
        train_slice, train_args = self._prepare_local_train(
            client_id, lr, args.beta2, local_steps=args.max_steps)
        # Match FedLore_llama.py: Trainer performs native gradient accumulation
        # and the supplied GaLoreAdamW performs projection internally.
        train_args.max_grad_norm = 1.0
        optimizer = self._make_optimizer("galore", lr, args.beta2)
        trainer = FiniteLossTrainer(
            model=self.model,
            args=train_args,
            train_dataset=train_slice,
            data_collator=CausalCollator(tokenizer.pad_token_id),
            **trainer_tokenizer_kwargs(tokenizer),
            optimizers=(optimizer, None),
            callbacks=[LossTrackingCallback()],
        )
        trainer.numerical_context = f"Local_Galore/client={client_id}"
        trainer.remove_callback(PrinterCallback)
        train_output = trainer.train()
        avg_loss = getattr(train_output, "training_loss", float("nan"))
        after = full_state_dict(self.model)
        if args.local_galore_comm == "dense":
            payload = {name: value - weights[name].cpu()
                       for name, value in after.items()}
        else:
            payload = {}
            for name, value in after.items():
                delta = (value - weights[name].cpu()).float()
                parameter = dict(self.model.named_parameters()).get(name)
                if parameter is not None and parameter.ndim == 2:
                    matrix = delta.flatten(1)
                    rank = min(args.r, *matrix.shape)
                    basis = compute_projection(matrix, rank, method="full")
                    payload[f"{LOCAL_GALORE_PREFIX}{name}::P"] = basis
                    payload[f"{LOCAL_GALORE_PREFIX}{name}::Z"] = basis.T @ matrix
                else:
                    payload[name] = delta
        del trainer, optimizer, train_output, train_slice, train_args
        self.model.to("cpu")
        torch.cuda.empty_cache()
        return payload, float(avg_loss)

    def update(
        self,
        alg: str,
        weights: Dict[str, torch.Tensor],
        client_id: int,
        lr: float,
        verbose: bool = False,
        fedlore_bases: Optional[Dict[str, torch.Tensor]] = None,
    ):
        alg = normalize_alg(alg)
        if alg == "Local_Galore":
            if args.lora != 0:
                raise ValueError("Local_Galore requires --lora 0")
            return self._local_train_local_galore(weights, client_id, lr)
        if alg == "FedLore":
            if args.lora != 0:
                raise ValueError("FedLore requires --lora 0")
            return self._local_train_fedlore(weights, client_id, lr)
        if alg == "FedLore2":
            if not fedlore_bases:
                raise ValueError("FedLore2 requires shared projection bases")
            return self._local_train_fedlore2(weights, client_id, lr, fedlore_bases)
        trainable_only = use_trainable_communication(alg)

        opt_name, adam_beta2, log_prefix = self._algo_spec(alg)

        return self._local_train_and_delta(
            alg=alg,
            weights=weights,
            client_id=client_id,
            lr=lr,
            trainable_only=trainable_only,
            optimizer_name=opt_name,
            adam_beta2=adam_beta2,
            log_prefix=log_prefix,
            verbose=verbose,
        )

    def _local_train_and_delta(
        self,
        alg: str,
        weights: Dict[str, torch.Tensor],
        client_id: int,
        lr: float,
        trainable_only: bool,
        optimizer_name: str,
        adam_beta2: float,
        log_prefix: str,
        verbose: bool = False,
    ):
        self._load_weights(weights, trainable_only)


        train_slice, train_args = self._prepare_local_train(client_id, lr, adam_beta2)

        if train_slice is None:
            zero_delta = {k: torch.zeros_like(v).cpu() for k, v in weights.items()}
            release_client_cuda_memory(self.model)
            return zero_delta, None

        loss_callback = LossTrackingCallback(verbose=verbose)
        optimizer = self._make_optimizer(optimizer_name, lr, adam_beta2)
        optimizer_cache_key = self._optimizer_cache_key(alg, client_id, optimizer_name)
        self._load_persistent_optimizer_state(optimizer, optimizer_cache_key)

        callbacks = [loss_callback]

        trainer_kwargs = dict(
            model=self.model,
            args=train_args,
            train_dataset=train_slice,
            data_collator=CausalCollator(tokenizer.pad_token_id),
            **trainer_tokenizer_kwargs(tokenizer),
            callbacks=callbacks,
        )

        if optimizer is not None:
            trainer_kwargs["optimizers"] = (optimizer, None)

        trainer = FiniteLossTrainer(**trainer_kwargs)
        trainer.numerical_context = f"{alg}/client={client_id}"
        trainer.remove_callback(PrinterCallback)
        train_output = trainer.train()

        avg_loss = loss_callback.average()
        if avg_loss is None and getattr(train_output, "training_loss", None) is not None:
            avg_loss = float(train_output.training_loss)

        if trainable_only:
            after = trainable_state_dict(self.model)
            delta = compute_delta_against_weights(after, weights)
        else:
            after = full_state_dict(self.model)
            delta = compute_delta_against_weights(after, weights)

        self._save_persistent_optimizer_state(optimizer, optimizer_cache_key)

        del trainer, optimizer, train_output, train_slice, train_args, loss_callback
        release_client_cuda_memory(self.model)

        return delta, avg_loss


@torch.no_grad()
def apply_fedavg(results, model, trainable_only: bool):
    losses = [loss for _, loss in results if loss is not None]
    avg_loss = sum(losses) / len(losses) if losses else float("nan")

    state = trainable_state_dict(model) if trainable_only else full_state_dict(model)
    scale = 1.0 / max(len(results), 1)

    for delta, _ in results:
        for k, v in delta.items():
            if k in state:
                state[k].add_(v, alpha=scale)

    safe_load_state_dict(model, state, trainable_only=trainable_only, strict=not trainable_only)
    return (trainable_state_dict(model) if trainable_only else full_state_dict(model)), avg_loss


@torch.no_grad()


@torch.no_grad()


@torch.no_grad()


@torch.no_grad()



@torch.no_grad()



def build_logger() -> logging.Logger:
    logger = logging.getLogger("fed_llama")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    tag = f"-{args.run_tag}" if str(args.run_tag).strip() else ""
    log_name = (
        f"./log/{args.alg}-{args.data_name}-lr{args.lr}-wk{args.num_workers}"
        f"-bs{args.per_device_train_batch_size}-E{args.E}-decay{args.lr_decay}{tag}.txt"
    )

    handler = logging.FileHandler(log_name)
    handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(handler)

    return logger


def current_lr(round_idx: int) -> float:
    if args.lr_decay == 2:
        progress = round_idx / max(args.epoch, 1)
        min_lr=0.1*args.lr
        return (
                min_lr
                + 0.5 * (args.lr - min_lr)
                * (1 + math.cos(math.pi * progress))
        )

    return args.lr * (args.lr_decay ** (round_idx + 1))


def checkpoint_path(model_name: str) -> Path:
    """Return a unique checkpoint path, avoiding collisions between GPU runs."""
    safe = re.sub(
        r"[^A-Za-z0-9_.-]+", "_",
        f"{args.alg}-{args.data_name}-{model_name}-gpu{args.gpu}",
    )
    return Path(args.checkpoint_dir) / f"{safe}.pt"


def save_round_checkpoint(path: Path, *, next_epoch: int,
                          weights: Dict[str, torch.Tensor],
                          bases: Optional[Dict[str, torch.Tensor]],
                          xs: List[int], train_losses: List[float],
                          val_losses: List[float], val_ppls: List[float]) -> None:
    """Atomically persist a completed round so an interrupted run can resume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "next_epoch": int(next_epoch),
        "weights": {k: v.detach().cpu().clone() for k, v in weights.items()},
        "bases": None if bases is None else {
            k: v.detach().cpu().clone() for k, v in bases.items()
        },
        "xs": list(xs),
        "train_losses": list(train_losses),
        "val_losses": list(val_losses),
        "val_ppls": list(val_ppls),
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def select_clients(num_workers: int, selection: float, seed: int = 42,
                   round_idx: int = 0) -> np.ndarray:
    """Deterministically select clients for a round from the experiment seed."""
    n = max(1, int(num_workers * selection))
    clients = np.arange(num_workers)
    rng = np.random.default_rng(int(seed) + int(round_idx))
    rng.shuffle(clients)
    return np.sort(clients[:n])


def run_selected_clients(workers, selected_clients, weights, lr, alg,
                         return_individual=False, fedlore_bases=None):
    alg = normalize_alg(alg)
    kwargs = {}
    if alg == "FedLore2":
        kwargs["fedlore_bases"] = fedlore_bases or {}
    return run_client_round(
        ray, workers, selected_clients, weights, lr, alg,
        return_individual=return_individual, **kwargs
    )


def client_update_metrics(results) -> Dict[str, float]:
    """Measure update agreement without concatenating full model vectors.

    Pairwise cosine is computed from tensor-wise dot products, so this adds
    diagnostics without a second full-model allocation.  The dispersion is
    the RMS distance from the mean client update.
    """
    def flatten_tensors(mapping, prefix=""):
        """Flatten both ordinary tensor deltas and structured FedLore payloads."""
        flattened = {}
        for key, value in mapping.items():
            name = f"{prefix}/{key}" if prefix else key
            if isinstance(value, dict):
                flattened.update(flatten_tensors(value, name))
            elif torch.is_tensor(value):
                flattened[name] = value
        return flattened

    deltas = [flatten_tensors(result[0]) for result in results if result and result[0]]
    if not deltas:
        return {"cos_mean": float("nan"), "cos_min": float("nan"),
                "cos_max": float("nan"), "norm_mean": 0.0,
                "norm_min": 0.0, "norm_max": 0.0, "norm_std": 0.0,
                "dispersion": float("nan")}

    def dot(left, right) -> float:
        total = 0.0
        for key, value in left.items():
            other = right.get(key)
            if other is None or not torch.is_floating_point(value):
                continue
            total += torch.sum(value.float() * other.float()).item()
        return total

    norms_sq = [max(dot(delta, delta), 0.0) for delta in deltas]
    norms = [math.sqrt(value) for value in norms_sq]
    cosines = []
    for i in range(len(deltas)):
        for j in range(i + 1, len(deltas)):
            denom = norms[i] * norms[j]
            if denom > 0.0:
                cosines.append(dot(deltas[i], deltas[j]) / denom)

    mean_norm_sq = sum(
        dot(left, right) for left in deltas for right in deltas
    ) / (len(deltas) ** 2)
    dispersion_sq = max(sum(norms_sq) / len(deltas) - mean_norm_sq, 0.0)
    return {
        "cos_mean": sum(cosines) / len(cosines) if cosines else float("nan"),
        "cos_min": min(cosines) if cosines else float("nan"),
        "cos_max": max(cosines) if cosines else float("nan"),
        "norm_mean": sum(norms) / len(norms),
        "norm_min": min(norms),
        "norm_max": max(norms),
        "norm_std": math.sqrt(sum((value - sum(norms) / len(norms)) ** 2 for value in norms) / len(norms)),
        "dispersion": math.sqrt(dispersion_sq),
    }


def state_update_norm(before: Dict[str, torch.Tensor], after: Dict[str, torch.Tensor]) -> float:
    """L2 norm of the global server update between two CPU state dicts."""
    total = 0.0
    for key, value in after.items():
        old = before.get(key)
        if old is None or not torch.is_floating_point(value):
            continue
        diff = value.float() - old.float()
        total += torch.sum(diff * diff).item()
    return math.sqrt(max(total, 0.0))


def main(config=None) -> None:
    configure(config if config is not None else parse_args())
    if args.data_name != "C4":
        raise NotImplementedError("This refactored script keeps only the C4 + LLaMA/GPT-2 path from the original code.")

    alg = normalize_alg(args.alg)

    if alg not in SUPPORTED_ALGS:
        raise ValueError(f"Unsupported --alg={args.alg}. Supported: {sorted(SUPPORTED_ALGS)}")

    print(f"[Info] Supported algorithms: {', '.join(SUPPORTED_ALGS)}")
    print(f"[Info] Selected algorithm: {alg}")

    # Local GaLore projects full model matrices; LoRA adapters would change
    # the optimizer parameter set and no longer represent this baseline.
    if alg == "Local_Galore" and args.lora != 0:
        raise ValueError("--alg Local_Galore requires --lora 0")
    if alg in {"FedLore", "FedLore2"} and args.lora != 0:
        raise ValueError(f"--alg {alg} requires --lora 0")

    # FedIT is a LoRA-only baseline in the LLM entry point.  Refuse a dense
    # run instead of silently changing the communicated parameter set.
    if alg == "FedIT" and args.lora != 1:
        raise ValueError("--alg FedIT requires --lora 1")


    model_name = normalize_model_name(args.CNN)
    supported_models = {
        "llama_60m",
        "llama_130m",
        "llama_350m",
        "llama_1b",
        "gpt2_small",
        "gpt2_medium",
        "gpt2_large",
        "nanogpt",
    }

    if model_name not in supported_models:
        raise ValueError(f"Unsupported --CNN={args.CNN}. Supported: {sorted(supported_models)}")

    set_random_seed(args.seed)
    logger = build_logger()
    writer = SummaryWriter(comment=args.alg)

    global tokenizer, device, use_bf16, use_fp16
    tokenizer = init_tokenizer(args.CNN)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (
        bool(args.bf16) if args.bf16 is not None
        else torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    ) and torch.cuda.is_available()
    use_fp16 = (
        bool(args.fp16) if args.fp16 is not None
        else torch.cuda.is_available() and not use_bf16
    ) and torch.cuda.is_available() and not use_bf16

    model_config = build_model_config(args.CNN, tokenizer=tokenizer, seq_len=args.seq_len)
    lora_config = build_lora_config(args.r, args.CNN) if args.lora == 1 else None

    model = build_model(model_config, lora_config).to("cpu")

    print(f"[Info] CUDA available: {torch.cuda.is_available()}, device={device}")
    print(f"[Info] Requested model: {args.CNN}, normalized model: {model_name}")
    print(f"[Info] Tokenizer path: {resolve_tokenizer_name_or_path(args.CNN)}")
    print(f"[Info] Model parameters: {count_params(model) / 1e6:.2f}M")
    print(f"[Info] Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"[Info] persistent_optimizer_state={int(bool(args.persistent_optimizer_state))}")
    print(f"[Info] keep_client_cuda_memory={int(bool(args.keep_client_cuda_memory))}")

    trainable_comm = use_trainable_communication(alg)
    current_weights = trainable_state_dict(model) if trainable_comm else full_state_dict(model)
    fedlore_bases = None
    if alg == "FedLore2":
        fedlore_bases = initialize_llm_fedlore_bases(model, args.r, args.seed, args.fedlore_scope)
        current_weights = full_state_dict(model)

    checkpoint_file = checkpoint_path(model_name)
    resume_epoch = 0
    xs, train_losses, val_losses, val_ppls = [], [], [], []
    if args.resume and checkpoint_file.exists():
        checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=False)
        saved_weights = checkpoint.get("weights")
        if not isinstance(saved_weights, dict):
            raise ValueError(f"Invalid checkpoint weights: {checkpoint_file}")
        current_weights = {k: v.detach().cpu().clone() for k, v in saved_weights.items()}
        saved_bases = checkpoint.get("bases")
        if alg == "FedLore2":
            if not isinstance(saved_bases, dict):
                raise ValueError(f"FedLore checkpoint has no bases: {checkpoint_file}")
            fedlore_bases = {k: v.detach().cpu().clone() for k, v in saved_bases.items()}
        resume_epoch = int(checkpoint.get("next_epoch", 0))
        xs = list(checkpoint.get("xs", []))
        train_losses = list(checkpoint.get("train_losses", []))
        val_losses = list(checkpoint.get("val_losses", []))
        val_ppls = list(checkpoint.get("val_ppls", []))
        if not 0 <= resume_epoch <= args.epoch:
            raise ValueError(f"Invalid checkpoint round {resume_epoch}: {checkpoint_file}")
        print(f"[Info] Resuming from round {resume_epoch}: {checkpoint_file}")
    elif args.resume:
        print(f"[Info] No checkpoint found; starting from round 0: {checkpoint_file}")


    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    init_ray(ray, args, num_gpus)
    num_actors = actor_count(args, ray.cluster_resources())
    RemoteWorker = ray.remote(num_gpus=args.num_gpus_per, num_cpus=args.worker_cpus)(DataWorker)
    print(f"[Info] p={args.p}, num_actors={num_actors}, worker_cpus={args.worker_cpus}")
    workers = [RemoteWorker.remote(i, args) for i in range(num_actors)]
    initial_weights_ref = ray.put(full_state_dict(model) if trainable_comm else current_weights)
    ray.get([worker.initialize_weights.remote(initial_weights_ref) for worker in workers])
    del initial_weights_ref

    eval_ds = get_eval_dataset_c4()
    collator_eval = CausalCollator(tokenizer.pad_token_id)

    logger.info(
        "extra_name=%s alg=%s E=%s data=%s epoch=%s lr=%s selection=%s CNN=%s normalized_CNN=%s tokenizer=%s lora=%s persistent_optimizer_state=%s keep_client_cuda_memory=%s",
        args.extname,
        args.alg,
        args.E,
        args.data_name,
        args.epoch,
        args.lr,
        args.selection,
        args.CNN,
        model_name,
        resolve_tokenizer_name_or_path(args.CNN),
        args.lora,
        args.persistent_optimizer_state,
        args.keep_client_cuda_memory,
    )

    print("@@@@@ Running synchronous parameter server training @@@@@")

    start_time = time.time()
    last_ppl = float("nan")
    last_nll = float("nan")
    last_train_loss = float("nan")

    for epoch_idx in range(resume_epoch, args.epoch):
        round_start = time.time()
        lr = current_lr(epoch_idx)
        selection_seed = args.seed if args.selection_seed is None else args.selection_seed
        selected = select_clients(args.num_workers, args.selection, selection_seed, epoch_idx)

        results = run_selected_clients(
            workers,
            selected,
            current_weights,
            lr,
            alg,
            return_individual=True,
            fedlore_bases=fedlore_bases,
        )

        mechanism = client_update_metrics(results)
        weights_before_server = {k: v.detach().cpu().clone() for k, v in current_weights.items()}

        print(f"[Round {epoch_idx}] client time: {time.time() - round_start:.2f}s")

        trainable_comm = use_trainable_communication(alg)

        if alg == "FedLore2":
            model.load_state_dict(current_weights, strict=True)
            # FedLore client calls return ``(structured_payload, loss)`` while
            # the server aggregator consumes only the structured payload.
            fedlore_payloads = [result[0] for result in results]
            current_weights, fedlore_bases, _ = aggregate_clients(
                model, fedlore_payloads, fedlore_bases,
                counts=[1.0] * len(fedlore_payloads),
                svd_method=args.fedlore_svd_method)
            last_train_loss = sum(
                float(result[1]) for result in results if len(result) > 1 and result[1] is not None
            ) / max(sum(1 for result in results if len(result) > 1 and result[1] is not None), 1)
        elif alg == "FedLore":
            model.load_state_dict(current_weights, strict=True)
            fedlore2_payloads = [result[0] for result in results]
            current_weights = aggregate_fedlore2(
                model, fedlore2_payloads, counts=[1.0] * len(fedlore2_payloads))
            last_train_loss = sum(
                float(result[1]) for result in results
                if len(result) > 1 and result[1] is not None
            ) / max(sum(1 for result in results
                        if len(result) > 1 and result[1] is not None), 1)
        elif alg == "Local_Galore":
            model.load_state_dict(current_weights, strict=True)
            local_payloads = [result[0] for result in results]
            if args.local_galore_comm == "dense":
                current_weights, last_train_loss = apply_fedavg(
                    results, model, trainable_only=False)
            else:
                current_weights = aggregate_local_galore(
                    model, local_payloads, counts=[1.0] * len(local_payloads))
            model.load_state_dict(current_weights, strict=True)
            if args.local_galore_comm != "dense":
                last_train_loss = sum(
                    float(result[1]) for result in results
                    if len(result) > 1 and result[1] is not None
                ) / max(sum(1 for result in results
                            if len(result) > 1 and result[1] is not None), 1)
        else:
            current_weights, last_train_loss = apply_fedavg(results, model, trainable_comm)

        server_update_norm = state_update_norm(weights_before_server, current_weights)
        logger.info(
            "Mechanism %s: client_cos_mean=%.6f client_cos_min=%.6f "
            "client_cos_max=%.6f client_norm_mean=%.6e client_norm_min=%.6e "
            "client_norm_max=%.6e client_norm_std=%.6e client_update_dispersion=%.6e "
            "server_update_norm=%.6e",
            epoch_idx,
            mechanism["cos_mean"], mechanism["cos_min"], mechanism["cos_max"],
            mechanism["norm_mean"], mechanism["norm_min"], mechanism["norm_max"],
            mechanism["norm_std"], mechanism["dispersion"], server_update_norm,
        )
        writer.add_scalar("mechanism/client_cosine_mean", mechanism["cos_mean"], epoch_idx)
        writer.add_scalar("mechanism/client_cosine_min", mechanism["cos_min"], epoch_idx)
        writer.add_scalar("mechanism/client_update_norm_mean", mechanism["norm_mean"], epoch_idx)
        writer.add_scalar("mechanism/client_update_norm_min", mechanism["norm_min"], epoch_idx)
        writer.add_scalar("mechanism/client_update_norm_max", mechanism["norm_max"], epoch_idx)
        writer.add_scalar("mechanism/client_update_norm_std", mechanism["norm_std"], epoch_idx)
        writer.add_scalar("mechanism/client_update_dispersion", mechanism["dispersion"], epoch_idx)
        writer.add_scalar("mechanism/server_update_norm", server_update_norm, epoch_idx)

        # Save immediately after the server update, before evaluation.  If a
        # terminal, Ray, or GPU process is interrupted during evaluation, the
        # completed training round is still available to --resume.
        save_round_checkpoint(
            checkpoint_file,
            next_epoch=epoch_idx + 1,
            weights=current_weights,
            bases=fedlore_bases,
            xs=xs,
            train_losses=train_losses,
            val_losses=val_losses,
            val_ppls=val_ppls,
        )

        if args.eval_every > 0 and epoch_idx % args.eval_every == 0:
            # Client actors may intentionally retain their model between rounds
            # for speed.  Evaluation runs on the driver GPU, so explicitly
            # release actor copies first to avoid evaluation-time OOM.
            ray.get([worker.release_cuda.remote() for worker in workers])
            last_nll, last_ppl, ntok, nb = compute_ppl(
                model=model,
                eval_ds=eval_ds,
                collator=collator_eval,
                device=device,
                max_batches=args.eval_max_batches,
                batch_size=args.eval_batch_size,
            )

            release_cuda_memory(model)

            writer.add_scalar("eval/avg_nll", last_nll, epoch_idx * args.E)
            writer.add_scalar("eval/ppl", last_ppl, epoch_idx * args.E)
            writer.add_scalar("train/loss", last_train_loss, epoch_idx * args.E)

            logger.info(
                "Iter %s: ppl=%.4f train_loss=%.6f val_nll=%.6f lr=%.7f CNN=%s normalized_CNN=%s GPU=%s tokens=%s batches=%s",
                epoch_idx,
                last_ppl,
                last_train_loss,
                last_nll,
                lr,
                args.CNN,
                model_name,
                args.gpu,
                ntok,
                nb,
            )

            print(
                f"Iter {epoch_idx}: ppl={last_ppl:.2f}, train_loss={last_train_loss:.5f}, "
                f"val_nll={last_nll:.5f}, lr={lr:.7f}, alg={alg}, CNN={args.CNN}, model={model_name}"
            )

            xs.append(epoch_idx)
            train_losses.append(last_train_loss)
            val_losses.append(last_nll)
            val_ppls.append(last_ppl)

        if isinstance(last_train_loss, float) and np.isnan(last_train_loss):
            logger.info("Stop: train loss is NaN")
            break

        print(f"[Round {epoch_idx}] total time: {time.time() - round_start:.2f}s")

    logger.info("Final ppl is %.4f.", last_ppl)
    logger.info("Total time: %.2fs", time.time() - start_time)

    final_eval_samples=5000
    final_eval_ds = get_eval_dataset_c4().take(5000)

    ray.get([worker.release_cuda.remote() for worker in workers])

    final_nll, final_ppl, final_ntok, final_nb = compute_ppl(
        model=model,
        eval_ds=final_eval_ds,
        collator=collator_eval,
        device=device,
        max_batches=0,  # 0 表示不按 batch 数截断
        batch_size=args.eval_batch_size,
    )

    release_cuda_memory(model)

    writer.add_scalar("final_eval_5000/avg_nll", final_nll, args.epoch * args.E)
    writer.add_scalar("final_eval_5000/ppl", final_ppl, args.epoch * args.E)

    logger.info(
        "FinalEval5000: ppl=%.4f val_nll=%.6f tokens=%s batches=%s samples=%s",
        final_ppl,
        final_nll,
        final_ntok,
        final_nb,
        final_eval_samples,
    )

    print(
        f"FinalEval5000: ppl={final_ppl:.2f}, "
        f"val_nll={final_nll:.5f}, tokens={final_ntok}, batches={final_nb}, "
        f"samples={final_eval_samples}"
    )

    timestamp = time.strftime("%m%d-%H%M", time.localtime())

    save_name = (
        f"./plot/alg_{args.alg}-{args.data_name}-K_{args.K}-num_workers_{args.num_workers}"
        f"-epoch_{args.epoch}-max_steps_{args.max_steps}"
        f"-batch_size_{args.per_device_train_batch_size * args.gradient_accumulation_steps}"
        f"-lr_{args.lr}-sel_{args.selection}-{args.extname}-r{args.r}"
        f"-sisOpt{int(bool(args.persistent_optimizer_state))}"
        
        f"-{model_name}-{args.optimizer}-{timestamp}.npy"
    )

    np.save(save_name, np.array([xs, train_losses, val_losses, val_ppls], dtype=float))
    print(f"Saved curve to: {save_name}")

    writer.close()
    for worker in workers:
        ray.kill(worker, no_restart=True)
    ray.shutdown()


if __name__ == "__main__":
    try:
        main()
    finally:
        if ray.is_initialized():
            ray.shutdown()
