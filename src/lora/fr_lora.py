"""FRLoRA (ICLR 2025) residual low-rank federation."""
import time
import torch


@torch.no_grad()
def initialize_fr_lora(model):
    # Small/medium SVDs become dramatically slower with excessive BLAS
    # threading on shared hosts. Bound the entire initialization (including
    # snapshots and residual products), then restore the caller's setting.
    previous_threads = torch.get_num_threads()
    started = time.perf_counter()
    try:
        torch.set_num_threads(min(previous_threads, 4))
        print(f'[FRLoRA] Initializing lowrank SVD with {torch.get_num_threads()} CPU threads', flush=True)
        result = _initialize_fr_lora(model)
        print(f'[FRLoRA] Initialization complete: {time.perf_counter() - started:.2f}s', flush=True)
        return result
    finally:
        torch.set_num_threads(previous_threads)


@torch.no_grad()
def _initialize_fr_lora(model):
    state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    init={}
    modules=dict(model.named_modules())
    adapter_keys = sorted(k for k in state if '.lora_A.' in k)
    for layer_idx, ak in enumerate(adapter_keys, 1):
        layer_started = time.perf_counter()
        prefix,tail=ak.split('.lora_A.',1); bk=prefix+'.lora_B.'+tail
        base=prefix+'.base_layer.weight'
        if base not in state or state[base].ndim!=2:
            raise ValueError(f'FRLoRA requires a linear base layer: {prefix}')
        layer = modules[prefix]
        adapter = tail[:-len('.weight')]
        if getattr(layer, 'merged', False) or getattr(layer, 'use_dora', {}).get(adapter, False):
            raise ValueError('FRLoRA requires unmerged, non-DoRA adapters')
        scale = float(layer.scaling[adapter])
        if scale <= 0:
            raise ValueError('FRLoRA requires positive LoRA scaling')
        w=state[base].float()
        if layer.fan_in_fan_out:
            w = w.T
        r=state[ak].shape[0]
        if r>min(w.shape): raise ValueError(f'LoRA rank {r} exceeds base layer {base}')
        # Randomized approximation of the principal subspace. Oversampling
        # and two power iterations improve accuracy while keeping q small.
        q = min(min(w.shape), max(2 * r, r + 8))
        u, s, v = torch.svd_lowrank(w, q=q, niter=2)
        vh = v.T
        # The reference divides singular values by alpha/r before splitting.
        b=u[:,:r]*torch.sqrt(s[:r] / scale).unsqueeze(0)
        a=torch.sqrt(s[:r] / scale).unsqueeze(1)*vh[:r]
        init[ak]=a.to(state[ak].dtype); init[bk]=b.to(state[bk].dtype)
        residual = w - scale * (b @ a)
        state[base]=(residual.T if layer.fan_in_fan_out else residual).to(state[base].dtype)
        print(f'[FRLoRA] SVD {layer_idx}/{len(adapter_keys)} {tuple(w.shape)}: '
              f'{time.perf_counter() - layer_started:.2f}s', flush=True)
    if not init: raise ValueError('FRLoRA found no compatible linear LoRA layers')
    state.update(init); model.load_state_dict(state)
    return init

@torch.no_grad()
def aggregate_fr_lora(weights, model, init, counts):
    if not weights or len(weights) != len(counts) or min(counts) <= 0:
        raise ValueError('FRLoRA requires nonempty updates and positive client counts')
    if not init or any(set(w) != set(weights[0]) for w in weights):
        raise ValueError('FRLoRA requires initial factors and consistent client keys')
    total=sum(counts); state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    out=dict(state)
    modules = dict(model.named_modules())
    # Classifier/head tensors are trained alongside LoRA and are averaged normally.
    for key in state:
        if ('lora_' not in key and '.base_layer.' not in key and
                any(key in w for w in weights) and torch.is_floating_point(state[key])):
            out[key] = sum(w[key].float() * (n / total) for w, n in zip(weights, counts) if key in w).to(state[key].dtype)
    for ak,a0 in init.items():
        if '.lora_A.' not in ak: continue
        bk=ak.replace('.lora_A.','.lora_B.')
        prefix, tail = ak.split('.lora_A.', 1)
        layer = modules[prefix]
        scale = float(layer.scaling[tail[:-len('.weight')]])
        base=prefix+'.base_layer.weight'
        # Paper Eq. 3 and Eq. 9: average the two factors independently,
        # then form the residual product. No additional per-round SVD is
        # performed; the residual is accumulated in the frozen base weight.
        avg_a = sum(w[ak].float() * (n / total) for w, n in zip(weights, counts))
        avg_b = sum(w[bk].float() * (n / total) for w, n in zip(weights, counts))
        delta = scale * (avg_b @ avg_a - init[bk].float() @ a0.float())
        # LoRA factors use the canonical [out, in] orientation.  PEFT stores
        # fan-in/fan-out base weights transposed, so transpose only when
        # writing the residual back to the base layer.
        base_delta = delta.T if layer.fan_in_fan_out else delta
        out[base] = (state[base].float() + base_delta).to(state[base].dtype)
        out[ak] = a0.clone()
        out[bk] = init[bk].clone()
    model.load_state_dict(out); return out
