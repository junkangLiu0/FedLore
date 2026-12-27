"""Ray 2.0 Core helpers shared by the federated training entry points."""
import math
import os
from collections import deque
from pathlib import Path


def add_ray_arguments(parser):
    parser.add_argument('--ray_address', default=None, help='Existing Ray cluster address; omitted starts local Ray')
    parser.add_argument('--worker_cpus', type=int, default=1)
    parser.add_argument('--ray_num_cpus', type=int, default=None)
    parser.add_argument('--object_store_memory', type=int, default=None, help='Local object-store size in bytes')
    parser.add_argument('--keep_client_cuda_memory', type=int, default=1)


def configure_environment(config, worker=False):
    # Ray owns CUDA_VISIBLE_DEVICES inside actors. Never overwrite its assignment.
    if not worker:
        # Keep the command-line GPU id consistent with ``nvidia-smi``.  Without
        # PCI_BUS_ID, CUDA may reorder devices by performance, so ``--gpu 2``
        # can unexpectedly select a 32-GiB card instead of physical GPU 2.
        os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        os.environ['CUDA_VISIBLE_DEVICES'] = str(config.gpu)
        os.environ['RAY_TMPDIR'] = config.ray_tmpdir
        Path(config.ray_tmpdir).mkdir(parents=True, exist_ok=True)
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    os.environ['TRANSFORMERS_VERBOSITY'] = 'error'
    os.environ['HF_DATASETS_VERBOSITY'] = 'error'
    Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    if not worker:
        Path('log').mkdir(exist_ok=True)
        Path('plot').mkdir(exist_ok=True)


def init_ray(ray, config, num_gpus):
    if int(ray.__version__.split('.')[0]) < 2:
        raise RuntimeError('This bundle requires ray>=2.0.0; found ' + ray.__version__)
    options = dict(ignore_reinit_error=True, include_dashboard=False)
    if config.ray_address:
        options['runtime_env'] = {
            'working_dir': str(Path(__file__).resolve().parent),
            'excludes': ['outputs/', 'log/', 'plot/', 'runs/', '__pycache__/', 'tests/']
            + list(getattr(config, 'ray_excludes', [])),
        }
        options['address'] = config.ray_address
    else:
        options.update(num_gpus=num_gpus, _temp_dir=os.path.abspath(config.ray_tmpdir))
        if config.ray_num_cpus is not None:
            options['num_cpus'] = config.ray_num_cpus
        if config.object_store_memory is not None:
            options['object_store_memory'] = config.object_store_memory
    return ray.init(**options)


def actor_count(config, resources):
    if config.num_workers < 1 or not 0 < config.selection <= 1:
        raise ValueError('num_workers must be positive and selection must be in (0, 1]')
    if config.worker_cpus < 1 or config.num_gpus_per < 0 or config.p < 1:
        raise ValueError('worker_cpus and p must be positive; num_gpus_per must be nonnegative')
    selected = max(1, int(config.num_workers * config.selection))
    capacity = int(resources.get('CPU', 0) // config.worker_cpus)
    if config.num_gpus_per:
        capacity = min(capacity, int((resources.get('GPU', 0) + 1e-8) / config.num_gpus_per))
    if capacity < 1:
        raise RuntimeError('Insufficient Ray CPU/GPU resources for one worker; use --num_gpus_per 0 for CPU')
    return min(selected, math.ceil(selected / config.p), capacity)


class RoundWorkerMixin:
    """Keep a shared round snapshot alive across sequential clients on an actor."""
    def begin_round(self, weights, **kwargs):
        self._round_weights = weights
        self._round_kwargs = kwargs

    def update_cached(self, alg, client_id, lr, verbose=False):
        if not hasattr(self, '_round_weights') or self._round_weights is None:
            raise RuntimeError('begin_round must precede update_cached')
        return self.update(alg, self._round_weights, client_id, lr,
                           verbose=verbose, **self._round_kwargs)

    def end_round(self):
        self._round_weights = None
        self._round_kwargs = {}


class RoundAccumulator:
    """Accumulate client results while preserving the legacy return format."""
    def __init__(self):
        self.count = 0
        self.arity = None
        self.delta = {}
        self.optimizer = {}
        self.optimizer_counts = {}
        self.loss_sum = 0.0
        self.loss_count = 0
        self.raw_results = []

    @staticmethod
    def _add(target, values):
        for key, value in values.items():
            cpu_value = value.detach().cpu()
            if cpu_value.is_floating_point() and cpu_value.element_size() < 4:
                cpu_value = cpu_value.float()
            if key not in target:
                target[key] = cpu_value.clone()
            else:
                target[key].add_(cpu_value)

    def add(self, result):
        if len(result) not in (2, 3):
            raise ValueError('Expected (delta, loss) or (delta, optimizer_state, loss)')
        if self.arity is not None and self.arity != len(result):
            raise ValueError('Mixed result formats in a round')
        self.arity = len(result)
        self.count += 1
        self.raw_results.append(result)
        self._add(self.delta, result[0])
        if self.arity == 3:
            self._add(self.optimizer, result[1])
            for key in result[1]:
                self.optimizer_counts[key] = self.optimizer_counts.get(key, 0) + 1
        if result[-1] is not None:
            self.loss_sum += float(result[-1])
            self.loss_count += 1

    def results(self):
        if not self.count:
            return []
        for value in self.delta.values():
            value.div_(self.count)
        loss = self.loss_sum / self.loss_count if self.loss_count else None
        if self.arity == 3:
            for key, value in self.optimizer.items():
                value.div_(self.optimizer_counts[key])
            return [(self.delta, self.optimizer, loss)]
        return [(self.delta, loss)]

    def individual_results(self):
        return self.raw_results


def run_client_round(ray, workers, selected_clients, weights, lr, alg,
                     return_individual=False, **kwargs):
    """Run one bounded, synchronous federated client round."""
    clients = [int(client) for client in selected_clients]
    if not clients:
        return []
    if not workers:
        raise ValueError('workers is empty')
    if len(set(clients)) != len(clients):
        raise ValueError('Duplicate client in a round')
    weights_ref = ray.put(weights)
    shared_kwargs = {key: ray.put(value) for key, value in kwargs.items()}
    queues = [deque() for _ in workers]
    for client in clients:
        queues[client % len(workers)].append(client)
    pending = {}
    accumulator = RoundAccumulator()

    def submit(slot):
        if queues[slot]:
            client = queues[slot].popleft()
            ref = workers[slot].update_cached.remote(alg, client, lr,
                                                     verbose=(client == clients[0]))
            pending[ref] = slot

    active_slots = [slot for slot, queue in enumerate(queues) if queue]
    try:
        ray.get([workers[slot].begin_round.remote(weights_ref, **shared_kwargs)
                 for slot in active_slots])
        for slot in active_slots:
            submit(slot)
        while pending:
            ready, _ = ray.wait(list(pending), num_returns=1)
            for ref in ready:
                slot = pending.pop(ref)
                result = ray.get(ref)
                # FedLore returns a structured payload (coordinates,
                # candidates, dense deltas, and buffers), not a flat mapping
                # of tensors.  When the caller requests individual results,
                # preserve those payloads verbatim instead of sending them
                # through the tensor-only averaging accumulator.
                if return_individual:
                    accumulator.raw_results.append(result)
                else:
                    accumulator.add(result)
                submit(slot)
        ray.get([workers[slot].end_round.remote() for slot in active_slots])
    except BaseException:
        for worker in workers:
            ray.kill(worker, no_restart=True)
        raise
    return accumulator.individual_results() if return_individual else accumulator.results()
