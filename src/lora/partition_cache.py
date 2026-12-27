"""Read recoverable partition caches and publish complete writes atomically."""
import errno
import os
import pickle
import tempfile
import warnings
from pathlib import Path


def load_partition_cache(filename, expected_clients):
    try:
        with open(filename, 'rb') as stream:
            indices = pickle.load(stream)
        if not isinstance(indices, (list, tuple)) or len(indices) != expected_clients:
            raise ValueError('invalid partition client count or container')
        return indices
    except FileNotFoundError:
        return None
    except (EOFError, pickle.UnpicklingError, ValueError) as exc:
        warnings.warn(f'Invalid partition cache {filename}: {exc}; regenerating.',
                      RuntimeWarning, stacklevel=2)
        return None


def save_partition_cache(filename, indices):
    """Keep the old cache intact if writing/flushing the replacement fails."""
    path = Path(filename)
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode='wb', dir=path.parent,
                                         prefix='.' + path.name + '.', delete=False) as stream:
            temporary = stream.name
            pickle.dump(indices, stream, protocol=pickle.HIGHEST_PROTOCOL)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        return True
    except OSError as exc:
        if exc.errno not in (errno.ENOSPC, errno.EDQUOT):
            raise
        warnings.warn(f'Cannot save partition cache {filename}: {exc}; '
                      'continuing with the generated partition in memory.',
                      RuntimeWarning, stacklevel=2)
        return False
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
