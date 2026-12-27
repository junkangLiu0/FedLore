"""Small TensorBoard writer factory shared by the training entry points."""

from pathlib import Path


def create_summary_writer(algorithm: str):
    """Create a TensorBoard writer under ``runs/<algorithm>``.

    Keeping this in a local module avoids making the training scripts depend on
    a project-specific logging package while preserving their existing API.
    """
    from tensorboardX import SummaryWriter

    log_dir = Path("runs") / str(algorithm)
    log_dir.mkdir(parents=True, exist_ok=True)
    return SummaryWriter(log_dir=str(log_dir))
