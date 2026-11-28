"""Terminal progress and phase-specific TensorBoard logs for the video experiment."""
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import cache
from numbers import Real
import os

from tqdm import tqdm


@cache
def progress_terminal():
    return open("/dev/tty", "w", buffering=1) if os.environ.get("AIAA_PROGRESS_TTY") == "1" else None


def progress(iterable=None, *, desc, total=None, initial=0, unit="batch", leave=True):
    return tqdm(iterable, desc=desc, total=total, initial=initial, unit=unit,
                ascii=True, dynamic_ncols=True, mininterval=.5, leave=leave, disable=False,
                file=progress_terminal())


@contextmanager
def tensorboard(args, phase):
    from torch.utils.tensorboard import SummaryWriter

    root = args.output_root / "tensorboard" / args.dataset
    if hasattr(args, "seed"):
        root /= f"seed_{args.seed}"
    started = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    log_dir = root / phase / started
    with SummaryWriter(log_dir=str(log_dir), flush_secs=15) as writer:
        print(f"TensorBoard logs: {log_dir}", flush=True)
        yield writer


def scalars(writer, prefix, values, step):
    if writer is None:
        return
    for key, value in values.items():
        tag = f"{prefix}/{key}"
        if isinstance(value, dict):
            scalars(writer, tag, value, step)
        elif isinstance(value, Real):
            writer.add_scalar(tag, value, step)
