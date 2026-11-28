"""Persistent DGX worker for frozen input production and whole-batch evaluation."""
from contextlib import redirect_stdout
from io import BytesIO
import os
from pathlib import Path
import select
import shlex
import struct
import subprocess
import sys
import time
import zlib
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import torch

from depth_project.data.video_frames import fit_image
from depth_project.io import file_hash
from depth_project.paths import PROJECT
from explore_b.video.component_cache import CANVAS, recipe
from explore_b.video.experiment_data import collate, pair_data
from explore_b.video.experiment_train import monitoring
from explore_b.video.remote_depth import send

MAX_PACKET = 256 * 1024**2


# Use the code from this invocation on DGX. Link to its existing weights and upstream
# checkout inside the temporary overlay so the remote checkout is never rewritten.
BOOTSTRAP = """
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import runpy
import struct
import sys

source = sys.stdin.buffer
size, = struct.unpack("!I", source.read(4))
if not 0 < size < 8 * 1024**2:
    raise ValueError("Invalid worker code bundle size")
project = Path.cwd()
with TemporaryDirectory(prefix="aiaa3201-video-") as location:
    overlay = Path(location)
    with ZipFile(BytesIO(source.read(size))) as archive:
        archive.extractall(overlay)
    for name in ("checkpoints", "third_party", ".runtime"):
        (overlay / name).symlink_to(project / name, target_is_directory=True)
    sys.path.insert(0, str(overlay / "src"))
    sys.argv = ["experiment_worker", *sys.argv[1:]]
    runpy.run_module("explore_b.video.experiment_worker", run_name="__main__")
"""


def code_bundle():
    with BytesIO() as buffer:
        with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
            for package in ("depth_project", "explore_b"):
                for path in (PROJECT / "src" / package).rglob("*.py"):
                    archive.write(path, path.relative_to(PROJECT))
        return buffer.getvalue()


def signature():
    folder = Path(__file__).parent
    paths = sorted(folder.glob("experiment_*.py")) + [
        folder / name for name in ("blocks.py", "guided.py", "inputs.py", "warp.py")]
    return {path.name: file_hash(path) for path in paths}


def packet(value):
    with BytesIO() as stream:
        torch.save(value, stream)
        return zlib.compress(stream.getvalue(), 1)


def unpack(data):
    return torch.load(BytesIO(zlib.decompress(data)), map_location="cpu", weights_only=True)


def read_packet(stream, timeout=None):
    if timeout is None:
        header = stream.read(4)
        if header == b"":
            return None
        if len(header) != 4:
            raise EOFError("Incomplete worker header")
        length, = struct.unpack("!I", header)
        if not 0 < length <= MAX_PACKET:
            raise ValueError("Worker packet exceeds transfer limit")
        body = stream.read(length)
        if len(body) != length:
            raise EOFError("Incomplete worker packet")
        return unpack(body)
    deadline = time.monotonic() + timeout

    def exact(n):
        result = bytearray()
        while len(result) < n:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([stream], [], [], remaining)[0]:
                raise TimeoutError("DGX worker timed out")
            chunk = os.read(stream.fileno(), min(n - len(result), 2**20))
            if not chunk:
                raise EOFError("DGX worker disconnected")
            result.extend(chunk)
        return result

    length, = struct.unpack("!I", exact(4))
    if not 0 < length <= MAX_PACKET:
        raise ValueError("DGX packet exceeds transfer limit")
    return unpack(exact(length))


def request_frames(components, rows, evaluation):
    images, bindings, buffer = {}, [], {}
    for row in rows:
        keys = []
        for previous in (True, False):
            prefix = "previous" if previous else "current"
            key = row[f"{prefix}_rgb"]
            if key not in images:
                image, gt = components.frame(row, previous)
                images[key] = [torch.from_numpy(image), torch.from_numpy(gt)
                               if evaluation and gt is not None else None]
                buffer[key] = image, gt
            keys.append(key)
        bindings.append(keys)
    return images, bindings, buffer


def setup_precision():
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cv2.setNumThreads(1)


def serve(weights, device):
    from depth_project.models.unidepth import UniDepthAdapter
    from explore_b.video.experiment_eval import Scorer

    output, source = sys.stdout.buffer, sys.stdin.buffer
    setup_precision()
    with redirect_stdout(sys.stderr), torch.cuda.device(device):
        model = UniDepthAdapter(weights, fp32=True)
    send(output, packet({"signature": signature(), "depth": recipe("depth", weights),
                         "flow": recipe("flow"), "gpu": torch.cuda.get_device_name(device)}))
    settings = read_packet(source)
    if settings is None:
        return
    bundle, limits = settings["bundle"], settings["limits"]
    scorer = Scorer(*bundle, device) if bundle is not None else None
    while (request := read_packet(source)) is not None:
        previous = request["previous"]
        with monitoring(device) as telemetry:
            cpu_started = time.thread_time()
            images = {key: (image.numpy(), None if gt is None else gt.numpy())
                      for key, (image, gt) in request["images"].items()}
            with redirect_stdout(sys.stderr), torch.cuda.device(device):
                gpu_start = time.perf_counter()
                depths = {key: fit_image(model.predict(image), CANVAS)[0]
                          for key, (image, _) in images.items()}
                gpu_seconds = time.perf_counter() - gpu_start
            if previous is None:
                result = {key: torch.from_numpy(value) for key, value in depths.items()}
            else:
                data = collate([pair_data((images[a], images[b]), (depths[a], depths[b]),
                                          [field.numpy() for field in flow], limits)
                                for (a, b), flow in zip(request["bindings"], request["flow"], strict=True)])
                gpu_start = time.perf_counter()
                result = scorer.score(data, previous)
                gpu_seconds += time.perf_counter() - gpu_start
            telemetry.update(gpu_seconds=gpu_seconds, worker_cpu_seconds=time.thread_time() - cpu_started)
        send(output, packet((result, telemetry)))


class Worker:
    def __init__(self, args, components, bundle, attach):
        command = shlex.join([args.remote_python, "-u", "-c", BOOTSTRAP,
                              "--weights", args.remote_weights, "--device", args.remote_device])
        remote = (f"cd {shlex.quote(args.remote_project)} && "
                  f"env PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 {command}")
        self.process = subprocess.Popen(
            ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
             "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3", "--", args.dgx, remote],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=-1)
        self.timeout = args.remote_timeout
        attach(self)
        try:
            send(self.process.stdin, code_bundle())
            hello = read_packet(self.process.stdout, self.timeout)
            if hello["signature"] != signature() or hello["depth"] != components.cache.depth.spec or (
                    hello["flow"] != components.cache.flow.spec):
                raise ValueError("DGX worker code, model weights, or preprocessing recipe differs")
            send(self.process.stdin, packet({"bundle": bundle, "limits": components.limits}))
        except BaseException:
            self.abort()
            self.close()
            attach(None)
            raise

    def exchange(self, request):
        start = time.perf_counter()
        raw = packet(request)
        send(self.process.stdin, raw)
        result, stats = read_packet(self.process.stdout, self.timeout)
        stats["transfer_seconds"] = max(time.perf_counter() - start - stats["seconds"], 0.)
        stats["request_bytes"] = len(raw)
        return result, stats

    def abort(self):
        if self.process.poll() is None:
            self.process.terminate()

    def close(self):
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.process.wait(timeout=4)
        except subprocess.TimeoutExpired:
            self.abort()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        finally:
            self.process.stdout.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=PROJECT / "checkpoints/unidepth-v2-vits14")
    parser.add_argument("--device", type=torch.device, default=torch.device("cuda:0"))
    arguments = parser.parse_args()
    serve(arguments.weights, arguments.device)
