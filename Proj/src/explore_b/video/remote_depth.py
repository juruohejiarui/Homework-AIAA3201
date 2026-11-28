"""Stream TUM RGB to a verified UniDepth worker over a single SSH connection."""
from contextlib import redirect_stdout
import json
from pathlib import Path
import shlex
import struct
import subprocess
import sys
import zlib

import numpy as np

MAX_PACKET = 16 * 1024 * 1024


def send(stream, payload):
    stream.write(struct.pack("!I", len(payload)))
    stream.write(payload)
    stream.flush()


def receive(stream):
    header = stream.read(4)
    if not header:
        return None
    if len(header) != 4:
        raise EOFError("Truncated UniDepth SSH message header")
    size, = struct.unpack("!I", header)
    if size > MAX_PACKET:
        raise ValueError("Invalid UniDepth SSH message size")
    payload = stream.read(size)
    if len(payload) != size:
        raise EOFError("Truncated UniDepth SSH message")
    return payload


def serve():
    import cv2
    import torch

    from depth_project.io import file_hash
    from depth_project.models.unidepth import UniDepthAdapter
    from depth_project.paths import PROJECT

    weights = PROJECT / "checkpoints/unidepth-v2-vits14"
    output = sys.stdout.buffer
    source = sys.stdin.buffer
    torch.backends.cuda.matmul.allow_tf32 = False
    with redirect_stdout(sys.stderr):
        model = UniDepthAdapter(weights, fp32=True)
    handshake = {"weights": {name: file_hash(weights / name) for name in ("model.safetensors", "config.json")},
                 "adapter": file_hash(PROJECT / "src/depth_project/models/unidepth.py"),
                 "inference": file_hash(PROJECT / "third_party/UniDepth/unidepth/models/unidepthv2/unidepthv2.py"),
                 "opencv": cv2.__version__, "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name()}
    send(output, json.dumps(handshake).encode())
    while (packet := receive(source)) is not None:
        image = cv2.imdecode(np.frombuffer(packet, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Cannot decode streamed TUM RGB")
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        with redirect_stdout(sys.stderr):
            depth = model.predict(rgb)
        send(output, struct.pack("!II", *depth.shape) + zlib.compress(depth.astype("<f4").tobytes(), 1))


class RemoteDepth:
    def __init__(self, host, spec):
        directory = "cd ~/Documents/Projects/Homework-AIAA3201"
        worker = shlex.quote(Path(__file__).read_text() + "\nserve()\n")
        command = (f"{directory} && env PYTHONPATH=Proj/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
                   f"~/miniconda3/envs/aiaa3201/bin/python -u -c {worker}")
        self.process = subprocess.Popen(
            ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
             "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3", "--", host, command],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            identity = json.loads(receive(self.process.stdout) or b"null")
            keys = ("weights", "adapter", "inference", "opencv")
            if identity is None or any(identity[key] != spec[key] for key in keys):
                raise ValueError(f"DGX model or preprocessing identity differs: {identity}")
            print(json.dumps({"remote_depth_host": host, **identity}), flush=True)
        except BaseException:
            self.close()
            raise

    def predict_file(self, path):
        send(self.process.stdin, Path(path).read_bytes())
        payload = receive(self.process.stdout)
        if not payload:
            raise EOFError("UniDepth SSH worker closed before returning a prediction")
        height, width = struct.unpack("!II", payload[:8])
        if not 0 < height * width <= MAX_PACKET // 4:
            raise ValueError("Invalid UniDepth SSH output shape")
        return np.frombuffer(zlib.decompress(payload[8:]), dtype="<f4").reshape(height, width)

    def close(self):
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=5)
        finally:
            self.process.stdout.close()
