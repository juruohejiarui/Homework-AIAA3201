"""Measured supplier allocation and ordered, bounded prefetch."""
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import errno
import os
from pathlib import Path
from threading import Lock
import time

import numpy as np
import torch

from explore_b.video.component_cache import BAD_ARTIFACT
from explore_b.video.experiment_data import Components, collate, frame_data, pair_data
from explore_b.video.experiment_train import monitoring
from explore_b.video.experiment_worker import Worker, request_frames

ROUTES = ("cache", "local", "dgx")
RESOURCES = ("local_gpu", "remote_gpu", "host_cpu", "disk", "network",
             "cache_worker", "local_worker", "dgx_worker")


def disk_bytes():
    try:
        return int(next(line.split()[1] for line in Path("/proc/thread-self/io").read_text().splitlines()
                        if line.startswith("read_bytes:")))
    except (OSError, StopIteration):
        return 0


def evict(row, components, include_cache, gate=False):
    if gate:
        row, previous = row
        paths = list(components.frame_key(row, previous)[:2])
        if include_cache:
            paths.append(str(components.cache.depth.binding(row, previous)[0]))
    else:
        paths = [row["current_rgb"], row["previous_rgb"], row["gt"], row["previous_gt"]]
        if include_cache:
            paths += [str(path) for path, _ in components.bindings(row)]
        else:
            paths.append(str(components.cache.flow.binding(row)[0]))
    for path in set(paths) - {None}:
        try:
            with open(path, "rb") as file:
                os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError as exc:
            if exc.errno not in (errno.ENOENT, errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
                raise


class Suppliers:
    def __init__(self, args, ratios, bundle=None, timings=None, gate=False):
        self.args, self.ratios = args, ratios
        self.gate = gate
        self.bundle, self.timings = bundle, timings or {}
        self.components = {key: Components(args.cache_root, args.weights, args.depth_limits, args.device)
                           for key in ("cache", "local", "dgx")}
        self.worker = None
        self.scorer = None
        self.used = Counter()
        self.allocated = Counter()
        self.total = 0
        self.fallback = next((key for key in ("local", "dgx") if ratios.get(key)), None)
        self.queues = ()
        self.host_eval = Lock()
        self.remote_lock = Lock()
        self.counter_lock = Lock()
        self.tails = Counter()
        self.last_recording = None
        self.last_route = None
        self.wait_times = deque(maxlen=10000)

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        if self.worker is not None:
            self.worker.close()

    def attach_worker(self, worker):
        self.worker = worker

    def abort(self):
        if self.worker is not None:
            self.worker.abort()

    @contextmanager
    def suspend_prefetch(self):
        for _, task in self.queues:
            task.result()
        yield

    def validation(self, batches):
        with ordered(self, batches) as stream:
            yield from stream

    def host_batch(self, route, rows):
        components = self.components[route]
        online = route == "local"
        if self.gate:
            return collate([components.gate_frame(item, online=online) for item in rows])
        return components.inputs(rows, online=online)

    def exchange(self, components, request):
        with self.remote_lock:
            if self.worker is None:
                self.worker = Worker(self.args, components, self.bundle, self.attach_worker)
            return self.worker.exchange(request)

    def remote_gate(self, rows):
        components = self.components["dgx"]
        frames = [components.frame(row, previous) for row, previous in rows]
        keys = [components.frame_key(row, previous)[0] for row, previous in rows]
        images = {key: [torch.from_numpy(image), None]
                  for key, (image, _) in zip(keys, frames, strict=True)}
        depths, stats = self.exchange(components, {"images": images, "previous": None})
        return collate([frame_data(frame, depths[key].numpy(), components.limits)
                        for key, frame in zip(keys, frames, strict=True)]), stats

    def choose(self, job, evaluation):
        enabled = [key for key in ROUTES if self.ratios.get(key, 0) > 0]
        if not enabled:
            raise ValueError("No supplier routes enabled")
        rows = job[0] if evaluation else job
        self.total += len(rows)
        if evaluation and self.timings:
            recording = rows[0]["sequence"], rows[0]["camera"]
            predicted = {}
            for key in enabled:
                capacity = self.ratios[key]
                resource = "dgx" if key == "dgx" else "host"
                finish = self.tails[resource] + self.timings[key] * len(rows) / capacity
                affinity = .25 * self.timings[key] * len(rows) if (
                    recording == self.last_recording and key == self.last_route) else 0.
                predicted[key] = finish - affinity, finish, resource
            selected = min(predicted, key=lambda name: predicted[name][0])
            _, finish, resource = predicted[selected]
            self.tails[resource] = finish
            self.last_recording, self.last_route = recording, selected
        else:
            selected = max(enabled, key=lambda key: self.total * self.ratios[key] - self.allocated[key])
        self.allocated[selected] += len(rows)
        return selected

    def execute(self, route, job, evaluation=False):
        rows, previous = job if evaluation else (job, None)
        run = route
        stats = {}
        started = time.perf_counter()
        cpu = time.thread_time()
        initial_bytes = disk_bytes()
        if run == "cache":
            try:
                batch = self.host_batch("cache", rows)
            except BAD_ARTIFACT:
                if self.fallback is None:
                    raise
                run = self.fallback
        if run == "dgx" and self.gate:
            batch, stats = self.remote_gate(rows)
        elif run == "dgx":
            components = self.components[run]
            # Normally only the DGX supplier thread initializes and accesses the worker.
            images, bindings, buffer = request_frames(components, rows, evaluation)
            flows = [components.flow(row, (buffer[a], buffer[b]), allow_recompute=True)
                     for row, (a, b) in zip(rows, bindings, strict=True)]
            request = {"images": images, "bindings": bindings, "previous": previous}
            if evaluation:
                request["flow"] = [[torch.from_numpy(field) for field in flow] for flow in flows]
            result, stats = self.exchange(components, request)
            if not evaluation:
                batch = collate([pair_data((buffer[a], buffer[b]),
                                           (result[a].numpy(), result[b].numpy()),
                                           flow, components.limits)
                                 for (a, b), flow in zip(bindings, flows, strict=True)])
        elif evaluation:
            from explore_b.video.experiment_eval import Scorer

            with self.host_eval, monitoring(self.args.device) as stats:
                if self.scorer is None:
                    self.scorer = Scorer(*self.bundle, self.args.device)
                if run == "local":
                    batch = self.host_batch(run, rows)
                result = self.scorer.score(batch, previous)
            stats["gpu_seconds"] = stats["seconds"]
        elif run == "local":
            with self.host_eval, torch.cuda.device(self.args.device):
                components = self.components[run]
                before = components.gpu_seconds
                batch = self.host_batch(run, rows)
                stats["gpu_seconds"] = components.gpu_seconds - before
        stats.update(seconds=time.perf_counter() - started, disk_bytes=disk_bytes() - initial_bytes,
                     host_cpu_seconds=time.thread_time() - cpu)
        stats.setdefault("peak_allocated_bytes", 0)
        stats.setdefault("peak_reserved_bytes", 0)
        with self.counter_lock:
            self.used[run] += len(rows)
        return (result if evaluation else batch), stats, run


@contextmanager
def ordered(suppliers, jobs, initial_pairs=0, evaluation=False):
    """Prefetch independently per route and yield in sampler order."""
    executors = {key: ThreadPoolExecutor(max_workers=1) for key in ROUTES}
    queue = deque()
    previous = getattr(suppliers, "queues", ()), getattr(suppliers, "total", 0), suppliers.allocated
    suppliers.queues = queue
    suppliers.total = initial_pairs
    suppliers.allocated = Counter({key: initial_pairs * fraction for key, fraction in suppliers.ratios.items()})
    jobs = iter(jobs)

    def submit():
        job = next(jobs, None)
        if job is not None:
            route = suppliers.choose(job, evaluation)
            queue.append((route, executors[route].submit(suppliers.execute, route, job, evaluation)))

    def consume():
        for _ in range(suppliers.args.prefetch):
            submit()
        while queue:
            _, task = queue.popleft()
            start_time = time.perf_counter()
            data, stats, route = task.result()
            suppliers.wait_times.append(time.perf_counter() - start_time)
            submit()
            yield (data, stats, route) if evaluation else data

    try:
        yield consume()
    except BaseException:
        suppliers.abort()
        raise
    finally:
        for executor in executors.values():
            executor.shutdown(wait=True, cancel_futures=True)
        suppliers.queues, suppliers.total, suppliers.allocated = previous


def train_ratios(measures, head_seconds, hit_rate, minimum=None):
    from scipy.optimize import linprog

    routes = list(measures)
    matrix = np.zeros((len(RESOURCES), len(routes) + 1))
    for index, key in enumerate(routes):
        stats = measures[key]
        disk_rate = stats.get("disk_bytes_per_second", 0.)
        matrix[:, index] = [
            stats.get("gpu_seconds", 0.) if key == "local" else 0.,
            stats.get("gpu_seconds", 0.) if key == "dgx" else 0.,
            stats["host_cpu_seconds"] / max(1, min(3, len(os.sched_getaffinity(0)))),
            stats["disk_bytes"] / disk_rate if disk_rate else 0.,
            stats.get("transfer_seconds", 0.),
            *(stats["seconds"] if key == resource else 0. for resource in ROUTES),
        ]
    matrix[:, -1] = -1
    minimum = minimum or {}
    bounds = [(minimum.get(key, 0.), hit_rate if key == "cache" and len(routes) > 1 else 1.)
              for key in routes] + [(0., None)]
    model = linprog([0.] * len(routes) + [1.], A_ub=matrix,
                    b_ub=[-head_seconds] + [0.] * (len(RESOURCES) - 1),
                    A_eq=[[1.] * len(routes) + [0.]], b_eq=[1.],
                    bounds=bounds, method="highs")
    if not model.success:
        raise RuntimeError(f"Cannot allocate supplier fractions: {model.message}")
    # Minimum online work among solutions close to the optimum reduces host GPU contention.
    objective = [0. if key == "cache" else 1. for key in routes] + [0.]
    optimum = linprog(objective, A_ub=np.vstack((matrix, [0.] * len(routes) + [1.])),
                      b_ub=[-head_seconds] + [0.] * (len(RESOURCES) - 1) + [model.fun * 1.02],
                      A_eq=[[1.] * len(routes) + [0.]], b_eq=[1.],
                      bounds=bounds, method="highs")
    chosen = optimum if optimum.success else model
    ratios = {key: max(0., float(value)) for key, value in zip(routes, chosen.x[:-1])}
    return ratios, float(chosen.x[-1])
