"""Persistent, independent copies of one spiking network."""
from __future__ import annotations

import copy
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, wait
from operator import index
from threading import Lock

import numpy as np

from neurogenesis.engine.network import EventDrivenSpikingNetwork, SimulationResult


class NetworkBatch:
    """Run a round on each of several independent copies of a compiled network.

    Each member owns its weights, runtime state and output buffers. The template
    stays unchanged. A later round uses the same member for the same input slot,
    even when another worker runs it. Use a context manager to release workers.

    Memory grows with the number of copies. The native engine releases the GIL.
    Small workloads and the Python reference may run faster with one worker.
    """

    def __init__(self, template: EventDrivenSpikingNetwork, size: int, *, workers: int):
        size, workers = index(size), index(workers)
        if size < 1 or workers < 1:
            raise ValueError("size and workers must be positive")
        if not template.compiled:
            raise ValueError("compile the template before making a batch")
        self.members = tuple(copy.deepcopy(template) for _ in range(size))
        self.workers = min(workers, size)
        self._pool = ThreadPoolExecutor(self.workers) if self.workers > 1 else None
        self._lock = Lock()
        self._closed = False

    def run(
        self, inputs: Iterable[tuple[np.ndarray, np.ndarray, np.ndarray]], **options,
    ) -> list[SimulationResult]:
        """Pass one (times, neurons, currents) triple per member, in member order.

        Keyword options apply to all members as in EventDrivenSpikingNetwork.run.
        Leave inputs and members untouched until the call returns. A failed
        simulation does not roll back learning in other members.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("batch is closed")
            # The cache is local to a worker thread. That thread can switch
            # between different networks and transmission gains every round.
            if options.get("reuse_edge_cache"):
                raise ValueError("reuse_edge_cache is unsafe across batch workers")
            trains = tuple(inputs)
            if len(trains) != len(self.members):
                raise ValueError("provide one spike train per member")
            for times, neurons, currents in trains:
                if times.ndim != 1 or times.shape != neurons.shape or times.shape != currents.shape:
                    raise ValueError("each spike train must contain three matching vectors")
            if self._pool is None:
                return [net.run(*train, **options) for net, train in zip(self.members, trains)]
            futures = []
            try:
                for net, train in zip(self.members, trains):
                    futures.append(self._pool.submit(net.run, *train, **options))
                return [f.result() for f in futures]
            except BaseException:
                # The caller may inspect or reuse every member after an error.
                wait(futures)
                raise

    def close(self) -> None:
        with self._lock:
            if self._pool is not None:
                self._pool.shutdown()
            self._closed = True

    def __enter__(self) -> NetworkBatch:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
