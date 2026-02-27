# src/vilrec/recorder.py
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
from tqdm import tqdm

from .synchronizer import NearestTimeSynchronizer, TimedItem
from .writers import SessionPaths, SplitWriter


@dataclass
class RecorderStats:
    # Total number of (lidar, cam) pairs formed in memory (regardless of saving)
    paired_total: int = 0
    # Number of pairs actually written to disk (train + test)
    written_total: int = 0
    written_train: int = 0
    written_test: int = 0


class Recorder:
    """
    Orchestrates:
      - draining LiDAR + camera queues
      - time pairing via NearestTimeSynchronizer
      - write-time pruning via (train_stride, test_stride)
      - writing only selected samples to disk via SplitWriter

    Write-time pruning policy:
      - train: idx % train_stride == 0
      - test:  idx % test_stride == 0 AND NOT train
      - else:  discard (no disk write)
    """

    def __init__(
        self,
        paths: SessionPaths,
        max_pair_dt_ms: float,
        image_ext: str,
        drop_policy: str,
        queue_size: int,
        train_stride: int = 50,
        test_stride: int = 10,
        sync_buffer_limit: int = 400,
        writer_sleep_s: float = 0.005,
    ):
        self.paths = paths
        self.sync = NearestTimeSynchronizer(
            max_pair_dt_ms=max_pair_dt_ms,
            buffer_limit=sync_buffer_limit,
        )

        self.writer = SplitWriter(paths, image_ext=image_ext)

        self.drop_policy = (drop_policy or "drop_newest").lower()
        self.train_stride = int(train_stride)
        self.test_stride = int(test_stride)
        if self.train_stride <= 0 or self.test_stride <= 0:
            raise ValueError("train_stride and test_stride must be positive integers.")

        self.writer_sleep_s = float(writer_sleep_s)

        self.stop_evt = threading.Event()

        # Producer queues (filled by sensor threads)
        self.lidar_q: queue.Queue[TimedItem] = queue.Queue(maxsize=int(queue_size))
        self.cam_q: queue.Queue[TimedItem] = queue.Queue(maxsize=int(queue_size))

        self.stats = RecorderStats()

        self._writer_thread = threading.Thread(target=self._writer_loop, daemon=True)

    def start(self) -> None:
        self._writer_thread.start()

    def stop(self) -> None:
        self.stop_evt.set()

    def join(self, timeout: Optional[float] = None) -> None:
        self._writer_thread.join(timeout=timeout)

    def close(self) -> None:
        self.writer.close()

    @staticmethod
    def _drain_queue(q: queue.Queue, push_fn) -> None:
        """
        Drain all available items from queue into the synchronizer buffers.
        """
        while True:
            try:
                item = q.get_nowait()
            except queue.Empty:
                break
            push_fn(item)

    def _should_write_train(self, idx: int) -> bool:
        return (idx % self.train_stride) == 0

    def _should_write_test(self, idx: int, is_train: bool) -> bool:
        return (not is_train) and ((idx % self.test_stride) == 0)

    def _writer_loop(self) -> None:
        pbar = tqdm(desc="Written frames", unit="frame")
        try:
            while (not self.stop_evt.is_set()) or (not self.lidar_q.empty()) or (not self.cam_q.empty()):
                # Drain producer queues into sync buffers
                self._drain_queue(self.lidar_q, self.sync.push_lidar)
                self._drain_queue(self.cam_q, self.sync.push_cam)

                pr = self.sync.try_pair()
                if pr is None:
                    time.sleep(self.writer_sleep_s)
                    continue

                # A pair was formed in memory
                self.stats.paired_total += 1

                idx = pr.idx
                is_train = self._should_write_train(idx)
                is_test = self._should_write_test(idx, is_train=is_train)

                if is_train:
                    self.writer.write_train(
                        idx=idx,
                        lidar_wall_us=pr.lidar.wall_us,
                        cam_wall_us=pr.cam.wall_us,
                        dt_ms=pr.dt_ms,
                        points_xyzi=pr.lidar.payload,  # expected np.ndarray Nx4 float32
                        image_bgr=pr.cam.payload,
                    )
                    self.stats.written_total += 1
                    self.stats.written_train += 1
                    pbar.update(1)

                elif is_test:
                    self.writer.write_test(
                        idx=idx,
                        lidar_wall_us=pr.lidar.wall_us,
                        cam_wall_us=pr.cam.wall_us,
                        dt_ms=pr.dt_ms,
                        points_xyzi=pr.lidar.payload,
                        image_bgr=pr.cam.payload,
                    )
                    self.stats.written_total += 1
                    self.stats.written_test += 1
                    pbar.update(1)

                else:
                    # Discard immediately (no disk write)
                    pass

        finally:
            pbar.close()
