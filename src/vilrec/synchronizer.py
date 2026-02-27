from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, List

@dataclass
class TimedItem:
    t_ns: int
    wall_us: int
    payload: object

@dataclass
class Pair:
    idx: int
    lidar: TimedItem
    cam: TimedItem
    dt_ms: float

class NearestTimeSynchronizer:
    """
    Pairs oldest LiDAR with nearest camera within max_dt.
    Drops items when buffers drift (prevents unbounded growth).
    """
    def __init__(self, max_pair_dt_ms: float, buffer_limit: int = 400):
        self.max_dt_ns = int(max_pair_dt_ms * 1e6)
        self.buffer_limit = buffer_limit
        self.lidar_buf: List[TimedItem] = []
        self.cam_buf: List[TimedItem] = []
        self._idx = 0

    def push_lidar(self, item: TimedItem) -> None:
        self.lidar_buf.append(item)
        if len(self.lidar_buf) > self.buffer_limit:
            self.lidar_buf = self.lidar_buf[-self.buffer_limit:]

    def push_cam(self, item: TimedItem) -> None:
        self.cam_buf.append(item)
        if len(self.cam_buf) > self.buffer_limit:
            self.cam_buf = self.cam_buf[-self.buffer_limit:]

    def try_pair(self) -> Optional[Pair]:
        if not self.lidar_buf or not self.cam_buf:
            return None

        l0 = self.lidar_buf[0]
        best_j = None
        best_dt = None

        for j, c in enumerate(self.cam_buf):
            dt = abs(c.t_ns - l0.t_ns)
            if best_dt is None or dt < best_dt:
                best_dt = dt
                best_j = j

        if best_dt is None or best_dt > self.max_dt_ns:
            # Drop whichever stream is "older" at the head to re-align
            if self.cam_buf[0].t_ns < self.lidar_buf[0].t_ns:
                self.cam_buf.pop(0)
            else:
                self.lidar_buf.pop(0)
            return None

        cam_item = self.cam_buf.pop(best_j)
        lidar_item = self.lidar_buf.pop(0)
        out = Pair(idx=self._idx, lidar=lidar_item, cam=cam_item, dt_ms=float(best_dt)/1e6)
        self._idx += 1
        return out
