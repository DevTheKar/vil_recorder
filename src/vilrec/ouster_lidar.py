from __future__ import annotations

import queue
import threading
from pathlib import Path
import numpy as np

from ouster.sdk import core, open_source

from .timebase import monotonic_ns, wall_us
from .synchronizer import TimedItem


class OusterReader(threading.Thread):
    """
    ouster-sdk 0.16.1: src.single(...) yields LidarScanSet objects.
    We extract scan = scanset[0] (single sensor) and write Nx4 float32 XYZI.
    """
    def __init__(
        self,
        hostname: str,
        intensity_field: str,
        out_q: queue.Queue,
        stop_evt: threading.Event,
        metadata_out: Path | None = None,
        sensor_idx: int = 0,
        collate: bool = False,
    ):
        super().__init__(daemon=True)
        self.hostname = hostname
        self.intensity_field = (intensity_field or "SIGNAL").upper()
        self.out_q = out_q
        self.stop_evt = stop_evt
        self.metadata_out = metadata_out
        self.sensor_idx = sensor_idx
        self.collate = collate

    def _get_intensity(self, scan: core.LidarScan) -> np.ndarray:
        # Prefer SIGNAL; fall back to REFLECTIVITY if needed
        try:
            if self.intensity_field == "REFLECTIVITY":
                arr = scan.field(core.ChanField.REFLECTIVITY)
            else:
                arr = scan.field(core.ChanField.SIGNAL)
        except Exception:
            try:
                arr = scan.field(core.ChanField.REFLECTIVITY)
            except Exception:
                arr = scan.field(core.ChanField.SIGNAL)
        return arr.astype(np.float32).reshape(-1, 1)

    def run(self) -> None:
        src = open_source(self.hostname, collate=self.collate)

        try:
            info = src.sensor_info[self.sensor_idx]

            if self.metadata_out is not None:
                try:
                    self.metadata_out.write_text(info.to_json(), encoding="utf-8")
                except Exception:
                    self.metadata_out.write_text(str(info), encoding="utf-8")

            xyz_lut = core.XYZLut(info)

            # IMPORTANT: yields LidarScanSet
            for scanset in src.single(self.sensor_idx):
                if self.stop_evt.is_set():
                    break

                # Extract scan for this sensor
                scan = scanset[self.sensor_idx]  # -> core.LidarScan

                tns = monotonic_ns()
                wus = wall_us()

                xyz = xyz_lut(scan).reshape(-1, 3).astype(np.float32)
                inten = self._get_intensity(scan)
                pts_xyzi = np.hstack([xyz, inten]).astype(np.float32)

                try:
                    self.out_q.put_nowait(TimedItem(tns, wus, pts_xyzi))
                except queue.Full:
                    pass

        finally:
            try:
                src.close()
            except Exception:
                pass
