from __future__ import annotations
from turtle import width
import cv2
import queue
import threading

from pathlib import Path
import yaml

from .timebase import monotonic_ns, wall_us
from .synchronizer import TimedItem

def _api_flag(api: str) -> int:
    api = (api or "ANY").upper()
    if api == "DSHOW":
        return cv2.CAP_DSHOW
    return cv2.CAP_ANY

class CameraReader(threading.Thread):
    def __init__(
        self,
        cam_index: int,
        api: str,
        out_q: queue.Queue,
        stop_evt: threading.Event,
        metadata_out: Path | None = None,
    ):
        super().__init__(daemon=True)
        self.cam_index = cam_index
        self.api = api
        self.out_q = out_q
        self.stop_evt = stop_evt
        self.metadata_out = metadata_out


    def run(self) -> None:
        cap = cv2.VideoCapture(self.cam_index, _api_flag(self.api))
        if not cap.isOpened():
            self.stop_evt.set()
            raise RuntimeError("Camera open failed")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if self.metadata_out is not None:
            meta = {
                "image_width": width,
                "image_height": height,
                "camera_index": self.cam_index,
                "backend": self.api,
            }
            self.metadata_out.write_text(yaml.dump(meta))

        try:
            while not self.stop_evt.is_set():
                ok, frame = cap.read()
                if not ok:
                    continue
                item = TimedItem(monotonic_ns(), wall_us(), frame)
                try:
                    self.out_q.put_nowait(item)
                except queue.Full:
                    # queue handling is managed upstream
                    pass
        finally:
            cap.release()
