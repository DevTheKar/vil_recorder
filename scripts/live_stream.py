from __future__ import annotations

import sys
import time
import queue
import argparse
from pathlib import Path
from dataclasses import dataclass
from typing import Callable, Dict, Iterator, Optional, Any

import numpy as np
import yaml

# Make src importable when running as script
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from vilrec.config import load_cfg
from vilrec.camera import CameraReader
from vilrec.ouster_lidar import OusterReader
from vilrec.synchronizer import NearestTimeSynchronizer


# -------- calibration helpers --------

def _load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def build_K_from_intrinsics_yaml(cam_yaml: dict) -> np.ndarray:
    """
    Expects either:
      cam_yaml["camera_matrix"] = {fx, fy, cx, cy}
    and cam_yaml["image_width"], cam_yaml["image_height"] exist.
    """
    fx = float(cam_yaml["camera_matrix"]["fx"])
    fy = float(cam_yaml["camera_matrix"]["fy"])
    cx = float(cam_yaml["camera_matrix"]["cx"])
    cy = float(cam_yaml["camera_matrix"]["cy"])
    K = np.array([[fx, 0.0, cx],
                  [0.0, fy, cy],
                  [0.0, 0.0, 1.0]], dtype=np.float32)
    return K

def rpy_to_R(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """
    Angles in radians.
    R = Rz(yaw) * Ry(pitch) * Rx(roll)
    """
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)

    Rx = np.array([[1, 0, 0],
                   [0, cr, -sr],
                   [0, sr, cr]], dtype=np.float64)
    Ry = np.array([[cp, 0, sp],
                   [0, 1, 0],
                   [-sp, 0, cp]], dtype=np.float64)
    Rz = np.array([[cy, -sy, 0],
                   [sy,  cy, 0],
                   [0,   0,  1]], dtype=np.float64)
    return (Rz @ Ry @ Rx).astype(np.float64)

def build_lidar2cam_from_refined_yaml(ext_yaml: dict) -> np.ndarray:
    """
    Implements the note you used:
      Pc = (R_tweak @ R_axis) * Pl + t

    R_axis maps LiDAR (x fwd, y left, z up) to Camera/OpenCV (x right, y down, z fwd):
      Xc = -Yl, Yc = -Zl, Zc = Xl
    """
    t = np.array([
        float(ext_yaml["translation_m"]["x"]),
        float(ext_yaml["translation_m"]["y"]),
        float(ext_yaml["translation_m"]["z"]),
    ], dtype=np.float64)

    roll = np.deg2rad(float(ext_yaml["rotation_rpy_deg"]["roll"]))
    pitch = np.deg2rad(float(ext_yaml["rotation_rpy_deg"]["pitch"]))
    yaw = np.deg2rad(float(ext_yaml["rotation_rpy_deg"]["yaw"]))

    R_tweak = rpy_to_R(roll, pitch, yaw)

    R_axis = np.array([[0, -1,  0],
                       [0,  0, -1],
                       [1,  0,  0]], dtype=np.float64)

    R = (R_tweak @ R_axis).astype(np.float64)

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T.astype(np.float32)

@dataclass(frozen=True)
class CalibBundle:
    K: np.ndarray          # (3,3) float32
    lidar2cam: np.ndarray  # (4,4) float32
    intrinsics: dict
    extrinsics: dict


def load_calibs(calib_dir: str | Path) -> CalibBundle:
    calib_dir = Path(calib_dir)
    cam_path = calib_dir / "camera_intrinsics.yaml"
    ext_path = calib_dir / "lidar_to_cam_refined.yaml"

    if not cam_path.exists():
        raise FileNotFoundError(f"Missing {cam_path}")
    if not ext_path.exists():
        raise FileNotFoundError(f"Missing {ext_path}")

    cam_yaml = _load_yaml(cam_path)
    ext_yaml = _load_yaml(ext_path)

    K = build_K_from_intrinsics_yaml(cam_yaml)
    T = build_lidar2cam_from_refined_yaml(ext_yaml)

    return CalibBundle(K=K, lidar2cam=T, intrinsics=cam_yaml, extrinsics=ext_yaml)


# -------- live pairing --------

def live_pairs(
    cfg_path: str | Path = "config/recorder.yaml",
    calib_dir: str | Path = "calib",
    max_pair_dt_ms_override: Optional[float] = None,
    queue_size_override: Optional[int] = None,
    duration_sec: Optional[float] = None,
) -> Iterator[Dict[str, Any]]:
    """
    Yields synchronized samples forever (or until duration_sec elapses, if provided).
    """
    cfg = load_cfg(cfg_path)
    cal = load_calibs(calib_dir)

    max_pair_dt_ms = float(max_pair_dt_ms_override) if max_pair_dt_ms_override is not None else float(cfg.session.max_pair_dt_ms)
    queue_size = int(queue_size_override) if queue_size_override is not None else int(cfg.session.queue_size)

    # Synchronizer buffers
    sync = NearestTimeSynchronizer(max_pair_dt_ms=max_pair_dt_ms, buffer_limit=400)

    # Bounded queues between sensor threads and main loop
    lidar_q: queue.Queue = queue.Queue(maxsize=queue_size)
    cam_q: queue.Queue = queue.Queue(maxsize=queue_size)

    stop_evt = __import__("threading").Event()

    # Camera backend key from config
    cam_backend = getattr(cfg.camera, "backend", None) or getattr(cfg.camera, "api", None) or "DSHOW"

    cam = CameraReader(
        cam_index=cfg.camera.index,
        api=cam_backend,
        out_q=cam_q,
        stop_evt=stop_evt,
        metadata_out=None,
    )

    lidar = OusterReader(
        hostname=cfg.ouster.host,
        intensity_field=cfg.ouster.intensity_field,
        out_q=lidar_q,
        stop_evt=stop_evt,
        metadata_out=None,
    )

    cam.start()
    lidar.start()

    t0 = time.time()
    pair_idx = 0

    def drain(q: queue.Queue, push_fn):
        while True:
            try:
                item = q.get_nowait()
            except queue.Empty:
                break
            push_fn(item)

    try:
        while not stop_evt.is_set():
            if duration_sec is not None and (time.time() - t0) > float(duration_sec):
                break

            # Drain any new sensor items into sync buffers
            drain(lidar_q, sync.push_lidar)
            drain(cam_q, sync.push_cam)

            pr = sync.try_pair()
            if pr is None:
                time.sleep(0.001)
                continue

            # pr.idx is internal synchronizer idx; we also expose a local pair_idx
            sample = {
                "image_bgr": pr.cam.payload,               # np.uint8 (H,W,3)
                "points_xyzi": pr.lidar.payload,           # np.float32 (N,4)
                "pair_idx": pair_idx,
                "lidar_wall_us": int(pr.lidar.wall_us),
                "camera_wall_us": int(pr.cam.wall_us),
                "dt_ms": float(pr.dt_ms),
                "K": cal.K.copy(),
                "lidar2cam": cal.lidar2cam.copy(),
                "intrinsics": cal.intrinsics,
                "extrinsics": cal.extrinsics,
            }
            pair_idx += 1
            yield sample

    finally:
        stop_evt.set()
        cam.join(timeout=2.0)
        lidar.join(timeout=2.0)


def live_stream(
    on_pair: Callable[[Dict[str, Any]], None],
    cfg_path: str | Path = "config/recorder.yaml",
    calib_dir: str | Path = "calib",
    duration_sec: Optional[float] = None,
) -> None:
    """
    Convenience wrapper around live_pairs() for callback-style integration.
    """
    for sample in live_pairs(cfg_path=cfg_path, calib_dir=calib_dir, duration_sec=duration_sec):
        on_pair(sample)


# -------- optional CLI test harness --------

def _cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="config/recorder.yaml")
    ap.add_argument("--calib_dir", default="calib")
    ap.add_argument("--duration_sec", type=float, default=10.0)
    ap.add_argument("--print_every", type=int, default=10)
    args = ap.parse_args()

    n = 0
    for s in live_pairs(cfg_path=args.cfg, calib_dir=args.calib_dir, duration_sec=args.duration_sec):
        n += 1
        if (n % args.print_every) == 0:
            img = s["image_bgr"]
            pts = s["points_xyzi"]
            print(
                f"pair_idx={s['pair_idx']} dt_ms={s['dt_ms']:.2f} "
                f"img={img.shape} pts={pts.shape} "
                f"lidar_wall_us={s['lidar_wall_us']} cam_wall_us={s['camera_wall_us']}"
            )

if __name__ == "__main__":
    _cli()