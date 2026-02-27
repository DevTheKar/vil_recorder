from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import csv
import cv2
import numpy as np


@dataclass(frozen=True)
class SessionPaths:
    root: Path
    train_images: Path
    train_lidar: Path
    test_images: Path
    test_lidar: Path
    meta: Path


def make_session_dirs(root: Path) -> SessionPaths:
    train_images = root / "train" / "images"
    train_lidar = root / "train" / "lidar"
    test_images = root / "test" / "images"
    test_lidar = root / "test" / "lidar"
    meta = root / "meta"

    for d in (train_images, train_lidar, test_images, test_lidar, meta):
        d.mkdir(parents=True, exist_ok=True)

    return SessionPaths(
        root=root,
        train_images=train_images,
        train_lidar=train_lidar,
        test_images=test_images,
        test_lidar=test_lidar,
        meta=meta,
    )


class SplitWriter:
    """
    Writes ONLY selected frames into train/ and test/ folders, plus manifests.

    Filenames keep the original pair_idx (six-digit) so you can map back to time.
    """
    def __init__(self, paths: SessionPaths, image_ext: str = "jpg"):
        self.paths = paths
        self.image_ext = image_ext

        self.train_csv_path = self.paths.meta / "train_pairs.csv"
        self.test_csv_path = self.paths.meta / "test_pairs.csv"

        self._train_f = open(self.train_csv_path, "w", newline="", encoding="utf-8")
        self._test_f = open(self.test_csv_path, "w", newline="", encoding="utf-8")

        self._train = csv.writer(self._train_f)
        self._test = csv.writer(self._test_f)

        header = ["pair_idx", "lidar_wall_us", "camera_wall_us", "dt_ms", "lidar_file", "image_file"]
        self._train.writerow(header)
        self._test.writerow(header)

    def write_train(self, idx: int, lidar_wall_us: int, cam_wall_us: int, dt_ms: float,
                    points_xyzi: np.ndarray, image_bgr) -> None:
        lidar_file = f"{idx:06d}.bin"
        img_file = f"{idx:06d}.{self.image_ext}"

        points_xyzi.astype(np.float32).tofile(self.paths.train_lidar / lidar_file)
        cv2.imwrite(str(self.paths.train_images / img_file), image_bgr)

        self._train.writerow([idx, lidar_wall_us, cam_wall_us, f"{dt_ms:.3f}", lidar_file, img_file])
        self._train_f.flush()

    def write_test(self, idx: int, lidar_wall_us: int, cam_wall_us: int, dt_ms: float,
                   points_xyzi: np.ndarray, image_bgr) -> None:
        lidar_file = f"{idx:06d}.bin"
        img_file = f"{idx:06d}.{self.image_ext}"

        points_xyzi.astype(np.float32).tofile(self.paths.test_lidar / lidar_file)
        cv2.imwrite(str(self.paths.test_images / img_file), image_bgr)

        self._test.writerow([idx, lidar_wall_us, cam_wall_us, f"{dt_ms:.3f}", lidar_file, img_file])
        self._test_f.flush()

    def close(self) -> None:
        try:
            self._train_f.flush()
            self._test_f.flush()
        finally:
            self._train_f.close()
            self._test_f.close()
