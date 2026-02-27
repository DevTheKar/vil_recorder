import sys
import time
from pathlib import Path
from datetime import datetime

# Make src importable when running as script
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from vilrec.config import load_cfg
from vilrec.writers import make_session_dirs
from vilrec.recorder import Recorder
from vilrec.camera import CameraReader
from vilrec.ouster_lidar import OusterReader

def main():
    cfg = load_cfg("config/recorder.yaml")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path("data") / f"session_{ts}"
    paths = make_session_dirs(out_dir)


    recorder = Recorder(
        paths=paths,
        max_pair_dt_ms=cfg.session.max_pair_dt_ms,
        image_ext=cfg.camera.save_ext,
        drop_policy=cfg.session.drop_policy,
        queue_size=cfg.session.queue_size,
        train_stride=50,
        test_stride=10,
    )


    meta_out = paths.meta / "ouster_metadata.json" if cfg.ouster.save_metadata else None

    # pick camera backend key from config if present; otherwise default to DSHOW
    cam_backend = getattr(cfg.camera, "backend", None) or getattr(cfg.camera, "api", None) or "DSHOW"

    cam = CameraReader(
        cam_index=cfg.camera.index,
        api=cam_backend,
        out_q=recorder.cam_q,
        stop_evt=recorder.stop_evt,
        metadata_out=paths.meta / "camera_info.yaml",
    )


    lidar = OusterReader(
        hostname=cfg.ouster.host,
        intensity_field=cfg.ouster.intensity_field,
        out_q=recorder.lidar_q,
        stop_evt=recorder.stop_evt,
        metadata_out=meta_out,
    )

    recorder.start()
    cam.start()
    lidar.start()

    try:
        time.sleep(cfg.session.duration_sec)
    except KeyboardInterrupt:
        pass
    finally:
        recorder.stop()
        cam.join(timeout=2.0)
        lidar.join(timeout=2.0)
        recorder.join(timeout=10.0)
        recorder.close()


    print(f"Saved: {paths.root.resolve()}")
    print(f"Paired total: {recorder.stats.paired_total}")
    print(f"Written total: {recorder.stats.written_total}")
    print(f"Written train: {recorder.stats.written_train}")
    print(f"Written test: {recorder.stats.written_test}")
    print(f"Pair log: {(paths.meta / 'pairs.csv').resolve()}")

if __name__ == "__main__":
    main()
